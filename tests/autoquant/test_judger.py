# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU-only scoring regressions. No weights, network, torch or vLLM required."""

import argparse
import contextlib
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools.autoquant.check_runtime import inspect_config
from tools.autoquant.judger import (
    build_val_set,
    emulation,
    engine,
    execution,
    kl_score,
    metrics,
    report,
)
from tools.autoquant.judger.artifacts import (
    model_id,
    read_json,
    variant_name,
    write_json,
)

ROOT = Path(__file__).resolve().parents[2]


def logprobs(*distributions):
    result = [None]
    for probs in distributions:
        result.append({i: SimpleNamespace(logprob=math.log(p)) for i, p in enumerate(probs)})
    return result


def observed(backend="EMULATION"):
    method = SimpleNamespace(nvfp4_backend=backend, experts_cls=type("Experts", (), {}))
    model = SimpleNamespace(
        named_modules=lambda: [("experts", SimpleNamespace(quant_method=method))]
    )
    return {"engine": "vllm", "workers": [execution.rank_profile(model, set())]}


class Metrics(unittest.TestCase):
    def test_expert_probe_preserves_the_legacy_option(self):
        parser = argparse.ArgumentParser()
        emulation.add_expert_probe(parser)
        self.assertFalse(parser.parse_args([]).expert_emulation)
        for flag in ("--expert-emulation", "--nvfp4-emulation"):
            self.assertTrue(parser.parse_args([flag]).expert_emulation)
        self.assertNotIn("--nvfp4-emulation", parser.format_help())

    def test_registered_architecture_can_still_have_an_unsupported_config(self):
        def load(path, trust_remote_code):
            self.assertFalse(trust_remote_code)
            raise ValueError("unsupported config")

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root / "config.json", {"architectures": ["Demo"], "model_type": "other"})
            result = inspect_config(root, ["Demo"], load)
            self.assertEqual(result["registered"], ["Demo"])
            self.assertNotIn("parsed_config", result)
            self.assertIn("unsupported config", result["config_error"])

    def test_explicit_model_runner_selection_is_part_of_the_protocol(self):
        with patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "0"}):
            first = observed()
        with patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "1"}):
            other = observed()
        with self.assertRaisesRegex(ValueError, "different actual"):
            execution.require_same(first, other, "BF16 repeat")

    def test_ties_use_token_id_even_at_the_cutoff(self):
        tied = {tok: SimpleNamespace(logprob=-math.log(3)) for tok in (89, 15, 2)}
        for row in (tied, dict(reversed(tied.items()))):
            self.assertEqual(metrics.topk_arrays([None, row], 2)["ids"].tolist(), [[2, 15]])

    def test_same_request_but_different_worker_backends(self):
        marlin, emulated = observed("MARLIN"), observed()
        self.assertIn("W4A16", execution.describe_run(marlin))
        self.assertIn("W4A4", execution.describe_run(emulated))
        with self.assertRaisesRegex(ValueError, "different actual"):
            execution.require_same(marlin, emulated, "auto")
        with self.assertRaisesRegex(ValueError, "effective kernels"):
            execution.check_candidates([{"execution": x} for x in (marlin, emulated)])
        with self.assertRaisesRegex(ValueError, "missing actual"):
            execution.require_same(None, emulated, "legacy")
        incomplete = observed()
        del incomplete["workers"][0]["determinism"]["bitwise"]
        with self.assertRaisesRegex(ValueError, "incomplete worker"):
            execution.validate(incomplete)
        with self.assertRaisesRegex(ValueError, "every rank"):
            emulation.verify_expert_worker(emulated, "worker.PerTokenWorker")
        with self.assertRaisesRegex(ValueError, "every rank"):
            emulation.verify_expert_worker(marlin, "worker.StaticWorker")

    def test_effective_activation_and_model_specific_linear_methods(self):
        base = type("UnquantizedLinearMethod", (), {})
        layer = SimpleNamespace(quant_method=type("HybridLinearMethod", (base,), {})())
        self.assertEqual(execution.describe(layer)[1], "BF16")
        layer.weight = SimpleNamespace(dtype="torch.float32")
        self.assertEqual(execution.describe(layer)[5], "W32A32")
        scheme = type("CompressedTensorsWNA16", (), {})()
        layer.scheme = scheme
        scheme.num_bits = 4
        scheme.kernel = type("MarlinLinearKernel", (), {})()
        scheme.kernel.config = SimpleNamespace(act_type="torch.bfloat16")
        self.assertEqual(execution.describe(layer)[5:], ("W4A16", "none"))
        scheme.kernel.config.act_type = "torch.int8"
        self.assertEqual(execution.describe(layer)[5:], ("W4A8", "per_token_int8"))

    def test_wna16_uses_loaded_scalar_type_or_rejects_missing_evidence(self):
        scheme = type("CompressedTensorsWNA16", (), {})()
        scheme.kernel = type("MacheteLinearKernel", (), {})()
        layer = SimpleNamespace(scheme=scheme)
        self.assertEqual(execution.describe(layer)[1], "unknown")
        for bits in (4, 8):
            scheme.quant_type = SimpleNamespace(size_bits=bits)
            scheme.pack_factor = 32 // bits
            self.assertEqual(execution.describe(layer)[1], f"INT{bits}")
            self.assertEqual(execution.describe(layer)[5], f"W{bits}A16")
        scheme.num_bits = 4
        with self.assertRaisesRegex(ValueError, "precision"):
            execution.describe(layer)
        scheme.num_bits = 8
        scheme.pack_factor = 8
        with self.assertRaisesRegex(ValueError, "packed int32"):
            execution.describe(layer)
        scheme.pack_factor = 4
        scheme.kernel = None
        with self.assertRaisesRegex(ValueError, "no WNA16"):
            execution.describe(layer)
        scheme.use_batch_invariant = True
        self.assertEqual(execution.describe(layer)[4], "DequantizeBatchInvariantMatmul")

    def test_tail_risk_blocks_ranking_and_pairing(self):
        result = {
            "protocol": {"max_tail": 0.1, "tie_break": metrics.TIE_BREAK},
            "reference_id": "ref",
            "execution": observed(),
            "samples": [
                {
                    "id": "A",
                    "source": "topic",
                    "fkl": 0.1,
                    "ent_w_top1_flip": 0.2,
                    "ref_tail": 0.8468,
                    "cand_tail": 0.01,
                }
            ],
        }
        tables = report.compare({"x": result}, result)
        row = tables["overall"][0]
        self.assertFalse(row["frontier"])
        self.assertNotIn("paired_fkl", row)
        self.assertIn("84.68%", report.render(tables, "x"))
        with self.assertRaisesRegex(ValueError, "ref_tail"):
            metrics.tail_check([{}])
        self.assertTrue(metrics.tail_check([{"ref_tail": 0.1, "cand_tail": 0}])["rankable"])
        self.assertFalse(metrics.tail_check([{"ref_tail": 0, "cand_tail": 0.11}])["rankable"])
        with self.assertRaisesRegex(ValueError, "protocol"):
            metrics.quality(dict(result, protocol={}))

    def test_first_position_excluded_and_entropy_weights_high_entropy_more(self):
        ref = metrics.topk_arrays(logprobs([0.9, 0.1], [0.6, 0.4]), 2)
        cand = metrics.topk_arrays(logprobs([0.1, 0.9], [0.6, 0.4]), 2)
        self.assertEqual(metrics.score_sample(ref, ref)["fkl"], 0)
        out = metrics.score_sample(ref, cand)
        self.assertEqual(out["positions"], 2)
        self.assertAlmostEqual(out["fkl"], 0.4 * math.log(9))
        self.assertAlmostEqual(out["top1_flip"], 0.5)
        entropy = -np.sum(np.log([[0.9, 0.1], [0.6, 0.4]]) * [[0.9, 0.1], [0.6, 0.4]], axis=1)
        self.assertAlmostEqual(out["ent_w_top1_flip"], entropy[0] / entropy.sum())

    def test_support_union_discards_extra_target_and_crosses_chunk_boundary(self):
        ref = metrics.topk_arrays(logprobs(*([[0.6, 0.3, 0.1]] * 257)), 2)
        cand = metrics.topk_arrays(logprobs(*([[0.1, 0.3, 0.6]] * 257)), 2)
        out = metrics.score_sample(ref, cand)
        self.assertAlmostEqual(out["fkl"], 0.5 * math.log(6), places=6)
        self.assertAlmostEqual(out["ref_tail"], 0.1)
        self.assertAlmostEqual(out["ent_w_top1_flip"], 1)
        self.assertGreater(out["jsd"], 0)

    def test_bad_logprobs_are_not_perfect_scores(self):
        for bad in ([None], [None, {}], logprobs([1]), logprobs([0.2, float("nan")])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                metrics.topk_arrays(bad, 2)
        ref = metrics.topk_arrays(logprobs([0.5, 0.5]), 2)
        with self.assertRaises(ValueError):
            metrics.score_sample(ref, {**ref, "ids": ref["ids"][:0]})


class LocalFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.val = self.work / "val.jsonl"
        self.input = self.work / "examples.jsonl"
        self.input.write_text(
            "".join(
                json.dumps({"id": i, "source": source, "input_ids": [i, 1, 2, 3]}) + "\n"
                for source in ("logic", "science")
                for i in range(5)
            )
        )

    def test_validation_sources_sampling_and_tokenization(self):
        build_val_set.build([self.input], self.work, per_source=2, max_tokens=3, seed=7)
        rows = build_val_set.load_validation(self.val)
        self.assertEqual(len(rows), 4)
        self.assertEqual([r["source"] for r in rows], ["logic"] * 2 + ["science"] * 2)
        self.assertTrue(all(len(r["input_ids"]) == 3 for r in rows))
        build_val_set.build([self.input], self.val, per_source=2, max_tokens=3, seed=7)
        self.assertEqual(rows, build_val_set.load_validation(self.work))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            build_val_set.build([self.input, self.input], self.val)
        self.input.write_text('{"text":"text"}\n{"messages":[{"role":"user","content":"x"}]}\n')
        tok = SimpleNamespace(
            apply_chat_template=lambda chat, **kw: chat[0]["content"],
            encode=lambda text, **kw: [len(text), 1],
        )
        build_val_set.build([f"new={self.input}"], self.val, tokenizer=tok)
        rows = build_val_set.load_validation(self.val)
        self.assertEqual([r["input_ids"] for r in rows], [[4, 1], [1, 1]])
        self.assertEqual(rows[0]["source"], "new")

    def test_validation_fails_closed_and_preserves_prior_output(self):
        for invalid in (
            "",
            '{"input_ids":[1]}',
            '{"input_ids":[1,-2]}',
            '{"text":"x"}',
            '{"input_ids":[1,2],"images":["photo.png"]}',
        ):
            self.input.write_text(invalid)
            self.val.write_text("prior")
            with self.assertRaises(ValueError):
                build_val_set.build([self.input], self.val)
            self.assertEqual(self.val.read_text(), "prior")
        for invalid in ("../v", ".", "a/b", "x|y"):
            with self.assertRaises(ValueError):
                variant_name(invalid)

    def test_checkpoint_identity_uses_contents_for_tokens_and_small_weights(self):
        model = self.work / "checkpoint"
        write_json(model / "config.json", {"vocab_size": 2})
        for name in ("model.safetensors", "merges.txt", "tokenizer.json"):
            item = model / name
            item.write_bytes(b"abc")
            before = model_id(model)
            os.utime(item, (1000, 1000))
            self.assertEqual(model_id(model), before)
            item.write_bytes(b"def")
            os.utime(item, (1000, 1000))
            self.assertNotEqual(model_id(model), before)

    def test_weight_hash_budget_is_for_the_whole_model(self):
        model = self.work / "large"
        write_json(model / "config.json", {"vocab_size": 3})
        for name in ("one.safetensors", "two.safetensors"):
            with (model / name).open("wb") as stream:
                stream.truncate(1024**3 + 1)  # sparse files; no actual model or allocation
        with patch("tools.autoquant.judger.artifacts._sha256", side_effect=AssertionError):
            before = model_id(model)
            os.utime(model / "one.safetensors", (1000, 1000))
            self.assertNotEqual(model_id(model), before)

    def test_select_worker_only_for_nvfp4_routed_experts(self):
        model = self.work / "moe"
        group = {"targets": [r"re:.*\.mlp\.experts\..*"], "format": "nvfp4-pack-quantized"}
        config = {"quant_method": "compressed-tensors", "config_groups": {"routed": group}}
        write_json(model / "config.json", {"text_config": {"quantization_config": config}})
        args = SimpleNamespace(model=model, mxfp8_linear_qdq=False, linear_backend="triton")
        with patch.dict(sys.modules, {"vllm.config": SimpleNamespace(KernelConfig=dict)}):
            for backend, worker in (
                ("emulation", "StaticWorker"),
                ("emulation_pertoken", "PerTokenWorker"),
            ):
                args.moe_backend = backend
                options = engine.kernel_options(args)
                self.assertEqual(options["kernel_config"]["moe_backend"], "auto")
                self.assertEqual(options["kernel_config"]["linear_backend"], "triton")
                self.assertTrue(options["worker_cls"].endswith("." + worker))
                self.assertEqual(engine.requested_kernels(args)["moe_backend"], backend)
            group["targets"] = [r"re:.*\.mlp\.shared_experts\..*"]
            write_json(model / "config.json", {"quantization_config": config})
            with self.assertRaisesRegex(ValueError, "routed experts"):
                engine.kernel_options(args)

    def test_emulation_checks_are_explicit(self):
        model = self.work / "model"
        group = {"targets": ["re:model\\.layers\\.2\\.self_attn\\.o_proj$"]}
        quant = {"format": "mxfp8-quantized", "config_groups": {"linear": group}}
        write_json(model / "config.json", {"text_config": {"quantization_config": quant}})
        empty = SimpleNamespace(collective_rpc=lambda *args: [0, 0])
        with self.assertRaisesRegex(ValueError, "no MXFP8"):
            emulation.install(empty, model)
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            emulation.verify(empty, [2, 2])
        with self.assertRaisesRegex(ValueError, "linear-backend"):
            engine.kernel_options(SimpleNamespace(mxfp8_linear_qdq=True, linear_backend="auto"))

    def test_reference_check_and_cache_invalidation(self):
        base = self.work / "base"
        quant = self.work / "mixed/out"
        write_json(base / "config.json", {"vocab_size": 8})
        write_json(quant / "config.json", {"vocab_size": 8, "quantization_config": {"x": 1}})
        build_val_set.build([self.input], self.val, max_tokens=2)
        common = ["--val", str(self.val), "--run-dir", str(self.work), "--k", "2"]

        def run(mode, path, *extra):
            return kl_score.main([mode, "--model", str(path), *common, *extra])

        distort = False

        def prefill(model, tokenizer, samples, k, options, **kwargs):
            self.assertEqual(tokenizer, str(base))
            kwargs["observed"].update(observed())
            probs = [0.1, 0.9] if distort or model == str(quant) else [0.8, 0.2]
            return (logprobs(probs) for _ in samples)

        with (
            patch.dict(os.environ),
            patch.object(kl_score.engine, "version", return_value="test"),
            patch.object(kl_score.engine, "prefill", side_effect=prefill),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            run("ref", base)
            with self.assertRaises(SystemExit):
                run("score", quant)
            bf16 = read_json(run("score", base, "--bf16"))
            self.assertEqual(bf16["mean"]["fkl"], 0)
            summary = read_json(run("score", quant))
            self.assertEqual(summary["name"], "mixed")
            self.assertEqual(summary["mean_science"]["top1_flip"], 1)
            self.assertEqual(summary["mean_logic"]["ent_w_top1_flip"], 1)
            check = self.work / "baseline/ref/self_check.json"
            valid = read_json(check)
            for change in ({"model_id": "stale"}, {"mean": {"fkl": 1e-5, "top1_flip": 0}}):
                write_json(check, {**valid, **change})
                with self.assertRaises(SystemExit):
                    run("score", quant)
            write_json(check, valid)
            for flags in (("--limit", "1"), ("--k", "3"), ("--seed", "2"), ("--max-tail", "0.2")):
                with self.assertRaises(SystemExit):
                    run("score", quant, *flags)
            for key in ("VLLM_BITWISE", "VLLM_BATCH_INVARIANT"):
                with patch.dict(os.environ, {key: "changed"}), self.assertRaises(SystemExit):
                    run("score", quant)
            with patch.object(kl_score.engine, "runtime", return_value={"vllm": "other"}):
                with self.assertRaises(SystemExit):
                    run("score", quant)
            distort = True
            with self.assertRaises(SystemExit):
                run("score", base, "--bf16")
            distort = False
            with self.assertRaises(SystemExit):
                run("score", quant)
            run("score", base, "--bf16")
            run("ref", base)
            with self.assertRaises(SystemExit):
                run("score", quant)
            run("score", base, "--bf16")
            write_json(base / "config.json", {"vocab_size": 8, "changed": True})
            with self.assertRaises(SystemExit):
                run("score", quant)

    def test_paired_deltas_use_source_and_id_not_order(self):
        def result(x, y):
            return {
                "reference_id": "ref",
                "execution": observed(),
                "protocol": {"max_tail": 0.1, "tie_break": metrics.TIE_BREAK},
                "samples": [
                    {
                        "id": i,
                        "source": s,
                        "fkl": v,
                        "ent_w_top1_flip": v * 2,
                        "ref_tail": 0.01,
                        "cand_tail": 0.01,
                    }
                    for s, values in (("a", x), ("b", y))
                    for i, v in enumerate(values)
                ],
            }

        base = result([0.1, 0.2], [0.3, 0.4])
        test = result([0.2, 0.4], [0.2, 0.2])
        test["samples"].reverse()
        tables = report.compare({"anchor": base, "anchor_skip_l77": test}, base)
        a = tables["by_source"]["a"][1]
        self.assertAlmostEqual(a["paired_fkl"]["delta"], 0.15)
        self.assertAlmostEqual(a["paired_fkl"]["t"], 3)
        self.assertAlmostEqual(a["paired_ent_w_top1_flip"]["delta"], 0.3)
        self.assertAlmostEqual(tables["by_source"]["b"][1]["paired_fkl"]["t"], -3)
        self.assertFalse(a["frontier"])
        self.assertTrue(tables["by_source"]["b"][1]["frontier"])
        self.assertIn("Δent_w_top1_flip", report.render(tables, "anchor"))
        self.assertIsNone(report.paired([0.1])["t"])
        with self.assertRaisesRegex(ValueError, "reference_id"):
            report.compare({"test": {**test, "reference_id": "wrong"}}, base)
        with self.assertRaisesRegex(ValueError, "kernels"):
            report.compare({"test": {**test, "kernels": {"changed": True}}}, base)
        with self.assertRaisesRegex(ValueError, "cannot pair"):
            report.compare({"test": {**test, "samples": test["samples"][:-1]}}, base)
        write_json(self.work / "kl_anchor.json", base)
        write_json(self.work / "kl_anchor_skip_l77.json", test)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "tools/autoquant/judger/gen_sensitivity.py"),
                "--kl-dir",
                str(self.work),
                "--base-kl",
                str(self.work / "kl_anchor.json"),
            ],
            check=True,
        )
        tables = read_json(self.work / "sens_per_layer.json")["tables"]
        self.assertEqual([t["name"] for t in tables], ["a", "b"])
        self.assertEqual(tables[0]["rows"][0][0], 77)
        self.assertAlmostEqual(tables[0]["rows"][0][-1]["t"], 3)


if __name__ == "__main__":
    unittest.main()
