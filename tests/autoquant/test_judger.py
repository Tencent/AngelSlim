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

from evaluation import generate_answers, local_lmeval, vllm_options
from evaluation.data_utils import model_id, read_json, write_json
from tools.autoquant.check_runtime import inspect_config
from tools.autoquant.expctl import variant_name
from tools.autoquant.judger import (
    build_val_set,
    emulation,
    engine,
    execution,
    kl_score,
    metrics,
    report,
)
from tools.autoquant.quant import splice

ROOT = Path(__file__).resolve().parents[2]


def logprobs(*distributions):
    result = [None]
    for probs in distributions:
        items = probs.items() if isinstance(probs, dict) else enumerate(probs)
        result.append({i: SimpleNamespace(logprob=math.log(p)) for i, p in items})
    return result


def topk(*rows):
    return metrics.topk_arrays(logprobs(*rows), 2)


def observed(backend="EMULATION"):
    method = SimpleNamespace(nvfp4_backend=backend, experts_cls=type("Experts", (), {}))
    model = SimpleNamespace(
        named_modules=lambda: [("experts", SimpleNamespace(quant_method=method))]
    )
    return {"engine": "vllm", "workers": [execution.rank_profile(model, set())]}


def bf16_result(samples):
    method = type("UnquantizedLinearMethod", (), {})()
    model = SimpleNamespace(named_modules=lambda: [("x", SimpleNamespace(quant_method=method))])
    return {
        "reference_id": "ref",
        "model_id": "base",
        "protocol": {"tie_break": metrics.TIE_BREAK, "max_tail": 0.1},
        "execution": {"engine": "vllm", "workers": [execution.rank_profile(model, set())]},
        "samples": samples,
    }


class Metrics(unittest.TestCase):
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
        for flag in ("VLLM_USE_V2_MODEL_RUNNER", "VLLM_ENABLE_V1_MULTIPROCESSING"):
            with self.subTest(flag=flag), patch.dict(os.environ, {flag: "0"}):
                first = observed()
                os.environ[flag] = "1"
                with self.assertRaisesRegex(ValueError, "different actual"):
                    execution.require_same(first, observed(), "BF16 repeat")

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
            execution.check_expert_scales(emulated["workers"][0], {"NVFP4": "per_token"})
        with self.assertRaisesRegex(ValueError, "every rank"):
            execution.check_expert_scales(marlin["workers"][0], {"NVFP4": "static"})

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

    def test_mx_linear_reports_kernel_fallback_and_observed_qdq(self):
        scheme = type("CompressedTensorsW8A8Mxfp8", (), {})()
        layer = SimpleNamespace(scheme=scheme)
        kernel = scheme.kernel = type("HummingMxfp8LinearKernel", (), {})()
        self.assertEqual(execution.describe(layer)[5], "unknown")
        scale = SimpleNamespace(static=False, group_shape=(1, 32), dtype="torch.uint8")
        key = SimpleNamespace(dtype="torch.float8_e4m3fn", scale=scale, scale2=None)
        kernel.config = SimpleNamespace(activation_quant_key=key)
        kernel.executed_activation_key = lambda requested: None
        self.assertEqual(execution.describe(layer)[5:], ("W8A16", "none"))
        self.assertEqual(execution.describe(layer, linear_qdq=True)[5:], ("W8A8", "block"))
        kernel.executed_activation_key = lambda requested: requested
        self.assertEqual(execution.describe(layer)[5:], ("W8A8", "block"))

        layer.scheme = type("CompressedTensorsW4A8Mxfp4", (), {})()
        layer.scheme.kernel = kernel = type("HummingMxFp4LinearKernel", (), {})()
        kernel.config = SimpleNamespace(activation_quant_key=key)
        kernel.executed_activation_key = lambda requested: requested
        self.assertEqual(execution.describe(layer)[1], "MXFP4")
        self.assertEqual(execution.describe(layer)[5:], ("W4A8", "block"))
        scale.dtype = "torch.float32"
        self.assertEqual(execution.describe(layer)[5:], ("W4A8", "block_fp32"))
        scale.group_shape = (1, -1)
        self.assertEqual(execution.describe(layer)[5:], ("W4A8", "per_token_fp8"))
        scale.group_shape = (1, 64)
        self.assertEqual(execution.describe(layer)[6], "unknown")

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
        ref = topk([0.9, 0.1], [0.6, 0.4])
        cand = topk([0.1, 0.9], [0.6, 0.4])
        self.assertEqual(metrics.score_sample(ref, ref)["fkl"], 0)
        out = metrics.score_sample(ref, cand)
        self.assertEqual(out["positions"], 2)
        self.assertAlmostEqual(out["fkl"], 0.4 * math.log(9))
        self.assertAlmostEqual(out["top1_flip"], 0.5)
        entropy = -np.sum(np.log([[0.9, 0.1], [0.6, 0.4]]) * [[0.9, 0.1], [0.6, 0.4]], axis=1)
        self.assertAlmostEqual(out["ent_w_top1_flip"], entropy[0] / entropy.sum())

    def test_support_union_discards_extra_target_and_crosses_chunk_boundary(self):
        ref = topk(*([[0.6, 0.3, 0.1]] * 257))
        cand = topk(*([[0.1, 0.3, 0.6]] * 257))
        out = metrics.score_sample(ref, cand)
        self.assertAlmostEqual(out["fkl"], 0.5 * math.log(6), places=6)
        self.assertAlmostEqual(out["ref_tail"], 0.1)
        self.assertAlmostEqual(out["ent_w_top1_flip"], 1)
        self.assertGreater(out["jsd"], 0)

    def test_bad_logprobs_are_not_perfect_scores(self):
        for bad in ([None], [None, {}], logprobs([1]), logprobs([0.2, float("nan")])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                metrics.topk_arrays(bad, 2)
        ref = topk([0.5, 0.5])
        with self.assertRaises(ValueError):
            metrics.score_sample(ref, {**ref, "ids": ref["ids"][:0]})


class Diagnostics(unittest.TestCase):
    def test_targets_include_last_token_and_exclude_unpredicted_first(self):
        ref = topk({1: 0.6, 2: 0.3}, {0: 0.4, 1: 0.5}, {3: 0.7, 0: 0.2})
        cand = topk({1: 0.4, 2: 0.5}, {0: 0.6, 2: 0.3}, {3: 0.8, 2: 0.1})
        # Only the middle target is missing on the candidate side. Its loss
        # uses half the tail (V-k=2), not the full mass on the support union.
        row = metrics.score_sample(ref, cand, [2, 1, 1, 3], 4)
        self.assertEqual(row["positions"], 3)
        self.assertEqual(row["covered_positions"], 2)
        self.assertEqual(row["target_in_topk"], 1)
        self.assertAlmostEqual(row["coverage"], 2 / 3)
        self.assertAlmostEqual(row["nll"], -math.log(0.4 * 0.05 * 0.8) / 3, places=6)
        self.assertAlmostEqual(row["nll_ref"], -math.log(0.6 * 0.5 * 0.7) / 3)
        self.assertAlmostEqual(row["nll_cov"], -math.log(0.4 * 0.8) / 2)
        self.assertAlmostEqual(row["nll_ref_cov"], -math.log(0.6 * 0.7) / 2)
        self.assertAlmostEqual(row["dnll"], row["nll_cov"] - row["nll_ref_cov"])
        for key in metrics.NLL_FIELDS:
            self.assertAlmostEqual(row[key.replace("nll", "ppl")], math.exp(row[key]))
        for targets, vocab in (([1, 1, 3], 4), ([2, 1, 1, 4], 4), ([2, 1, 1, 2], 3)):
            with self.assertRaises(ValueError):
                metrics.score_sample(ref, cand, targets, vocab)

    def test_zero_coverage_is_missing_and_ppl_is_exp_of_macro_nll(self):
        dist = topk({1: 0.75, 0: 0.2, 2: 0.05})
        samples = [
            dict(metrics.score_sample(dist, dist, [0, label], 3), source=src, id=i)
            for i, (label, src) in enumerate(((0, "a"), (1, "a"), (2, "b")))
        ]
        self.assertEqual(samples[-1]["coverage"], 0)
        self.assertIsNone(samples[-1]["nll_cov"])
        self.assertIsNone(samples[-1]["ppl_ref_cov"])
        totals = metrics.summarize(samples)
        self.assertIsNone(totals["mean_b"]["dnll"])
        self.assertAlmostEqual(totals["mean_a"]["ppl_cov"], 1 / math.sqrt(0.75 * 0.2), places=6)
        self.assertAlmostEqual(totals["mean"]["ppl_cov"], totals["mean_a"]["ppl_cov"])
        self.assertEqual(totals["mean"]["covered_samples"], 2)
        self.assertEqual(totals["mean"]["dnll"], 0)
        json.dumps(totals, allow_nan=False)

    def test_stable_fkl_is_independent_and_finite_across_chunks(self):
        for p, q in ((0.4, 0.4), (0.5, 0.500001), (0.99, 0.015), (0.1, 1e-280)):
            ref, cand = (topk(*([{0: prob, 1: 1 - prob}] * 257)) for prob in (p, q))
            out = metrics.score_sample(ref, cand)
            self.assertGreaterEqual(out["fkl_stable"], 0)
            self.assertAlmostEqual(out["fkl_stable"], out["fkl"], places=11)
            self.assertLess(out["fkl_formula_err"], 1e-11)
            json.dumps(out, allow_nan=False)
        p, q = np.array([0.5, 0.5]), np.array([0.5 + 1e-10, 0.5 - 1e-10])
        self.assertAlmostEqual(metrics._stable_kl(p, q, np.log(p / q)) / 2e-20, 1, places=5)

    def test_diagnostics_pair_only_the_same_model_and_never_reach_frontier(self):
        dist = topk({0: 0.5, 1: 0.5})
        row = dict(metrics.score_sample(dist, dist, [1, 0], 2), source="local", id="a")
        base = dict(bf16_result([row]), bf16_control=True)
        worker = base["execution"]["workers"][0]
        modes = {"routed_expert_mxfp8": "w"}
        probe = {"modes": modes, "modules": 2, "layout": "layer1", "algorithm": "block_mxfp8"}
        actual = dict(base["execution"], workers=[dict(worker, ablation=probe)])
        test = dict(
            base, bf16_control=False, diagnostic_only=True, ablation=modes, execution=actual
        )
        with self.assertRaisesRegex(ValueError, "ablation"):
            report.compare({"test": test}, base)
        tables = report.compare({"test": test}, base, ablation=True)
        self.assertFalse(tables["overall"][0]["frontier"])
        self.assertEqual(tables["overall"][0]["paired_fkl"]["delta"], 0)
        text = report.render(tables, "ref")
        for key in ("ppl_cov", "dnll", "coverage", "fkl_formula_err", "diagnostics only"):
            self.assertIn(key, text)
        with self.assertRaisesRegex(ValueError, "same on-disk"):
            report.compare({"test": dict(test, model_id="other")}, base, ablation=True)
        with self.assertRaisesRegex(ValueError, "worker ablation evidence"):
            report.compare({"test": dict(test, execution=base["execution"])}, base, ablation=True)
        different = dict(worker, ablation=dict(probe, layout="layer2"))
        other = dict(test, execution=dict(actual, workers=[different]))
        with self.assertRaisesRegex(ValueError, "ablation targets"):
            report.compare({"test": test, "other": other}, base, ablation=True)
        with self.assertRaisesRegex(ValueError, "one runtime QDQ axis"):
            report.compare(
                {"test": dict(test, kernels={"mxfp8_linear_qdq": True})},
                base,
                ablation=True,
            )


class Sensitivity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.kl = self.work / "kl"
        self.anchor = self.kl / "kl_base.json"
        self.base = bf16_result(
            [
                {
                    "source": topic,
                    "id": str(i),
                    "fkl": value,
                    "ent_w_top1_flip": value,
                    "ref_tail": 0.01,
                    "cand_tail": 0.02,
                }
                for topic in ("code", "reasoning")
                for i, value in enumerate((0.25, 0.5))
            ]
        )
        self.worker = self.base["execution"]["workers"][0]
        write_json(self.anchor, self.base)

    def test_layer_block_and_imported_reports_keep_provenance_separate(self):
        samples = [dict(row, fkl=0.25) for row in reversed(self.base["samples"])]
        for variant in ("spl2_l03", "skip08_11", "other"):
            write_json(self.kl / f"kl_{variant}.json", dict(self.base, samples=samples))
        write_json(self.kl / "kl_bf16.json", dict(self.base, bf16_control=True))
        md = self.work / "linear.md"
        md.write_text(
            "### reasoning\n| group | n | ΔFKL | Δflip |\n|---|---|---|---|\n"
            "| attn | 2 | **-0.02 (-2.5)** | n/a |\n"
            "| mlp | 2 | Not measured | - |\n",
            encoding="utf-8",
        )
        args = ["--kl-dir", str(self.kl), "--baseline", "base", "--per-source"]
        args += [
            "--out",
            str(self.work / "report.md"),
            "--json-out",
            str(self.work / "pairs.json"),
        ]
        args += ["--sensitivity-dir", str(self.kl), "--sensitivity-md", str(md)]
        report.main(args)
        pairs = read_json(self.work / "pairs.json")
        self.assertEqual(len(pairs["overall"]), 5)
        variants = read_json(self.kl / "sens_variants.json")["tables"][0]["rows"]
        self.assertEqual([r[0] for r in variants], ["other", "skip08_11"])
        layer = read_json(self.kl / "sens_per_layer.json")
        self.assertEqual([t["name"] for t in layer["tables"]], ["code", "reasoning"])
        self.assertEqual(layer["tables"][0]["rows"][0][:2], [3, 2])
        block = read_json(self.kl / "sens_block4.json")["tables"][0]["rows"][0]
        self.assertEqual(block[:4], ["skip08_11", "08-11", 2, 0.25])
        self.assertEqual(block[4], {"val": -0.125, "t": -1.0})
        manual = read_json(self.kl / "sens_linear_ablation.json")
        self.assertTrue(manual["diagnostic_only"])
        self.assertNotIn("reference_id", manual)
        self.assertEqual(
            manual["tables"][0]["rows"][0], ["attn", 2, {"val": -0.02, "t": -2.5}, None]
        )
        self.assertEqual(manual["tables"][0]["rows"][1], ["mlp", 2, None, None])
        md.write_text("### invalid\n|a|b|d|\n|---|---|---|\n|x|1|NaN|\n")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            report.import_linear_tables(md)

    def test_sensitivity_import_without_kl_and_missing_anchor(self):
        md = self.work / "linear.md"
        md.write_text("### topic\n|group|n|delta|\n|---|---|---|\n|attn|1|0.1|\n")
        dest = ["--sensitivity-dir", str(self.work)]
        report.main([*dest, "--sensitivity-md", str(md)])
        self.assertTrue(read_json(self.work / "sens_linear_ablation.json")["diagnostic_only"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            report.main([*dest, "--kl-dir", str(self.kl)])

    def test_runtime_probes_need_matching_targets_and_are_not_recipe_tables(self):
        for axis, value, output in (
            ("routed_expert_mxfp8", "wa", "linear"),
            ("moe_ablate_proj", ["down"], "moe"),
            ("moe_mxfp4_proj", ["gate", "up"], "moe"),
        ):
            modes = {axis: value}
            evidence = {"modes": modes, "modules": 2, "layout": "matched", "algorithm": "test"}
            worker = dict(self.worker, ablation=evidence)
            probe = dict(
                self.base,
                diagnostic_only=True,
                ablation=modes,
                execution={"engine": "vllm", "workers": [worker]},
            )
            folder = self.work / output
            write_json(folder / "kl_probe.json", probe)
            args = ["--kl-dir", str(folder), "--baseline", str(self.anchor), "--ablation"]
            report.main([*args, "--sensitivity-dir", str(folder), "--out", str(folder / "out.md")])
            result = read_json(folder / f"sens_{output}_ablation.json")
            self.assertTrue(result["diagnostic_only"])
            self.assertEqual(result["ablation_axis"], axis)
            self.assertEqual(result["tables"][0]["rows"][0][0], "probe")
            self.assertFalse((folder / "sens_variants.json").exists())


class OnlineTransforms(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name)
        self.spec = {
            "file": "angelslim/linear_transforms.safetensors",
            "model_name": "demo",
            "targets": ["linear", "moe"],
            "architectures": ["Original"],
        }
        self.config = self.model / "config.json"
        write_json(
            self.config, {"architectures": ["Wrapped"], "angelslim_linear_transforms": self.spec}
        )
        self.options = {
            "tensor_parallel_size": 2,
            "enforce_eager": True,
            "hf_overrides": {"architectures": ["Original"]},
        }

    def test_sidecar_identity_and_unsafe_loaders(self):
        with self.assertRaises(FileNotFoundError):
            model_id(self.model)
        sidecar = self.model / self.spec["file"]
        sidecar.parent.mkdir()
        sidecar.write_bytes(b"abc")
        before = model_id(self.model)
        sidecar.write_bytes(b"def")
        self.assertNotEqual(model_id(self.model), before)
        args = SimpleNamespace(model=self.model, num_fewshot=0, backend="hf")
        with self.assertRaisesRegex(ValueError, "vLLM candidate"):
            local_lmeval.task_protocol({}, args)
        with patch.dict(sys.modules, transformers=SimpleNamespace(AutoTokenizer=None)):
            with self.assertRaisesRegex(ValueError, "benchmark runner"):
                generate_answers.generate(args)
        for key in ("angelslim_linear_transforms", "angelslim_r1"):
            write_json(self.config, {key: self.spec})
            with self.assertRaisesRegex(ValueError, "cannot splice"):
                splice.inspect_checkpoint(self.model)
        for targets in ([], ["linear", "linear"]):
            spec = dict(self.spec, targets=targets)
            write_json(self.config, {"angelslim_linear_transforms": spec})
            with self.assertRaisesRegex(ValueError, "targets"):
                model_id(self.model)

    def test_original_architecture_is_a_load_override_not_a_protocol_change(self):
        parser = argparse.ArgumentParser()
        engine.add_engine_args(parser)
        args = parser.parse_args(["--hy4-text-only"])
        args.model = self.model
        layout = SimpleNamespace(describe=lambda name: (name, name))
        modules = {
            "angelslim.compressor.transform.smooth.struct": SimpleNamespace(
                learned_layout=lambda _: layout
            ),
            "vllm.config": SimpleNamespace(KernelConfig=dict),
        }
        text = {"hf_overrides": {"model_type": "demo"}}
        with patch.dict(sys.modules, modules), patch(
            "tools.autoquant.quant.adapters.hy4.text_options", return_value=text
        ) as adapter:
            common = engine.engine_options(args)
            self.assertEqual(common["hf_overrides"], {"model_type": "demo"})
            self.assertEqual(adapter.call_args.kwargs["config"]["architectures"], ["Original"])
            overrides = engine.kernel_options(args)
            self.assertEqual(overrides["kernel_config"]["moe_backend"], "triton")
            self.assertEqual(
                overrides["hf_overrides"], {"model_type": "demo", "architectures": ["Original"]}
            )
            self.assertEqual(read_json(self.config)["architectures"], ["Wrapped"])
            args.moe_backend = "emulation"
            with self.assertRaisesRegex(ValueError, "modular Triton"):
                engine.kernel_options(args)
            group = {"format": "mxfp8-quantized", "targets": [".mlp.experts."]}
            quant = {"quant_method": "compressed-tensors", "config_groups": {"experts": group}}
            write_json(self.config, dict(read_json(self.config), quantization_config=quant))
            options = engine.kernel_options(args)
            self.assertTrue(options["worker_cls"].endswith(".EmulationWorker"))
            self.assertEqual(options["additional_config"]["autoquant_experts"], {"MXFP8": "block"})
            args.moe_weight_only = "all"
            with self.assertRaisesRegex(ValueError, "modular Triton"):
                engine.kernel_options(args)

    def test_transform_coverage_and_rounding_order(self):
        calls = []
        worker = emulation.LinearQDQWorker()
        worker.get_model = lambda: "model"
        worker.vllm_config = SimpleNamespace(model_config=SimpleNamespace(enforce_eager=True))

        def install(model, *, checkpoint, targets, model_name):
            self.assertEqual((model, checkpoint, model_name), ("model", str(self.model), "demo"))
            calls.append("transform")
            return len(targets)

        def rpc(name, args=()):
            if name == "evaluation_kernel_profile":
                return [observed()["workers"][0] for _ in range(2)]
            if name == "autoquant_install_linear_qdq":
                calls.append("round")
                return [1, 1]
            return [getattr(worker, name)(*args) for _ in range(2)]

        module = "angelslim.compressor.transform.linear_transforms"
        with patch.dict(sys.modules, {module: SimpleNamespace(install_online=install)}):
            llm = SimpleNamespace(collective_rpc=rpc)
            finish = engine.observe(llm, self.model, self.options, linear_qdq=True)
            self.assertEqual(calls, ["transform", "transform", "round"])
            self.assertEqual([w["linear_transforms"] for w in finish()["workers"]], [2, 2])
            with self.assertRaisesRegex(ValueError, "eager"):
                options = dict(self.options, enforce_eager=False)
                engine.observe(llm, self.model, options, linear_qdq=False)
        for counts in ([], [2], [1, 2], [2, 0]):
            with patch.object(llm, "collective_rpc", return_value=counts):
                with self.assertRaisesRegex(ValueError, "per TP rank"):
                    engine.observe(llm, self.model, self.options, linear_qdq=False)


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
        with patch("evaluation.data_utils._sha256", side_effect=AssertionError):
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
            for backend, scale in (
                ("emulation", "static"),
                ("emulation_pertoken", "per_token"),
            ):
                args.moe_backend = backend
                options = engine.kernel_options(args)
                self.assertEqual(options["kernel_config"]["moe_backend"], "auto")
                self.assertEqual(options["kernel_config"]["linear_backend"], "triton")
                self.assertEqual(
                    options["worker_cls"],
                    "tools.autoquant.judger.emulation.experts.EmulationWorker",
                )
                self.assertEqual(
                    options["additional_config"]["autoquant_experts"], {"NVFP4": scale}
                )
                self.assertEqual(engine.requested_kernels(args)["moe_backend"], backend)
            args.moe_backend = "auto"
            self.assertNotIn("additional_config", engine.kernel_options(args))
            group["targets"] = [r"re:.*\.mlp\.shared_experts\..*"]
            write_json(model / "config.json", {"quantization_config": config})
            args.moe_backend = "emulation_pertoken"
            with self.assertRaisesRegex(ValueError, "routed experts"):
                engine.kernel_options(args)

    def test_mxfp4_emulation_overrides_only_packed_linear_inputs(self):
        model = self.work / "mixed"
        act = dict(
            type="float", num_bits=8, dynamic=True, group_size=32, scale_dtype="torch.uint8"
        )
        groups = {
            "weights": {"targets": ["a"], "input_activations": None},
            "dynamic": {"targets": ["b"], "input_activations": act},
            "experts": {"targets": [r"re:.*\.experts\..*"]},
            "other": {"targets": ["c"], "format": "float-quantized"},
        }
        quant = {"format": "mxfp4-pack-quantized", "config_groups": groups}
        args = SimpleNamespace(
            model=model, moe_backend="auto", linear_backend="auto", mxfp8_linear_qdq=False
        )
        write_json(model / "config.json", {"quantization_config": quant})
        self.assertNotIn("quantization_config", engine.kernel_options(args))
        self.assertTrue(emulation.has_mxfp8_linear(model))
        args.linear_backend = "emulation"
        with patch.dict(sys.modules, {"vllm.config": SimpleNamespace(KernelConfig=dict)}):
            for args.mxfp8_linear_qdq in (False, True):
                options = engine.kernel_options(args)
                self.assertEqual(
                    options["quantization_config"]["targets"],
                    {"a": {"activation": None}, "b": {"activation": None}},
                )
        act["scale_dtype"] = "torch.float32"
        write_json(model / "config.json", {"quantization_config": quant})
        with self.assertRaisesRegex(ValueError, "MXFP8 inputs"):
            engine.kernel_options(args)

    def test_block_fp8_experts_keep_native_backend_across_fallbacks(self):
        model = self.work / "moe"
        groups = {
            "base": {
                "format": "float-quantized",
                "weights": {"strategy": "block", "num_bits": 8},
                "targets": [r"re:.*\.mlp\.experts\..*"],
            }
        }
        config = {"quant_method": "compressed-tensors", "config_groups": groups}
        args = SimpleNamespace(
            model=model, moe_backend="emulation", linear_backend="emulation", mxfp8_linear_qdq=True
        )
        with patch.dict(sys.modules, {"vllm.config": SimpleNamespace(KernelConfig=dict)}):
            write_json(model / "config.json", {"quantization_config": config})
            base = engine.kernel_options(args)
            self.assertEqual(base["kernel_config"]["moe_backend"], "auto")
            self.assertNotIn("worker_cls", base)
            args.moe_weight_only = "all"
            with self.assertRaisesRegex(ValueError, "compatible routed experts"):
                engine.kernel_options(args)
            args.moe_weight_only = None
            groups["fallback"] = {"format": "mxfp8-quantized", "targets": [".mlp.experts."]}
            write_json(model / "config.json", {"quantization_config": config})
            mixed = engine.kernel_options(args)
            self.assertEqual(mixed["kernel_config"], base["kernel_config"])
            self.assertEqual(mixed["additional_config"]["autoquant_experts"], {"MXFP8": "block"})

    def test_emulation_checks_are_explicit(self):
        model = self.work / "model"
        group = {"targets": ["re:model\\.layers\\.2\\.self_attn\\.o_proj$"]}
        quant = {"format": "mxfp8-quantized", "config_groups": {"linear": group}}
        write_json(model / "config.json", {"text_config": {"quantization_config": quant}})
        empty = SimpleNamespace(collective_rpc=lambda *args: [0, 0])
        with self.assertRaisesRegex(ValueError, "no MXFP8"):
            emulation.install_linear_qdq(empty, model)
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
            patch.object(vllm_options, "version", return_value="test"),
            patch.object(kl_score.engine, "prefill", side_effect=prefill),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            run("ref", base)
            with self.assertRaises(SystemExit):
                run("score", quant)
            bf16 = read_json(run("score", base, "--bf16"))
            self.assertEqual(bf16["mean"]["fkl"], 0)
            self.assertEqual(
                bf16["protocol"]["options"]["worker_extension_cls"],
                "tools.autoquant.judger.emulation.LinearQDQWorker",
            )
            score_path = run("score", quant)
            summary = read_json(score_path)
            self.assertEqual(summary["name"], "mixed")
            self.assertEqual(summary["mean_science"]["top1_flip"], 1)
            self.assertEqual(summary["mean_logic"]["ent_w_top1_flip"], 1)
            with patch.object(kl_score.engine, "prefill", side_effect=AssertionError):
                self.assertEqual(run("score", quant, "--skip-done"), score_path)
                for change in (
                    {"model_id": "different"},
                    {"reference_id": "other"},
                    {"kernels": {}},
                    {"mean": {}},
                    {"samples": summary["samples"][:-1]},
                ):
                    write_json(score_path, {**summary, **change})
                    with self.subTest(field=next(iter(change))), self.assertRaises(SystemExit):
                        run("score", quant, "--skip-done")
                write_json(score_path, summary)
                with self.assertRaises(SystemExit):
                    run("score", base, "--bf16", "--skip-done")
                with self.assertRaises(SystemExit):
                    run("score", quant, "--linear-act-probe", "--name", "no_targets")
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
            with patch.object(vllm_options, "runtime", return_value={"vllm": "other"}):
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
                str(ROOT / "tools/autoquant/judger/report.py"),
                "--kl-dir",
                str(self.work),
                "--baseline",
                str(self.work / "kl_anchor.json"),
                "--sensitivity-dir",
                str(self.work),
            ],
            check=True,
        )
        tables = read_json(self.work / "sens_per_layer.json")["tables"]
        self.assertEqual([t["name"] for t in tables], ["a", "b"])
        self.assertEqual(tables[0]["rows"][0][0], 77)
        self.assertAlmostEqual(tables[0]["rows"][0][-1]["t"], 3)


if __name__ == "__main__":
    unittest.main()
