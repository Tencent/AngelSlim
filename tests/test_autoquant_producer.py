# SPDX-License-Identifier: Apache-2.0
"""Offline producer tests. Only GPU calibration is substituted in the conversion test."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from tools.autoquant.judger import execution, metrics
from tools.autoquant.judger.artifacts import model_id, read_json, write_json
from tools.autoquant.quant import check_calib_data, genconfig, mix_calib_quota
from tools.autoquant.quant import prepare as data
from tools.autoquant.quant import run_ptq, splice
from tools.autoquant.track import snapshot

AUTOQUANT = genconfig.ROOT / "tools/autoquant"


def fixture(model):
    """Synthetic Qwen MoE: ten expert layers, a dense first layer and one shared shard."""
    model.mkdir()
    write_json(model / "config.json", {"model_type": "qwen3_moe", "num_hidden_layers": 11})
    tokenizer = Tokenizer(WordLevel({"?": 0, "a": 1, "b": 2}, unk_token="?"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    hf = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="?")
    hf.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    hf.save_pretrained(model)
    generator = torch.Generator().manual_seed(7)

    def matrix(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.bfloat16)

    files = {"linear.safetensors": {"visual.layer.weight": matrix(4, 32)}}
    index = {}
    for i in range(11):
        linear = "layer_2.safetensors" if i == 2 else "linear.safetensors"
        prefix = f"model.layers.{i}"
        files.setdefault(linear, {})[prefix + ".self_attn.o_proj.weight"] = matrix(4, 32)
        if i:
            shard = files.setdefault(f"layer_{i}.safetensors", {})
            shard[prefix + ".mlp.experts.gate_up_proj"] = matrix(1, 64, 32)
            shard[prefix + ".mlp.experts.down_proj"] = matrix(1, 32, 32)
    for name, tensors in files.items():
        save_file(tensors, model / name)
        index.update(dict.fromkeys(tensors, name))
    write_json(model / splice.INDEX, {"weight_map": index})
    return index


def fake_collect(config, path, folder):
    """Synthetic scales and identity H; real GPTQ, packing, sharding and finalize."""
    stats, modules = {}, {}
    for i in range(11):
        prefix = f"model.layers.{i}"
        names = [prefix + ".self_attn.o_proj"]
        if i:
            for leaf in ("gate_up_proj", "down_proj"):
                stats[prefix + ".mlp.experts." + leaf] = {"min": -2, "max": 2}
                names.append(prefix + ".mlp.experts.0." + leaf)
        for name in names:
            modules[name] = {"group": "shared", "expert": None}
    write_json(folder / "stats/moe_expert_stats.json", stats)
    meta = {"groups": {"shared": {"file": "h.safetensors"}}, "modules": modules}
    write_json(folder / "hessian/hessian_meta.json", meta)
    save_file({"H": torch.eye(32)}, folder / "hessian/h.safetensors")


class TestAutoquantProducer(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(
            os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"
        )
        env.start()
        self.addCleanup(env.stop)
        self.root = Path(temp.name)
        self.model = self.root / "bf16"
        self.index = fixture(self.model)
        self.run = self.root / "runs" / "group"
        self.rows = self.run / "calibration/ptq_data.jsonl"
        data.write_jsonl(
            self.rows,
            [{"source": "math", "applied_message": "a b " * 10, "id": str(i)} for i in range(4)],
        )
        self.spec = {
            "base": {
                "model_path": str(self.model),
                "dataset": {"data_path": str(self.rows)},
                "num_workers": 1,
                "fallback_format": "mxfp8",
                "max_fallback_ratio": 0.1,
            },
            "variants": {"anchor": {}},
        }

    def test_prepare_mix_and_validate(self):
        raw = self.root / "input.jsonl"
        rows = [
            {"text": "a " * 20},
            {"messages": [{"role": "user", "content": "b " * 20}]},
            {"input": "a b " * 8, "output": " b"},
        ]
        raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
        prepared = self.root / "prepared.jsonl"
        with patch.object(
            sys,
            "argv",
            [
                "calib",
                "--src",
                str(raw),
                "--hf",
                str(self.model),
                "--out",
                str(prepared),
            ],
        ):
            data.main()
        spec = self.root / "mix.yaml"
        picks = [
            {"src": "prepared.jsonl", "n": 2, "name": "text"},
            {"src": "prepared.jsonl", "n": 0, "name": "other"},
        ]
        spec.write_text(yaml.safe_dump({"picks": picks, "seed": 1}))
        mixed = self.root / "mixed.jsonl"
        data.write_jsonl(mixed, mix_calib_quota.mix(spec, mixed))
        self.assertEqual(len({r["id"] for r in data.jsonl(mixed)}), 3)
        summary = check_calib_data.check(mixed, self.model, 32)
        self.assertEqual(summary["sources"], {"text": 2, "other": 1})
        with self.assertRaisesRegex(ValueError, "no row contains an image"):
            check_calib_data.check(mixed, self.model, 32, require_images=True)
        with self.assertRaisesRegex(ValueError, "tokens"):
            check_calib_data.check(mixed, self.model, 16)

    def test_local_hf_dataset_chunking_and_image_guard(self):
        from datasets import Dataset

        source = self.root / "local-dataset"
        Dataset.from_dict({"text": ["a b " * 17]}).save_to_disk(str(source))
        argv = [
            "calib",
            "--dataset",
            str(source),
            "--hf",
            str(self.model),
            "--out",
            str(self.rows),
            "--mode",
            "chunked",
            "--ctx",
            "24",
        ]
        with patch.object(sys, "argv", argv):
            data.main()
        summary = check_calib_data.check(self.rows, self.model, 24)
        self.assertEqual((summary["rows"], summary["max_tokens"]), (2, 17))
        bad = {"applied_message": "a b " * 10, "images": ["no-pad.png"]}
        self.rows.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "image pads"):
            check_calib_data.check(self.rows, self.model, 24)

    def test_sparse_scan_and_group_routing(self):
        self.spec["linear_scan"] = {"anchor": "anchor", "layers": "1,3-4"}
        self.spec["variants"]["mixed"] = {"fallback_layers": [4]}
        variants = genconfig.generate(self.spec, self.run)
        self.assertIn("anchor_skip_l4", variants)
        self.assertNotIn("anchor_skip_l2", variants)
        hits, _, fallback = genconfig.verify(variants["mixed"], self.index)
        self.assertEqual(fallback, {4})
        self.assertEqual(len(hits["moe_mxfp8_fallback"]), 2)
        self.assertEqual(len(hits["routed"]), 18)
        hits, _, _ = genconfig.verify(variants["anchor_skip_l4"], self.index)
        self.assertEqual(len(hits["attention"]), 10)
        self.assertNotIn("model.layers.4.self_attn.o_proj", hits["attention"])
        args = variants["anchor"]["compression"]["calibrate"]["args"]
        self.assertTrue(re.search(args["modules"], "model.layers.3.self_attn.o_proj"))

    def test_fail_closed(self):
        for variant, error in [
            ({"fallback_layers": [1, 3]}, "budget"),
            ({"fallback_layers": [0]}, "unavailable"),
            ({"groups": {"attention": {"algorithm": ["smooth", "gptq"]}}}, "Smooth"),
            ({"groups": {"routed": {"scale_search": {}}}}, "unsupported"),
            ({"groups": {"attention": {"alpha_list": [0.8]}}}, "MX"),
        ]:
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, error):
                self.spec["variants"] = {"bad": variant}
                genconfig.generate(self.spec, self.run)
        self.spec["variants"] = {"valid": {}}
        cfg = genconfig.generate(self.spec, self.run)["valid"]
        with self.assertRaisesRegex(ValueError, "partial"):
            genconfig.verify(cfg, [k for k in self.index if "down_proj" not in k])
        with self.assertRaisesRegex(ValueError, "zero matched"):
            genconfig.verify(cfg, [k for k in self.index if "self_attn" not in k])

    def test_state_preserves_artifacts(self):
        with patch.object(run_ptq.subprocess, "run") as spawn:
            run_ptq.stage(self.run, "v", "pending", config=self.rows)
            run_ptq.stage(self.run, "v", "failed", "retry")
            spawn.assert_not_called()
        state = read_json(self.run / "v/state.json")
        self.assertEqual(state["config_path"], str(self.rows))
        self.assertEqual(state["stage"], "failed")
        self.assertIn("retry", (self.run.parent / "MEMORY.md").read_text())
        result = subprocess.run(
            [
                sys.executable,
                str(AUTOQUANT / "expctl.py"),
                "set",
                "../escape",
                "--stage",
                "done",
                "--run-dir",
                str(self.run),
            ],
            capture_output=True,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.run.parent / "escape").exists())

    def test_preflight_is_read_only_and_failed_cache_is_not_reused(self):
        self.spec["variants"] = {"anchor": {}}
        path = self.run / "configs" / "anchor.yaml"
        path.parent.mkdir()
        path.write_text(yaml.safe_dump(genconfig.generate(self.spec, self.run)["anchor"]))
        with patch.object(sys, "argv", ["ptq", "--dry-run", "-c", str(path)]):
            with redirect_stdout(StringIO()) as log:
                run_ptq.main()
        info = json.loads(log.getvalue())
        self.assertFalse(Path(info["cache_dir"]).exists())
        self.assertFalse((self.run / "anchor").exists())
        for key in ("VLLM_BITWISE", "VLLM_BATCH_INVARIANT"):
            with patch.dict(os.environ, {key: "0" if os.getenv(key) == "1" else "1"}):
                _, fresh = run_ptq.preflight(path, False)
                self.assertNotEqual(fresh["cache_dir"], info["cache_dir"])
                self.assertNotEqual(fresh["fingerprint"], info["fingerprint"])
        with patch.object(run_ptq, "collect", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run_ptq.produce(*run_ptq.preflight(path, False), self.run)
        self.assertFalse(Path(info["cache_dir"]).exists())
        self.assertEqual(read_json(self.run / "anchor/state.json")["stage"], "failed")

    def test_missing_hessian_blocks_finalize_until_explicitly_allowed(self):
        def incomplete(config, path, folder):
            fake_collect(config, path, folder)
            meta_path = folder / "hessian/hessian_meta.json"
            meta = read_json(meta_path)
            del meta["modules"]["model.layers.1.self_attn.o_proj"]
            write_json(meta_path, meta)

        path = self.run / "configs/anchor.yaml"
        path.parent.mkdir()
        variants = genconfig.generate(self.spec, self.run, only=["anchor"])
        path.write_text(yaml.safe_dump(variants["anchor"]))
        cfg, info = run_ptq.preflight(path, False)
        with patch.object(run_ptq, "collect", side_effect=incomplete):
            with self.assertRaisesRegex(ValueError, "fallback limit"):
                run_ptq.produce(cfg, info, self.run)
        self.assertFalse((Path(info["ckpt_path"]) / "config.json").exists())
        self.assertEqual(sum(info["gptq_fallbacks"].values()), 1)
        run_ptq.produce(
            *run_ptq.preflight(path, False), self.run, resume=True, max_gptq_fallbacks=1
        )
        self.assertEqual(read_json(self.run / "anchor/state.json")["stage"], "quantized")

    def test_card_requires_matching_completed_evaluation(self):
        ckpt = self.run / "checkpoints/v/out"
        write_json(ckpt / "config.json", {"model_type": "qwen3_moe"})
        src, dst = model_id(self.model), model_id(ckpt)
        manifest = {
            "model_path": str(self.model),
            "ckpt_path": str(ckpt),
            "config_path": "v.yaml",
            "ckpt_id": dst,
            "inputs": {"model_id": src, "data": {"sha256": "fixture"}},
            "group_hits": {},
            "fallback_layers": [],
            "gptq_fallbacks": {},
        }
        write_json(self.run / "v/manifest.json", manifest)
        run_ptq.stage(self.run, "v", "done", ckpt=ckpt)
        cmd = [
            sys.executable,
            str(AUTOQUANT / "expctl.py"),
            "--run-dir",
            str(self.run),
            "card",
            "v",
            "--note",
            "synthetic test only",
        ]
        self.assertNotEqual(subprocess.run(cmd, capture_output=True, check=False).returncode, 0)
        task = {
            "score": 1,
            "metric": "accuracy",
            "higher_is_better": True,
            "allowed_drop": 0,
            "version": 1,
            "sample_hash": "fake",
            "n": 3,
            "scale": 1,
        }
        row = dict(
            zip(
                execution.FIELDS,
                ("linear", "INT4", "WNA16", "MARLIN", "MarlinKernel", "W4A16", "none"),
            ),
            count=1,
        )
        proof = {
            "engine": "vllm",
            "workers": [
                {"layout": "fixture", "layers": [row], "determinism": execution.determinism()}
            ],
        }
        settings = {"backend": "vllm", "runtime": {"vllm": "fixture"}, "options": {"seed": 0}}
        kl_protocol = dict(settings, max_tail=0.1, tie_break=metrics.TIE_BREAK)
        result = {
            "tasks": {"local": task},
            "protocol": settings,
            "execution": proof,
            "kernels": {"linear_backend": "auto"},
        }
        write_json(self.run / "baseline/metrics.json", dict(result, baseline=True, model_id=src))
        write_json(self.run / "eval/v/metrics.json", dict(result, name="v", model_id=dst))
        control = {
            "reference_id": "fixture",
            "mean": {"fkl": 0, "top1_flip": 0},
            "execution": proof,
            "protocol": kl_protocol,
            "model_id": src,
        }
        write_json(self.run / "baseline/ref/self_check.json", control)
        write_json(
            self.run / "kl/kl_v.json",
            {
                "name": "v",
                "model_id": dst,
                "reference_id": "fixture",
                "reference_model_id": src,
                "mean": {"fkl": 0.1, "ent_w_top1_flip": 0.2},
                "samples": [{"ref_tail": 0.01, "cand_tail": 0.02}],
                "protocol": kl_protocol,
                "execution": proof,
                "kernels": result["kernels"],
            },
        )
        self.assertEqual(snapshot(self.run)["eligible"], ["v"])
        final = self.run / "holdout"
        final.mkdir()
        self.assertEqual(snapshot(self.run)["eligible"], [])
        write_json(final / "baseline/metrics.json", dict(result, baseline=True, model_id=src))
        write_json(final / "eval/v/metrics.json", dict(result, name="v", model_id=dst))
        self.assertIn("reuses", snapshot(self.run)["variants"]["v"]["reason"])
        final_ref = dict(result, tasks={"local": dict(task, sample_hash="independent")})
        write_json(final / "baseline/metrics.json", dict(final_ref, baseline=True, model_id=src))
        miss = dict(final_ref, tasks={"local": dict(task, sample_hash="independent", score=0)})
        write_json(final / "eval/v/metrics.json", dict(miss, name="v", model_id=dst))
        self.assertEqual(snapshot(self.run)["variants"]["v"]["verdict"], "fail")
        self.assertNotEqual(subprocess.run(cmd, capture_output=True, check=False).returncode, 0)
        write_json(final / "eval/v/metrics.json", dict(final_ref, name="v", model_id=dst))
        subprocess.run(cmd, check=True)
        text = (self.run / "v/model_card.md").read_text()
        self.assertIn("synthetic test only", text)
        self.assertIn("holdout/local", text)
        self.assertIn("W4A16", text)

    def test_cpu_export_cache_resume_and_splice(self):
        self.spec["variants"] = {"anchor": {}, "donor": {"fallback_layers": [3]}}
        (self.run / "spec.yaml").write_text(yaml.safe_dump(self.spec))
        with patch.object(sys, "argv", ["gen", "--spec", str(self.run / "spec.yaml")]):
            genconfig.main()
        with patch.object(run_ptq, "collect", side_effect=fake_collect) as collect:
            for name in ("anchor", "donor"):
                cfg_path = self.run / "configs" / f"{name}.yaml"
                cfg, manifest = run_ptq.preflight(cfg_path, False)
                run_ptq.produce(cfg, manifest, self.run)
                self.assertEqual(manifest["gptq_fallbacks"], {})
                state = read_json(self.run / name / "state.json")
                self.assertEqual(state["stage"], "quantized")
                self.assertEqual(state["ckpt_path"], manifest["ckpt_path"])
            self.assertEqual(collect.call_count, 1)
            run_ptq.produce(*run_ptq.preflight(cfg_path, False), self.run, resume=True)
            self.rows.write_text(self.rows.read_text().replace("a b", "a a"))
            with self.assertRaisesRegex(ValueError, "identical inputs"):
                run_ptq.produce(*run_ptq.preflight(cfg_path, False), self.run, resume=True)
        base = self.run / "checkpoints/anchor/out"
        donor = self.run / "checkpoints/donor/out"
        out = self.run / "checkpoints/spliced/out"
        splice.splice(base, donor, "3", out, max_fallback_layers=1)
        config, index, formats = splice.inspect_checkpoint(out)
        self.assertEqual(formats[3], "mxfp8")
        self.assertEqual(formats[1], "nvfp4")
        self.assertIn("model.layers.0.self_attn.o_proj.weight_scale", index)
        self.assertTrue((out / "layer_3.safetensors").samefile(donor / "layer_3.safetensors"))
        self.assertEqual(config["quantization_config"]["format"], "mixed-precision")


if __name__ == "__main__":
    unittest.main()
