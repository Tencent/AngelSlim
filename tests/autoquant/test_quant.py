# SPDX-License-Identifier: Apache-2.0
"""Offline routing, conversion, cache reuse and producer state."""

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from io import StringIO
from os import environ
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from torch import nn
from transformers import PreTrainedTokenizerFast

from angelslim.compressor.quant.vllm_calib.llm import flatten_angelslim_yaml
from evaluation import vllm_options
from evaluation.data_utils import read_json, write_json
from tools.autoquant import expctl
from tools.autoquant.judger import execution, metrics, report
from tools.autoquant.quant import genconfig, prepare, run_ptq, splice
from tools.autoquant.quant.adapters import detect
from tools.autoquant.track import snapshot

GLM_MXFP8 = "configs/glm5/ptq/mixed/glm5_mxfp8.yaml"


def write_yaml(path, cfg):
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def attention(depth, *projs):
    return [f"model.layers.{i}.self_attn.{p}_proj.weight" for i in range(depth) for p in projs]


def split_moe(first=0, depth=3, projection="o"):
    return attention(depth, projection) + [
        f"model.layers.{i}.mlp.experts.{j}.{leaf}_proj.weight"
        for i in range(first, depth)
        for j in range(2)
        for leaf in ("gate", "up", "down")
    ]


def local_model(model, kind, depth):
    write_json(model / "config.json", {"model_type": kind, "num_hidden_layers": depth})
    tokenizer = Tokenizer(WordLevel({"?": 0, "a": 1, "b": 2}, unk_token="?"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    hf = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="?")
    hf.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
    hf.save_pretrained(model)


class LocalRun(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
        env.start()
        self.addCleanup(env.stop)
        self.run = Path(temp.name) / "group"
        self.model = self.run / "source"
        self.model.mkdir(parents=True)
        self.rows = self.run / "calibration.jsonl"
        self.rows.write_text(json.dumps({"applied_message": "a b " * 10}) + "\n")
        self.base = {"model_path": self.model.name, "dataset": {"data_path": self.rows.name}}

    def source(self, model_type, keys, **attrs):
        cfg = {"model_type": model_type, "num_hidden_layers": 3, **attrs}
        write_json(self.model / "config.json", cfg)
        index = dict.fromkeys(keys, "input.safetensors")
        write_json(self.model / splice.INDEX, {"weight_map": index})
        return index

    def generate(self, *, scan=None, template=None, **variants):
        spec = {"base": self.base, "variants": variants or {"anchor": {}}}
        if scan is not None:
            spec["linear_scan"] = {"anchor": "anchor", **scan}
        return genconfig.generate(spec, self.run, template=template)

    def cli(self, module, *args, error=None):
        with patch.object(sys, "argv", [module.__name__, *map(str, args)]):
            if error is None:
                with redirect_stdout(StringIO()) as out:
                    module.main()
                return out.getvalue()
            with self.assertRaises(SystemExit) as exc, redirect_stderr(StringIO()) as err:
                module.main()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn(error, err.getvalue())

    def assert_expert_hooks(self, modules, draft):
        self.assertRegex("model.layers.1.mlp.experts.gate_up_proj", modules)
        self.assertNotRegex(f"model.layers.{draft}.mlp.experts.gate_up_proj", modules)


class TestCalibration(LocalRun):
    def prepare(self, *args):
        local_model(self.model, "qwen3", 1)
        self.cli(prepare, *args, "--hf", self.model, "--out", self.rows)

    def test_prepare_mix_and_validate(self):
        raw = self.run / "input.jsonl"
        rows = [
            {"text": "a " * 20},
            {"messages": [{"role": "user", "content": "b " * 20}]},
            {"input": "a b " * 8, "output": " b"},
        ]
        raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.prepare("--src", raw)
        picks = [
            {"src": self.rows.name, "n": 2, "name": "text"},
            {"src": self.rows.name, "n": 0, "name": "other"},
        ]
        spec = write_yaml(self.run / "mix.yaml", {"picks": picks, "seed": 1})
        mixed = self.run / "mixed.jsonl"
        self.cli(prepare, "--mix", spec, "--out", mixed)
        self.assertEqual(len({r["id"] for r in prepare.jsonl(mixed)}), 3)
        cfg = {"dataset": {"data_path": str(mixed)}, "compression": {}}
        summary = run_ptq.check_config(cfg, requirements=("vllm", True, False))
        self.assertEqual(summary["sources"], {"text": 2, "other": 1})
        with self.assertRaisesRegex(ValueError, "no row contains an image"):
            run_ptq.check_config(cfg, require_images=True, requirements=("vllm", True, False))

    def test_local_hf_dataset_chunking_and_image_guard(self):
        from datasets import Dataset

        source = self.run / "local-dataset"
        Dataset.from_dict({"text": ["a b " * 17]}).save_to_disk(str(source))
        self.prepare("--dataset", source, "--mode", "chunked", "--ctx", 24)
        chunks = list(prepare.jsonl(self.rows))
        self.assertEqual(len(chunks), 2)
        bad = {"applied_message": "a b " * 10, "images": ["../outside.png"]}
        self.rows.write_text(json.dumps(bad))
        cfg = {"dataset": {"data_path": str(self.rows)}, "compression": {}}
        self.assertRaisesRegex(
            ValueError,
            "local filename",
            run_ptq.check_config,
            cfg,
            False,
            ("vllm", True, False),
        )


class TestAutoquantProducer(LocalRun):
    def setUp(self):
        """One dense layer, ten MoE layers and a shard shared by attention and experts."""
        super().setUp()
        self.base.update(num_workers=1, fallback_format="mxfp8", max_fallback_ratio=0.1)
        local_model(self.model, "qwen3_moe", 11)
        rng = torch.Generator().manual_seed(7)
        matrix = partial(torch.randn, generator=rng, dtype=torch.bfloat16)
        files = {"linear.safetensors": {"visual.layer.weight": matrix(4, 32)}}
        self.index, self.stats, self.modules = {}, {}, []
        for i in range(11):
            linear = "layer_2.safetensors" if i == 2 else "linear.safetensors"
            attn = f"model.layers.{i}.self_attn.o_proj"
            files.setdefault(linear, {})[attn + ".weight"] = matrix(4, 32)
            self.modules.append(attn)
            if i:
                shard = files.setdefault(f"layer_{i}.safetensors", {})
                prefix = f"model.layers.{i}.mlp.experts"
                for leaf, rows in (("gate_up_proj", 64), ("down_proj", 32)):
                    shard[f"{prefix}.{leaf}"] = matrix(1, rows, 32)
                    self.stats[f"{prefix}.{leaf}"] = {"min": -2, "max": 2}
                    self.modules.append(f"{prefix}.0.{leaf}")
        for name, tensors in files.items():
            save_file(tensors, self.model / name)
            self.index.update(dict.fromkeys(tensors, name))
        write_json(self.model / splice.INDEX, {"weight_map": self.index})

    def collect(self, config, inputs, folder):
        """Only the scales and Hessians are synthetic; conversion runs on CPU."""
        write_json(folder / "stats/moe_expert_stats.json", self.stats)
        modules = dict.fromkeys(self.modules, {"group": "shared", "expert": None})
        meta = {"groups": {"shared": {"file": "h.safetensors"}}, "modules": modules}
        write_json(folder / "hessian/hessian_meta.json", meta)
        save_file({"H": torch.eye(32)}, folder / "hessian/h.safetensors")

    def write_configs(self, **variants):
        spec = {"base": self.base, "variants": {"anchor": {}, **variants}}
        self.cli(genconfig, "--spec", write_yaml(self.run / "spec.yaml", spec))
        return self.run / "configs"

    def test_sparse_scan_and_group_routing(self):
        mixed = {"fallback_layers": [4]}
        variants = self.generate(scan={"layers": "1,3-4"}, anchor={}, mixed=mixed)
        self.assertEqual(
            set(variants) - {"anchor", "mixed"}, {f"anchor_skip_l{i}" for i in (1, 3, 4)}
        )
        hits, _, fallback = genconfig.verify(variants["mixed"], self.index)
        self.assertEqual(fallback, {4})
        self.assertEqual(len(hits["moe_mxfp8_fallback"]), 2)
        self.assertEqual(len(hits["routed"]), 18)
        hits, _, _ = genconfig.verify(variants["anchor_skip_l4"], self.index)
        self.assertEqual(len(hits["attention"]), 10)
        self.assertNotIn("model.layers.4.self_attn.o_proj", hits["attention"])
        args = variants["anchor"]["compression"]["calibrate"]["args"]
        self.assertRegex("model.layers.3.self_attn.o_proj", args["modules"])

    def test_single_template_needs_no_spec_and_does_not_overwrite_edits(self):
        out = self.run / "configs"
        template = "configs/qwen3/ptq/mixed/qwen3_moe_mxfp8_nvfp4_gptq.yaml"
        args = ["--template", template, "--model", self.model, "--data", self.rows]
        args.extend(["--out-dir", out, "--name", "control"])
        self.cli(genconfig, *args, "--list")
        self.assertFalse(out.exists())
        self.cli(genconfig, *args)
        path = out / "control.yaml"
        cfg = yaml.safe_load(path.read_text())
        self.assertEqual(Path(cfg["global"]["save_path"]), self.run / "checkpoints/control")
        cfg["compression"]["quantization"]["config_groups"]["attention"]["algorithm"] = "rtn"
        write_yaml(path, cfg)
        before = path.read_bytes()
        parsed, info = run_ptq.preflight(path, False)
        self.assertEqual(info["inputs"]["data"]["rows"], 1)
        self.assertTrue(info["inputs"]["data"]["sha256"])
        groups = parsed.compression_config.quantization.config_groups
        self.assertEqual(groups["attention"]["algorithm"], "rtn")
        self.assertEqual(info["variant"], "control")
        self.cli(genconfig, *args, error="already differs")
        self.assertEqual(path.read_bytes(), before)
        self.assertFalse((self.run / "spec.yaml").exists())

    @patch("angelslim.compressor.quant.ckpt_convert.run_calibration")
    @patch("torch.cuda.device_count", return_value=1)
    def test_copied_glm_template_filters_draft_in_collector(self, _devices, collect):
        from angelslim.compressor.quant.vllm_calib import hessian_collect

        glm = {"model_type": "glm_moe_dsa", "num_hidden_layers": 10}
        write_json(self.model / "config.json", glm)
        template = genconfig.ROOT / detect(glm, self.index).default_template()
        cfg = yaml.safe_load(template.read_text())
        cfg["model"]["model_path"] = str(self.model)
        cfg["global"]["save_path"] = str(self.run / "checkpoints/anchor")
        cfg["dataset"]["data_path"] = str(self.rows)
        cfg["compression"]["calibrate"]["tp_size"] = 1
        path = write_yaml(self.run / "anchor.yaml", cfg)
        before = path.read_bytes()
        config, info = run_ptq.preflight(path, False)
        self.assertEqual(info["expert_layers"], list(range(1, 10)))
        run_ptq.collect(config, info["inputs"], self.run)
        args = hessian_collect.parse_args(
            ["-c", collect.call_args.args[1], "--hessian-dir", str(self.run)]
        )
        self.assertEqual(args.modules, info["inputs"]["calibrate"]["args"]["modules"])
        self.assert_expert_hooks(args.modules, draft=10)
        cfg["global"]["save_path"] = str(self.run / "checkpoints/control")
        cfg["compression"]["quantization"]["ignore_layers"].append(r"re:model\.layers\.2\.")
        write_yaml(self.run / "control.yaml", cfg)
        layers = report.routed_layers(["anchor", "control"], self.run, "fp8_dense")
        self.assertEqual(report.layer_changes(layers, "anchor"), {"control": [2]})
        self.assertEqual(path.read_bytes(), before)

    def test_rejects_invalid_overrides_and_incomplete_groups(self):
        for variant, error in [
            ({"fallback_layers": [1, 3]}, "budget"),
            ({"fallback_layers": [0]}, "unavailable"),
            ({"groups": {"attention": {"algorithm": ["smooth", "gptq"]}}}, "Smooth"),
            ({"groups": {"routed": {"scale_search": {}}}}, "unsupported"),
            ({"groups": {"attention": {"alpha_list": [0]}}}, "invalid scale multiplier"),
        ]:
            with self.subTest(variant=variant), self.assertRaisesRegex(ValueError, error):
                self.generate(bad=variant)
        cfg = self.generate()["anchor"]
        for missing, error in [("down_proj", "partial"), ("self_attn", "zero matched")]:
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, error):
                genconfig.verify(cfg, [k for k in self.index if missing not in k])

    @patch.object(run_ptq.subprocess, "run")
    @patch.object(run_ptq, "collect", side_effect=RuntimeError("interrupted"))
    def test_preflight_is_read_only_and_failed_cache_is_not_reused(self, _collect, spawn):
        path = self.write_configs() / "anchor.yaml"
        info = json.loads(self.cli(run_ptq, "--dry-run", "-c", path))
        self.assertFalse(Path(info["cache_dir"]).exists())
        self.assertFalse((self.run / "anchor").exists())
        for key in ("VLLM_BITWISE", "VLLM_BATCH_INVARIANT"):
            with patch.dict(environ, {key: "0" if environ.get(key) == "1" else "1"}):
                _, fresh = run_ptq.preflight(path, False)
                self.assertNotEqual(fresh["cache_dir"], info["cache_dir"])
                self.assertNotEqual(fresh["fingerprint"], info["fingerprint"])
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            run_ptq.produce(*run_ptq.preflight(path, False), self.run)
        spawn.assert_not_called()
        self.assertFalse(Path(info["cache_dir"]).exists())
        state = read_json(self.run / "anchor/state.json")
        self.assertEqual(state["config_path"], str(path))
        self.assertEqual(state["stage"], "failed")
        self.assertIn("interrupted", (self.run.parent / "MEMORY.md").read_text())

    def test_missing_hessian_blocks_finalize_until_explicitly_allowed(self):
        self.modules.remove("model.layers.1.self_attn.o_proj")
        path = self.write_configs() / "anchor.yaml"
        cfg, info = run_ptq.preflight(path, False)
        with patch.object(run_ptq, "collect", self.collect):
            with self.assertRaisesRegex(ValueError, "fallback limit"):
                run_ptq.produce(cfg, info, self.run)
        self.assertFalse((Path(info["ckpt_path"]) / "config.json").exists())
        self.assertEqual(sum(info["gptq_fallbacks"].values()), 1)
        run_ptq.produce(
            *run_ptq.preflight(path, False), self.run, resume=True, max_gptq_fallbacks=1
        )
        self.assertEqual(read_json(self.run / "anchor/state.json")["stage"], "quantized")

    def test_cpu_export_cache_resume_and_splice(self):
        grid = {"groups": {"attention": {"alpha_list": [2.0, 1.0, 0.5]}}}
        configs = self.write_configs(anchor=grid, donor={**grid, "fallback_layers": [3]})
        with patch.object(run_ptq, "collect", side_effect=self.collect) as collect:
            for name in ("anchor", "donor"):
                cfg, manifest = run_ptq.preflight(configs / f"{name}.yaml", False)
                run_ptq.produce(cfg, manifest, self.run)
                self.assertEqual(manifest["gptq_fallbacks"], {})
                state = read_json(self.run / name / "state.json")
                self.assertEqual(state["stage"], "quantized")
                self.assertEqual(state["ckpt_path"], manifest["ckpt_path"])
            path = configs / "donor.yaml"
            run_ptq.produce(*run_ptq.preflight(path, False), self.run, resume=True)
            self.rows.write_text(self.rows.read_text().replace("a b", "a a"))
            with self.assertRaisesRegex(ValueError, "identical inputs"):
                run_ptq.produce(*run_ptq.preflight(path, False), self.run, resume=True)
            collect.assert_called_once()
        root = self.run / "checkpoints"
        donor, out = root / "donor/out", root / "spliced/out"
        base = root / "anchor/out"
        splice.splice(base, donor, "3", out, max_fallback_layers=1, run_dir=self.run)
        config, index, formats = splice.inspect_checkpoint(out)
        self.assertEqual((formats[3], formats[1]), ("mxfp8", "nvfp4"))
        self.assertIn("model.layers.0.self_attn.o_proj.weight_scale", index)
        self.assertTrue((out / "layer_3.safetensors").samefile(donor / "layer_3.safetensors"))
        self.assertEqual(config["quantization_config"]["format"], "mixed-precision")
        path = self.run / "donor/manifest.json"
        manifest = read_json(path)
        manifest["inputs"]["model_id"] = "another-model"
        write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "different base models"):
            splice.splice(
                base, donor, "3", root / "other", max_fallback_layers=1, run_dir=self.run
            )

    def test_splice_distinguishes_block_and_mx_scales(self):
        template = Path("configs/qwen3/ptq/mixed/qwen3_moe_mxfp8_nvfp4_gptq.yaml")
        cfg = yaml.safe_load(template.read_text())
        quant = cfg["compression"]["quantization"]
        quant["algorithm"] = "rtn"
        quant["config_groups"]["routed"].update(format="fp8_block", block_size=[32, 32])
        self.base["template"] = write_yaml(self.run / "base.yaml", cfg).name
        configs = self.write_configs(donor={"fallback_layers": [2]})
        for name in ("anchor", "donor"):
            run_ptq.produce(*run_ptq.preflight(configs / f"{name}.yaml", False), self.run)
        root = self.run / "checkpoints"
        base, donor, out = (root / name / "out" for name in ("anchor", "donor", "spliced"))
        splice.splice(base, donor, "2", out, max_fallback_layers=1, run_dir=self.run)
        config, _, formats = splice.inspect_checkpoint(out)
        self.assertEqual((formats[1], formats[2]), ("fp8_block", "mxfp8"))
        groups = config["quantization_config"]["config_groups"]
        mx = next(g for g in groups.values() if g["format"] == "mxfp8-quantized")
        block = next(g for g in groups.values() if g["format"] == "float-quantized")
        block.update(format=mx["format"], weights=mx["weights"])
        write_json(out / "config.json", config)
        with self.assertRaisesRegex(ValueError, "scale encoding"):
            splice.inspect_checkpoint(out)

    def test_splice_mixed_shard_preserves_unselected_tensors(self):
        donor = {"fallback_layers": [2], "groups": {"attention": {"skip_layers": [2]}}}
        configs = self.write_configs(donor=donor)
        with patch.object(run_ptq, "collect", self.collect):
            for name in ("anchor", "donor"):
                run_ptq.produce(*run_ptq.preflight(configs / f"{name}.yaml", False), self.run)
        root = self.run / "checkpoints"
        base, source = root / "anchor/out", root / "donor/out"
        control, out = root / "control/out", root / "spliced/out"
        shard = "layer_2.safetensors"
        splice.splice(base, source, "none", control, run_dir=self.run)
        self.assertTrue((control / shard).samefile(base / shard))
        self.assertEqual(splice.inspect_checkpoint(control)[2][2], "nvfp4")
        with self.assertRaisesRegex(ValueError, "budget"):
            splice.splice(base, source, "2", out, max_fallback_layers=0, run_dir=self.run)
        self.assertFalse(out.exists())
        splice.splice(base, source, "2", out, max_fallback_layers=1, run_dir=self.run)
        _, index, formats = splice.inspect_checkpoint(out)
        self.assertEqual(formats[2], "mxfp8")
        self.assertTrue((out / "layer_1.safetensors").samefile(base / "layer_1.safetensors"))
        expected = {
            k: v
            for path in (base, source)
            for k, v in load_file(path / shard).items()
            if (".experts." in k) == (path == source)
        }
        actual = load_file(out / shard)
        self.assertEqual(actual.keys(), expected.keys())
        self.assertEqual(actual.keys(), {k for k, s in index.items() if s == shard})
        for key, tensor in expected.items():
            self.assertTrue(torch.equal(actual[key].view(torch.uint8), tensor.view(torch.uint8)))


class TestTracking(LocalRun):
    def test_stage_cannot_escape_the_run(self):
        args = ["set", "../escape", "--stage", "done", "--run-dir", self.run]
        self.cli(expctl, *args, error="single variant name")
        self.assertFalse((self.run.parent / "escape").exists())

    def export_data_free_rtn(self):
        """Use the real producer's manifest, model IDs and state for the card."""
        index = self.source("qwen3", attention(2, "o"), num_hidden_layers=2)
        tensors = {k: torch.ones(32, 128, dtype=torch.bfloat16) for k in index}
        save_file(tensors, self.model / "input.safetensors")
        del self.base["dataset"]
        self.rows.unlink()
        cfg = self.generate(rtn={"groups": {"dense": {"algorithm": "rtn"}}})["rtn"]
        self.assertNotIn("calibrate", cfg["compression"])
        self.assertNotIn("dataset", cfg)
        path = write_yaml(self.run / "rtn.yaml", cfg)
        self.assertRaisesRegex(ValueError, "data-free", run_ptq.preflight, path, True)
        config, manifest = run_ptq.preflight(path, False)
        self.assertIsNone(manifest["cache_dir"])
        self.assertFalse(manifest["is_moe"])
        run_ptq.produce(config, manifest, self.run)
        self.assertTrue((Path(manifest["ckpt_path"]) / "config.json").is_file())
        self.assertEqual(manifest["quantized_tensors"], {"dense": 2})
        self.assertFalse((self.run / "checkpoints/.calibration").exists())
        return manifest

    def write_kl(self, src, dst):
        fields = ("linear", "INT4", "WNA16", "MARLIN", "MarlinKernel", "W4A16", "none")
        row = dict(zip(execution.FIELDS, fields), count=1)
        worker = dict(layout="fixture", layers=[row], determinism=vllm_options.determinism())
        proof = {"engine": "vllm", "workers": [worker]}
        settings = {"backend": "vllm", "runtime": {"vllm": "fixture"}, "options": {"seed": 0}}
        kernels = {"linear_backend": "auto"}
        protocol = dict(settings, max_tail=0.1, tie_break=metrics.TIE_BREAK)
        common = dict(reference_id="fixture", execution=proof, protocol=protocol)
        control = dict(common, model_id=src, mean={"fkl": 0, "top1_flip": 0})
        write_json(self.run / "baseline/ref/self_check.json", control)
        score = dict(common, name="rtn", model_id=dst, reference_model_id=src, kernels=kernels)
        score["mean"] = {"fkl": 0.1, "ent_w_top1_flip": 0.2}
        score["samples"] = [{"ref_tail": 0.01, "cand_tail": 0.02}]
        write_json(self.run / "kl/kl_rtn.json", score)
        return dict(protocol=settings, execution=proof, kernels=kernels)

    def test_data_free_rtn_card_requires_matching_completed_evaluation(self):
        manifest = self.export_data_free_rtn()
        src, dst = manifest["inputs"]["model_id"], manifest["ckpt_id"]
        run_ptq.stage(self.run, "rtn", "done")
        card = ["--run-dir", self.run, "card", "rtn", "--note", "synthetic test only"]
        self.cli(expctl, *card, error="completed, eligible candidate")
        result = self.write_kl(src, dst)
        accuracy = dict(metric="accuracy", higher_is_better=True, allowed_drop=0, scale=1)

        def evaluate(folder, sample_hash, score=1):
            task = dict(accuracy, version=1, sample_hash=sample_hash, n=3, score=1)
            baseline = dict(result, baseline=True, model_id=src, tasks={"local": task})
            scored = {"local": dict(task, score=score)}
            candidate = dict(result, name="rtn", model_id=dst, tasks=scored)
            write_json(folder / "baseline/metrics.json", baseline)
            write_json(folder / "eval/rtn/metrics.json", candidate)

        evaluate(self.run, "validation")
        self.assertEqual(snapshot(self.run)["eligible"], ["rtn"])
        final = self.run / "holdout"
        final.mkdir()
        self.assertEqual(snapshot(self.run)["eligible"], [])
        evaluate(final, "validation")
        self.assertIn("reuses", snapshot(self.run)["variants"]["rtn"]["reason"])
        evaluate(final, "independent", score=0)
        self.assertEqual(snapshot(self.run)["variants"]["rtn"]["verdict"], "fail")
        self.cli(expctl, *card, error="completed, eligible candidate")
        evaluate(final, "independent")
        self.cli(expctl, *card)
        text = (self.run / "rtn/model_card.md").read_text()
        for expected in ("synthetic test only", "holdout/local", "W4A16", "data-free"):
            self.assertIn(expected, text)


class ModelRoutes(LocalRun):
    def test_dense_scan_and_report_use_routed_layers(self):
        index = self.source("qwen3", attention(8, "q"), num_hidden_layers=8)
        # The variant name deliberately disagrees with the actual skipped layers.
        block = {"groups": {"dense": {"skip_layers": [1, 3, 5, 7]}}}
        variants = self.generate(scan={"layers": [0]}, anchor={}, skip0_3=block)
        anchor = variants["anchor"]
        self.assertEqual(anchor["compression"]["quantization"]["name"], "mixed")
        flat = flatten_angelslim_yaml(anchor)
        self.assertNotIn("moe_stats_out", flat)
        self.assertIn("hessian_dir", flat)
        hits, experts, fallback = genconfig.verify(variants["anchor_skip_l0"], index)
        self.assertEqual(len(hits["dense"]), 7)
        self.assertNotIn("model.layers.0.self_attn.q_proj", hits["dense"])
        self.assertFalse(experts or fallback)
        with self.assertRaisesRegex(ValueError, "routed experts"):
            self.generate(bad={"fallback_layers": [0]})
        for name, cfg in variants.items():
            write_yaml(self.run / f"{name}.yaml", cfg)
        layers = report.routed_layers(["anchor", "skip0_3"], self.run, "dense")
        self.assertEqual(report.layer_changes(layers, "anchor"), {"skip0_3": [1, 3, 5, 7]})
        with self.assertRaisesRegex(ValueError, "missing candidate YAML"):
            report.routed_layers(["anchor", "missing"], self.run, "dense")

    def test_depth_and_projection_ablations_are_independent(self):
        keys = attention(4, "q", "o")
        index = self.source("qwen3", keys, num_hidden_layers=4)
        variants = self.generate(
            template="configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml",
            scan={"group": "dense", "layers": [1, 3]},
            anchor={},
            no_o={"groups": {"dense": {"skip_modules": ["o_proj"]}}},
            pair={"groups": {"dense": {"skip_layers": [1, 3]}}},
        )
        targets = {
            name: genconfig.verify(cfg, index)[0]["dense"] for name, cfg in variants.items()
        }
        full = {key.removesuffix(".weight") for key in keys}
        self.assertEqual(targets["anchor"], full)
        self.assertEqual(targets["no_o"], {m for m in full if m.endswith(".q_proj")})
        for layer in (1, 3):
            expected = {m for m in full if not m.startswith(f"model.layers.{layer}.")}
            self.assertEqual(targets[f"anchor_skip_l{layer}"], expected)
        self.assertEqual(targets["pair"], targets["anchor_skip_l1"] & targets["anchor_skip_l3"])

    def test_qwen_moe_budget_and_split_experts(self):
        index = self.source("qwen3_moe", split_moe(), num_experts=2)
        self.base.update(fallback_format="fp8_block", max_fallback_ratio=0.5)
        scan = {"group": "attention", "layers": [1]}
        variants = self.generate(scan=scan, anchor={}, fallback={"fallback_layers": [0]})
        hits, experts, fallback = genconfig.verify(variants["fallback"], index)
        self.assertEqual(experts, {0, 1, 2})
        self.assertEqual(fallback, {0})
        self.assertEqual(len(hits["moe_fp8_block_fallback"]), 6)
        self.assertEqual(len(hits["routed"]), 12)
        self.assertIn("moe_stats_out", flatten_angelslim_yaml(variants["anchor"]))
        self.assertEqual(len(genconfig.verify(variants["anchor_skip_l1"], index)[0]["routed"]), 18)
        with self.assertRaisesRegex(ValueError, "budget"):
            self.generate(fallback={"fallback_layers": [0, 1]})

    def test_explicit_whole_moe_exclusion_is_not_a_partial_group(self):
        index = self.source("qwen2_moe", split_moe())
        cfg = self.generate()["anchor"]
        ignore = cfg["compression"]["quantization"]["ignore_layers"]
        ignore.append(r"re:model\.layers\.0\..*")
        self.assertEqual(genconfig.verify(cfg, index)[1], {1, 2})
        ignore.append(r"re:model\.layers\.1\.mlp\.experts\.0\.gate_proj$")
        self.assertRaisesRegex(ValueError, "partial", genconfig.verify, cfg, index)

    def test_glm_linear_and_expert_groups(self):
        index = self.source("glm_moe_dsa", split_moe(first=1))
        groups = {"fp8_dense": {"algorithm": "gptq"}, "nvfp4_moe": {"algorithm": "rtn"}}
        cfg = self.generate(swap={"groups": groups})["swap"]
        flat = flatten_angelslim_yaml(cfg)
        self.assertIn("moe_stats_out", flat)
        self.assertRegex("model.layers.0.self_attn.o_proj", flat["modules"])
        self.assertRegex("model.layers.1.mlp.experts.gate_up_proj", flat["modules"])
        self.assertEqual(genconfig.verify(cfg, index)[1], {1, 2})

        # A scan of a single mixed group must still exclude only the linear layer.
        variants = self.generate(template=GLM_MXFP8, scan={"layers": [1]})
        hits, experts, fallback = genconfig.verify(variants["anchor_skip_l1"], index)
        self.assertEqual(experts, {1, 2})
        self.assertFalse(fallback)
        self.assertNotIn("model.layers.1.self_attn.o_proj", hits["mxfp8"])
        self.assertIn("model.layers.1.mlp.experts.0.down_proj", hits["mxfp8"])

    def test_glm_uses_checkpoint_depth_not_a_fixed_draft_id(self):
        index = self.source("glm_moe_dsa", split_moe(1, 4, "q_a"), n_routed_experts=2)
        self.base["calibrate"] = {"tp_size": 1}
        auto = self.generate()["anchor"]
        hits, experts, _ = genconfig.verify(auto, index)
        self.assertEqual(experts, {1, 2})
        self.assertEqual(len(hits["fp8_dense"]), 3)
        self.assert_expert_hooks(auto["compression"]["calibrate"]["args"]["modules"], draft=3)
        existing = self.generate(template="configs/glm5/ptq/mixed/glm5_nvfp4_gptq.yaml")["anchor"]
        calib = existing["compression"]["calibrate"]
        self.assertNotIn("stats_dir", calib)
        self.assertNotIn("hessian_dir", calib)
        self.assertEqual(calib["distributed_executor_backend"], "mp")
        self.assertEqual(set(genconfig.verify(existing, index)[0]), {"nvfp4_moe"})

    def test_native_glm_fused_projection_keeps_its_own_observer_and_scale(self):
        from angelslim.models.llm.glm import GLM

        layer = nn.Module()
        layer.mlp = nn.ModuleDict({k: nn.Linear(2, 4) for k in ("gate_up_proj", "down_proj")})
        net = nn.ModuleDict({"model": nn.ModuleDict({"layers": nn.ModuleList([layer])})})
        fused = "model.layers.0.mlp.gate_up_proj"
        down = "model.layers.0.mlp.down_proj"
        quant = SimpleNamespace(quant_algo_info={}, custom_observe_layers_names="default")
        model = SimpleNamespace(
            model=net,
            block_name="model.layers",
            skip_layer_names=lambda: ["down_proj"],
            quant_config=quant,
            weight_observer_amax_dict={fused: 3},
            input_observer_amax_dict={fused: 4},
        )
        self.assertEqual(set(GLM.get_observer_layers(model)), {fused})
        self.assertEqual(GLM.fuse_observer_amax(model, layer, fused), (3, 4))

        tensors = net.state_dict()
        tensors[f"{down}.weight_scale"] = torch.ones(1)
        write_json(self.model / "config.json", {"quantization_config": {"quant_method": "fp8"}})
        manifest = {"method": "fp8_dynamic", "fp8_targets": [fused, down]}
        save_file(tensors, self.model / "model.safetensors")
        with self.assertRaisesRegex(ValueError, "gate_up_proj"):
            run_ptq.check_export(self.model, manifest)
        tensors[f"{fused}.weight_scale"] = torch.ones(1)
        save_file(tensors, self.model / "model.safetensors")
        run_ptq.check_export(self.model, manifest)
        self.assertEqual(manifest["quantized_tensors"], {"fp8_dynamic": 2})

    @patch.dict(environ, USE_HUB_KERNELS="1")
    @patch.object(run_ptq.subprocess, "run", side_effect=RuntimeError("stop"))
    def test_native_ptq_keeps_hub_kernels_off_in_child_only(self, child):
        with self.assertRaisesRegex(RuntimeError, "stop"):
            run_ptq.native_ptq(self.run / "fp8.yaml", self.run / "out", {})
        self.assertEqual(child.call_args.kwargs["env"]["USE_HUB_KERNELS"], "0")
        self.assertEqual(environ["USE_HUB_KERNELS"], "1")
        self.assertFalse((self.run / "out").exists())

    def test_ptq_is_not_a_mixed_recipe(self):
        self.source("qwen3", attention(1, "q"))
        self.base["template"] = "configs/qwen3/ptq/int4_gptq/qwen3-0_6b_int4_gptq.yaml"
        variants = self.generate(control={"quant_method": {"actorder": False}})
        comp = variants["control"]["compression"]
        self.assertEqual(comp["name"], "PTQ")
        self.assertFalse(comp["quantization"]["quant_method"]["actorder"])
        self.assertEqual(comp["quantization"]["quant_method"]["group_size"], 128)
        self.assertNotIn("calibrate", comp)
        self.assertRaisesRegex(ValueError, "PTQWeightOnly", self.generate, scan={})
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.generate(template=GLM_MXFP8)

    def test_vlm_vision_layers_are_protected(self):
        text = "model.language_model.layers.0.self_attn.q_proj"
        keys = [f"{text}.weight", "model.visual.blocks.0.mlp.up_proj.weight"]
        index = self.source(
            "qwen3_5", keys, vision_config={}, text_config={"num_hidden_layers": 1}
        )
        cfg = self.generate()["anchor"]
        self.assertEqual(genconfig.verify(cfg, index)[0]["int8"], {text})
        self.assertNotIn("dataset", cfg)

    def test_unknown_incomplete_and_mismatched_models_fail(self):
        for config in (
            {"model_type": "unknown"},
            {"model_type": "qwen3", "architectures": ["Glm4ForCausalLM"]},
            {"model_type": "qwen3_moe", "num_experts": 8},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                detect(config, attention(1, "o"))


class TestWeightedHessian(LocalRun):
    def test_weighting_signature_and_validation(self):
        from angelslim.compressor.quant.vllm_calib.hessian_collect import (
            hessian_weighting,
            parse_args,
        )

        self.assertEqual(hessian_weighting({"token_weight": False, "gate_weight": False}), {})
        opts = {"gate_weight": "router", "token_weight": "margin"}
        cfg = {"compression": {"calibrate": {"max_num_seqs": 1, "args": opts}}}
        argv = ["-c", str(write_yaml(self.run / "calib.yaml", cfg))]
        args = parse_args(argv + "--model-path m --data-path d --hessian-dir h".split())
        self.assertEqual(args.weighting, hessian_weighting(opts, max_num_seqs=1))
        self.assertNotEqual(args.weighting, hessian_weighting(dict(opts, gate_weight_power=2)))
        self.assertNotEqual(
            args.weighting, hessian_weighting(dict(opts, token_weight_temperature=2))
        )
        self.assertRaisesRegex(ValueError, "max_num_seqs", hessian_weighting, opts, 2)
        for key, value in (
            ("enable_prefix_caching", True),
            ("gate_weight", True),
            ("gate_weight_power", float("nan")),
            ("token_weight_num_logprobs", 1),
            ("token_weight_window", False),
            ("token_weight_floor", 1.1),
            ("token_weight_temperature", 0),
        ):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                hessian_weighting({**opts, key: value})

    def test_scores_and_chunked_linear(self):
        import math

        from angelslim.compressor.quant.vllm_calib import (
            hessian,
            hessian_collect,
            token_weights,
        )

        row = {i: SimpleNamespace(logprob=math.log(p)) for i, p in enumerate([0.1, 0.5, 0.25])}
        rows = [None, row, {1: row[1], 2: row[1]}]
        fisher = token_weights.prompt_scores(rows, 4, "fisher", 2)
        self.assertAlmostEqual(fisher[0].item(), 1 - 0.5**2 - 0.25**2 - 2 * 0.125**2)
        entropy = token_weights.prompt_scores(rows, 4, "entropy", 2)
        for mode, sign in (("entropy", -1), ("high_entropy", 1)):
            (weights,) = token_weights.weights_from_scores([entropy], mode)
            self.assertGreater(sign * (weights[0] - weights[1]), 0)

        args = hessian_collect.parse_args(
            "--model-path m --data-path d --hessian-dir h --batch-size 1 --token-weight margin "
            "--token-weight-num-logprobs 2 --token-weight-floor 0 --token-weight-window 2".split()
        )
        prompt = {"prompt_token_ids": [1, 2, 3]}
        output = SimpleNamespace(**prompt, prompt_logprobs=rows)
        llm = SimpleNamespace(generate=lambda prompts, params: [output])
        with patch.dict(sys.modules, vllm=SimpleNamespace(SamplingParams=SimpleNamespace)):
            col = hessian.HessianCollector()
            table = hessian_collect.run_token_weight_pass(
                llm, [prompt], args, SimpleNamespace(vocab_size=4)
            )
        expected = torch.tensor([6 / 7, 8 / 7, 1])
        torch.testing.assert_close(table.weights[0], expected)
        col.token_weights = table
        ids = torch.tensor(prompt["prompt_token_ids"])
        for part in (slice(0, 1), slice(1, 3)):
            table(None, (ids[part], torch.arange(3)[part]), {})
            col.observe("o_proj", ids[part, None].float(), False)
            table.clear(None, (), None)
        table.check_complete()
        self.assertIsNone(table.current)
        self.assertEqual(col.counts["o_proj"], 3)
        torch.testing.assert_close(col.H["o_proj"].squeeze(), (expected * ids.square()).mean())
        table(None, (), {"positions": torch.tensor([3])})
        routes = col.moe_row_weights(torch.tensor([[0, 1]]), None)
        torch.testing.assert_close(routes, torch.tensor([[0.5, 0.5]]))
        with self.assertRaisesRegex(ValueError, "reordered"):
            token_weights.TokenWeights([ids], [expected])(None, (ids.flip(0), torch.arange(3)), {})

    @patch.dict(environ, VLLM_COLLECT_HESSIAN="1", VLLM_HESSIAN_GATE_WEIGHT="router")
    def test_moe_gate_token_product_stride_and_rank_floor(self):
        from angelslim.compressor.quant.vllm_calib import hessian, hooks
        from angelslim.compressor.quant.vllm_calib.token_weights import TokenWeights

        with patch.dict(sys.modules, vllm=None):
            col = hessian.HessianCollector()
        token = torch.tensor([0.5, 1.5, 1.0])
        col.token_weights = TokenWeights([torch.arange(3)], [token])
        col.token_weights(None, (), {"positions": torch.arange(3)})
        col.gate_power = 2
        ids = torch.tensor([[0, 1], [0, 1], [1, 0]])
        gates = torch.tensor([[0.75, 0.25], [0.5, 0.5], [0.0, 0.0]])
        w1 = torch.empty(2, 1)
        x = torch.arange(1, 7, dtype=torch.float32)[:, None]
        triton = SimpleNamespace(moe_kernel_quantize_input=lambda a: (a, None))

        def apply(*args, **kwargs):
            col.row_stride = 2
            triton.moe_kernel_quantize_input(x)

        triton.TritonExperts = type("TritonExperts", (), {"apply": apply})
        linear = {"vllm.model_executor.layers.linear": SimpleNamespace(LinearBase=nn.Linear)}
        modules = {"experts": SimpleNamespace(w13_weight=w1)}
        with (
            patch.dict(sys.modules, linear),
            patch.object(hessian, "get_collector", return_value=col),
            patch.object(hooks, "_triton_module", return_value=triton),
            patch.multiple(hooks, _installed=False, _observers=[], _scale_observers=[]),
            patch.object(hooks, "find_moe_layers", return_value=modules),
        ):
            hessian.setup_hessian_hooks(nn.Module())
            triton.TritonExperts().apply(None, x[::2], w1, None, gates, ids, None, -1)
            with self.assertRaisesRegex(ValueError, "topk_weights"):
                triton.TritonExperts().apply(None, x[::2], w1, None, gates[:, :1], ids, None, -1)
        down = "experts.down_proj"
        torch.testing.assert_close(col.H[down].flatten(), torch.tensor([6.0, 25.0]))
        self.assertEqual(col.moe_stats[down], {"min": 1.0, "max": 6.0})
        self.assertEqual(col.counts[down], [2, 1])
        shared = col.H["experts.gate_up_proj"].squeeze()
        torch.testing.assert_close(shared, (token * x[::2, 0].square()).mean())
        meta = col.dump(self.run)
        self.assertEqual(meta["groups"][down]["tokens"], 2)
        self.assertNotIn("experts.1.down_proj", meta["modules"])


if __name__ == "__main__":
    unittest.main()
