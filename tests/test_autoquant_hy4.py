# SPDX-License-Identifier: Apache-2.0
"""Offline checks of the HY4 search templates and text runtime using synthetic inputs."""

import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from angelslim.compressor.quant.vllm_calib import hy4_text, llm
from tools.autoquant.check_runtime import inspect_config
from tools.autoquant.judger import engine, execution
from tools.autoquant.judger.emulation import LinearQDQWorker
from tools.autoquant.quant import check_calib_data, genconfig, run_ptq

QUANT = genconfig.ROOT / "tools/autoquant/quant"


class HY4TextTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "bf16"
        self.model.mkdir()
        self.cfg = self.model / "config.json"
        self.text = {
            "model_type": "hy_v4_v1",
            "hidden_size": 32,
            "num_hidden_layers": 2,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "mlp_layer_types": ["dense", "sparse"],
            "index_topk": 64,
            "swiglu_limit": 10,
            "learnable_sink": True,
        }
        self.config = {
            "architectures": [hy4_text.ARCH],
            "model_type": "hy_v4_vl_v1",
            "text_config": self.text,
            "vision_config": {"hidden_size": 64},
            "image_token_id": 101,
        }
        self.cfg.write_text(json.dumps(self.config))
        env = patch.dict(os.environ, VLLM_BATCH_INVARIANT="0")
        env.start()
        self.addCleanup(env.stop)

    def test_architecture_must_match_the_registered_class(self):
        registry = SimpleNamespace(get_supported_archs=lambda: ["HYV4FlashForCausalLM"])
        with (
            patch.dict(sys.modules, {"vllm": SimpleNamespace(ModelRegistry=registry)}),
            patch.object(engine, "version", return_value="test"),
        ):
            engine.check_architecture({"architectures": ["HYV4FlashForCausalLM"]})
            with self.assertRaisesRegex(ValueError, "no registered"):
                engine.check_architecture(
                    {"architectures": ["HYV4FlashVLForConditionalGeneration"]}
                )

    def test_opt_in_resolves_config_without_modifying_checkpoint(self):
        before = self.cfg.read_bytes()
        parsed = SimpleNamespace(
            architectures=[hy4_text.ARCH],
            model_type=hy4_text.MODEL_TYPE,
            text_config=SimpleNamespace(**self.text),
        )

        def load(path, *, trust_remote_code, hf_overrides_kw):
            self.assertEqual(Path(path), self.model)
            self.assertFalse(trust_remote_code)
            self.assertEqual(hf_overrides_kw, {"model_type": "hy_v4_vl"})
            return parsed

        info = inspect_config(self.model, [hy4_text.ARCH], load, hy4_text_only=True)
        self.assertEqual(info["resolved_model_type"], "hy_v4_vl")
        self.assertEqual(self.cfg.read_bytes(), before)
        parsed.text_config.learnable_sink = False
        info = inspect_config(self.model, [hy4_text.ARCH], load, hy4_text_only=True)
        self.assertIn("changed during resolution", info["config_error"])
        self.assertNotIn("parsed_config", info)

    def test_rejects_wrong_architecture_inconsistent_pair_and_bad_shapes(self):
        for changes in (
            {"architectures": ["HYV4FlashVLForConditionalGeneration"]},
            {"model_type": "other"},
            {"text_config": {**self.text, "model_type": "hy_v4"}},
            {"text_config": {**self.text, "num_experts_per_tok": 9}},
            {"text_config": {**self.text, "indexer_types": ["full"]}},
            {"num_hidden_layers": 3},
            {"vision_config": None},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.cfg.write_text(json.dumps({**self.config, **changes}))
                hy4_text.text_options(self.model)
        self.config["model_type"] = "hy_v4_vl"
        self.text["model_type"] = "hy_v4"
        self.cfg.write_text(json.dumps(self.config))
        self.assertTrue(hy4_text.text_options(self.model)["language_model_only"])
        with (
            patch.dict(os.environ, VLLM_BATCH_INVARIANT="1"),
            self.assertRaisesRegex(ValueError, "BATCH_INVARIANT"),
        ):
            hy4_text.text_options(self.model)

    def test_bf16_only_offload_and_shared_collector_policy(self):
        parser = argparse.ArgumentParser()
        engine.add_engine_args(parser)
        args = parser.parse_args(["--hy4-text-only", "--bf16-expert-offload-gb", "4.5"])
        args.model = args.model_path = self.model
        common = engine.engine_options(args)
        self.assertNotIn("cpu_offload_gb", common)
        self.assertFalse(common["async_scheduling"])
        self.assertFalse(common["numa_bind"])
        self.assertEqual(engine.kernel_options(args), {})
        bf16 = engine.reference_options(args)
        self.assertEqual(bf16["kernel_config"], {"moe_backend": "triton"})
        self.assertEqual(bf16["cpu_offload_gb"], 4.5)
        self.assertEqual(
            bf16["cpu_offload_params"], ["routed_experts.w13_weight", "routed_experts.w2_weight"]
        )
        collector = hy4_text.collector_options(args)
        self.assertFalse(collector["enable_prefix_caching"])
        for key, value in collector.items():
            self.assertEqual({**common, **bf16}[key], value)
        args.trust_remote_code = True
        with self.assertRaisesRegex(ValueError, "built-in"):
            engine.engine_options(args)
        for key, value in (("enable_mtp", True), ("hf_overrides", {"model_type": "other"})):
            with patch.object(args, key, value, create=True), self.assertRaises(ValueError):
                hy4_text.collector_options(args)
        for bad in (-1, float("nan"), float("inf"), "4", True):
            with self.subTest(gib=bad), self.assertRaises(ValueError):
                hy4_text.expert_offload(bad)
        args.hy4_text_only = False
        with self.assertRaisesRegex(ValueError, "requires"):
            engine.engine_options(args)
        args.bf16_expert_offload_gb = 0
        self.assertEqual(hy4_text.collector_options(args), {})
        self.assertEqual(engine.reference_options(args), {})
        self.assertNotIn("language_model_only", engine.engine_options(args))

    def test_worker_requires_active_fp32_sinks_sparse_prefill_and_clamp(self):
        model = type(hy4_text.ARCH, (), {})()
        model.config = SimpleNamespace(text_config=SimpleNamespace(**self.text))
        impl = SimpleNamespace(sinks=SimpleNamespace(dtype="torch.float32"))
        attn = SimpleNamespace(mla_attn=SimpleNamespace(impl=impl))
        moe = SimpleNamespace(swiglu_limit=10)
        layers = [
            ("0.self_attn", attn),
            ("1.self_attn", attn),
            ("1.mlp.experts.routed_experts", SimpleNamespace(moe_config=moe)),
        ]
        model.named_modules = lambda: layers
        worker = LinearQDQWorker()
        worker.get_model = lambda: model
        attention = SimpleNamespace(sparse_mla_force_mqa=True)
        worker.vllm_config = SimpleNamespace(attention_config=attention)
        profile = worker.autoquant_hy4_text_profile()
        self.assertEqual((profile["sink_layers"], profile["moe_layers"]), (2, 1))
        for obj, key, value in (
            (model, "visual", object()),
            (impl, "sinks", None),
            (impl.sinks, "dtype", "torch.bfloat16"),
            (moe, "swiglu_limit", None),
            (attention, "sparse_mla_force_mqa", False),
            (model, "named_modules", lambda: layers[1:]),
            (model, "named_modules", lambda: layers[:-1]),
        ):
            with (
                self.subTest(key=key),
                patch.object(obj, key, value, create=True),
                self.assertRaises(ValueError),
            ):
                worker.autoquant_hy4_text_profile()

    def test_collectors_share_model_args_and_trust_policy(self):
        parser = argparse.ArgumentParser()
        llm.add_model_args(parser)
        args = parser.parse_args(["--model-path", str(self.model)])
        # An absent CLI option must not override values supplied by a YAML file.
        self.assertIsNone(args.hy4_text_only)
        self.assertIsNone(args.bf16_expert_offload_gb)
        with (
            patch.object(llm, "hf_config") as config,
            patch("transformers.AutoTokenizer.from_pretrained") as tokenizer,
        ):
            llm.collector_hf_inputs(args, hy4_text.collector_options(args))
            config.assert_called_once_with(str(self.model), None, trust_remote_code=True)
            tokenizer.assert_called_once_with(str(self.model), trust_remote_code=True)
            args.hy4_text_only = True
            llm.collector_hf_inputs(args, hy4_text.collector_options(args))
            config.assert_called_with(
                str(self.model), {"model_type": "hy_v4_vl"}, trust_remote_code=False
            )
            tokenizer.assert_called_with(str(self.model), trust_remote_code=False)

    def test_collectors_reject_images_before_building_text_prompts(self):
        data = self.root / "input.jsonl"
        data.write_text('{"text":"hello","images":["image.png"]}\n', encoding="utf-8")
        args = SimpleNamespace(
            ptq_data_path=data,
            num_samples=0,
            image_dir=None,
            max_length=64,
            max_images_per_prompt=2,
            hy4_text_only=True,
        )
        with patch.object(llm, "build_prompts") as build:
            with self.assertRaisesRegex(ValueError, "cannot use images"):
                llm.load_rollout_prompts(args, "tokenizer", 101)
            build.assert_not_called()
            args.hy4_text_only = False
            llm.load_rollout_prompts(args, "tokenizer", 101)
            build.assert_called_once_with(
                [{"text": "hello", "images": ["image.png"]}],
                "tokenizer",
                str(self.root / "images"),
                101,
                64,
                2,
            )

    def test_auto_template_keeps_draft_and_vision_unquantized(self):
        index = dict.fromkeys(
            [
                "model.layers.1.self_attn.linear_gate.weight",
                "model.layers.1.mlp.experts.gate_up_proj",
                "model.layers.1.mlp.experts.down_proj",
                "model.mtp_layers.0.self_attn.linear_gate.weight",
                "model.mtp_layers.0.mlp.experts.gate_up_proj",
                "model.mtp_layers.0.mlp.experts.down_proj",
                "model.dfly_layers.0.self_attn.o_proj.weight",
                "visual.proj.weight",
            ],
            "test.safetensors",
        )
        (self.root / "data.jsonl").touch()
        spec = {
            "base": {
                "model_path": str(self.model),
                "dataset": {"data_path": "data.jsonl"},
                "calibrate": {"args": {"hy4_text_only": True, "bf16_expert_offload_gb": 6}},
            },
            "variants": {"grid": {}},
        }
        with patch.object(genconfig, "model_keys", return_value=index):
            cfg = genconfig.generate(spec, self.root)["grid"]
        args = cfg["compression"]["calibrate"]["args"]
        self.assertFalse(args["enable_mtp"])
        self.assertEqual(args["bf16_expert_offload_gb"], 6)
        hits, routed, fallback = genconfig.verify(cfg, index)
        self.assertEqual(set(hits), {"linear_mxfp8", "moe_fp8"})
        self.assertEqual((routed, fallback), ({1}, set()))
        with self.assertRaisesRegex(ValueError, "require-images"):
            check_calib_data.check_config(
                cfg, require_images=True, requirements=("vllm", True, False)
            )
        with patch.dict(args, enable_mtp=True), self.assertRaisesRegex(ValueError, "without MTP"):
            genconfig.verify(cfg, index)
        with (
            patch.dict(args, hy4_text_only=False),
            self.assertRaisesRegex(ValueError, "requires hy4_text_only"),
        ):
            genconfig.verify(cfg, index)

    def test_flash_template_checks_groups_drafts_and_collection(self):
        index = dict.fromkeys(
            [
                "model.layers.0.self_attn.linear_gate.weight",
                "model.layers.1.self_attn.linear_gate.weight",
                "model.layers.1.mlp.experts.gate_up_proj",
                "model.layers.1.mlp.experts.down_proj",
                "model.mtp_layers.0.self_attn.linear_gate.weight",
                "model.mtp_layers.0.mlp.experts.gate_up_proj",
                "model.mtp_layers.0.mlp.experts.down_proj",
                "model.dfly_layers.0.self_attn.o_proj.weight",
            ],
            "test.safetensors",
        )
        spec = yaml.safe_load((QUANT / "search.example.yaml").read_text())
        data = self.root / spec["base"]["dataset"]["data_path"]
        data.parent.mkdir()
        data.touch()
        with patch.object(genconfig, "model_keys", return_value=index):
            variants = genconfig.generate(spec, self.root, model=self.model)
        self.assertEqual(set(variants), set(spec["variants"]))
        cfg = variants["anchor"]
        hits, layers, fallback = genconfig.verify(cfg, index)
        self.assertEqual((layers, fallback), ({1}, set()))
        self.assertEqual(hits["linear_mxfp8"], {"model.layers.1.self_attn.linear_gate"})
        comp = cfg["compression"]
        groups = comp["quantization"]["config_groups"]
        self.assertEqual({g["format"] for g in groups.values()}, {"fp8_block", "mxfp8"})
        for name in ("mtp_moe_fp8", "mtp_linear_mxfp8", "dfly_fp8"):
            self.assertEqual(groups[name]["algorithm"], "rtn")
        self.assertFalse(comp["calibrate"]["args"]["enable_mtp"])
        self.assertNotIn("moe_stats_out", llm.flatten_angelslim_yaml(cfg))
        for name in ("linear_mxfp8", "moe_fp8", "mtp_moe_fp8"):
            with patch.dict(groups[name], format="int8_channel"):
                with self.assertRaisesRegex(ValueError, "expected one of"):
                    genconfig.verify(cfg, index)
        comp["calibrate"]["args"]["modules"] = "experts"
        with self.assertRaisesRegex(ValueError, "collection filter misses"):
            genconfig.verify(cfg, index)

    def test_text_example_exports_fp8_without_calibration(self):
        import torch
        from safetensors.torch import save_file

        tensors = {
            "model.layers.1.self_attn.o_proj.weight": torch.ones(32, 32, dtype=torch.bfloat16),
            "model.layers.1.mlp.experts.gate_up_proj": torch.ones(8, 64, 32, dtype=torch.bfloat16),
            "model.layers.1.mlp.experts.down_proj": torch.ones(8, 32, 32, dtype=torch.bfloat16),
        }
        save_file(tensors, self.model / "model.safetensors")
        spec = yaml.safe_load((QUANT / "search.hy4-text.yaml").read_text())
        spec["base"]["num_workers"] = 1
        cfg = genconfig.generate(spec, self.root, model=self.model)["grid"]
        self.assertNotIn("dataset", cfg)
        self.assertNotIn("calibrate", cfg["compression"])
        path = self.root / "grid.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        config, manifest = run_ptq.preflight(path, False)
        self.assertEqual(manifest["inputs"]["collector"], "none")
        self.assertEqual(manifest["formats"], {"linear_mxfp8": "mxfp8", "moe_fp8": "fp8_block"})
        with patch.object(run_ptq, "collect", side_effect=AssertionError):
            run_ptq.produce(config, manifest, self.root)
        self.assertEqual(manifest["quantized_tensors"], {"linear_mxfp8": 1, "moe_fp8": 24})
        self.assertFalse(manifest["gptq_fallbacks"])

    def test_no_vision_precompute_in_text_mode(self):
        config = SimpleNamespace(
            model_config=SimpleNamespace(model_path=self.model),
            compression_config=SimpleNamespace(
                calibrate=SimpleNamespace(tp_size=1, args={"hy4_text_only": True}),
                quantization=None,
            ),
        )
        with (
            patch("torch.cuda.device_count", return_value=1),
            patch("angelslim.compressor.quant.ckpt_convert.run_calibration") as calibrate,
            patch.object(run_ptq.subprocess, "run") as spawn,
        ):
            run_ptq.collect(config, self.cfg, self.root)
            spawn.assert_not_called()
            calibrate.assert_called_once()

    def test_multiprocessing_is_part_of_the_protocol(self):
        with patch.dict(os.environ, VLLM_ENABLE_V1_MULTIPROCESSING="0"):
            sync = execution.determinism()
        with patch.dict(os.environ, VLLM_ENABLE_V1_MULTIPROCESSING="1"):
            self.assertNotEqual(sync, execution.determinism())
