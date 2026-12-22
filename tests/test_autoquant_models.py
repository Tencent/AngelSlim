# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for topology, recipe selection, calibration and reuse."""

import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import save_file

from angelslim.compressor.quant.vllm_calib.llm import flatten_angelslim_yaml
from tools.autoquant.quant import genconfig, run_ptq
from tools.autoquant.quant.adapters import detect


class ModelRoutes(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.model = self.run / "source"
        self.model.mkdir()
        self.data = self.run / "calibration.jsonl"
        self.data.write_text('{"applied_message":"calibration text"}\n')
        self.spec = {
            "base": {"model_path": "source", "dataset": {"data_path": self.data.name}},
            "variants": {"anchor": {}},
        }

    def source(self, model_type, keys, **attrs):
        cfg = {"model_type": model_type, "num_hidden_layers": 3, **attrs}
        (self.model / "config.json").write_text(json.dumps(cfg))
        index = dict.fromkeys(keys, "input.safetensors")
        (self.model / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
        return index

    def experts(self, start, stop):
        return [
            f"model.layers.{i}.mlp.experts.{j}.{leaf}_proj.weight"
            for i in range(start, stop)
            for j in range(2)
            for leaf in ("gate", "up", "down")
        ]

    def test_dense_layer_zero_without_moe_stats(self):
        keys = [f"model.layers.{i}.self_attn.q_proj.weight" for i in range(3)]
        index = self.source("qwen3", keys)
        self.spec["linear_scan"] = {"anchor": "anchor", "layers": [0]}
        variants = genconfig.generate(self.spec, self.run)
        anchor = variants["anchor"]
        self.assertEqual(anchor["compression"]["quantization"]["name"], "mixed")
        self.assertNotIn("moe_stats_out", flatten_angelslim_yaml(anchor))
        self.assertIn("hessian_dir", flatten_angelslim_yaml(anchor))
        hits, experts, fallback = genconfig.verify(variants["anchor_skip_l0"], index)
        self.assertEqual(len(hits["dense"]), 2)
        self.assertNotIn("model.layers.0.self_attn.q_proj", hits["dense"])
        self.assertFalse(experts or fallback)
        self.spec["variants"]["bad"] = {"fallback_layers": [0]}
        with self.assertRaisesRegex(ValueError, "routed experts"):
            genconfig.generate(self.spec, self.run)

    def test_data_free_rtn_exports_without_cache_or_data(self):
        keys = [f"model.layers.{i}.self_attn.o_proj.weight" for i in range(2)]
        index = self.source("qwen3", keys)
        save_file(
            {k: torch.ones(32, 128, dtype=torch.bfloat16) for k in index},
            self.model / "input.safetensors",
        )
        del self.spec["base"]["dataset"]
        self.spec["variants"] = {"rtn": {"groups": {"dense": {"algorithm": "rtn"}}}}
        cfg = genconfig.generate(self.spec, self.run)["rtn"]
        self.assertNotIn("calibrate", cfg["compression"])
        self.assertNotIn("dataset", cfg)
        path = self.run / "rtn.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        with self.assertRaisesRegex(ValueError, "data-free"):
            run_ptq.preflight(path, True)
        config, manifest = run_ptq.preflight(path, False)
        self.assertIsNone(manifest["cache_dir"])
        self.assertFalse(manifest["is_moe"])
        run_ptq.produce(config, manifest, self.run)
        self.assertTrue((Path(manifest["ckpt_path"]) / "config.json").is_file())
        self.assertEqual(manifest["quantized_tensors"], {"dense": 2})
        self.assertFalse((self.run / "checkpoints/.calibration").exists())

    def test_qwen_moe_budget_and_split_experts(self):
        keys = self.experts(0, 3) + [f"model.layers.{i}.self_attn.o_proj.weight" for i in range(3)]
        index = self.source("qwen3_moe", keys, num_experts=2)
        self.spec["base"].update(fallback_format="fp8_block", max_fallback_ratio=0.5)
        self.spec["variants"]["fallback"] = {"fallback_layers": [0]}
        self.spec["linear_scan"] = {"anchor": "anchor", "group": "attention", "layers": [1]}
        variants = genconfig.generate(self.spec, self.run)
        hits, experts, fallback = genconfig.verify(variants["fallback"], index)
        self.assertEqual(experts, {0, 1, 2})
        self.assertEqual(fallback, {0})
        self.assertEqual(len(hits["moe_fp8_block_fallback"]), 6)
        self.assertEqual(len(hits["routed"]), 12)
        self.assertIn("moe_stats_out", flatten_angelslim_yaml(variants["anchor"]))
        self.assertEqual(len(genconfig.verify(variants["anchor_skip_l1"], index)[0]["routed"]), 18)
        self.spec["variants"]["fallback"] = {"fallback_layers": [0, 1]}
        with self.assertRaisesRegex(ValueError, "budget"):
            genconfig.generate(self.spec, self.run)

    def test_explicit_whole_moe_exclusion_is_not_a_partial_group(self):
        index = self.source(
            "qwen2_moe",
            self.experts(0, 3) + [f"model.layers.{i}.self_attn.o_proj.weight" for i in range(3)],
        )
        cfg = genconfig.generate(self.spec, self.run)["anchor"]
        ignore = cfg["compression"]["quantization"]["ignore_layers"]
        ignore.append(r"re:model\.layers\.0\..*")
        self.assertEqual(genconfig.verify(cfg, index)[1], {1, 2})
        ignore.append(r"re:model\.layers\.1\.mlp\.experts\.0\.gate_proj$")
        with self.assertRaisesRegex(ValueError, "partial"):
            genconfig.verify(cfg, index)

    def test_rtn_expert_stats_are_collected_alongside_linear_gptq(self):
        index = self.source(
            "glm_moe_dsa",
            self.experts(1, 3) + [f"model.layers.{i}.self_attn.o_proj.weight" for i in range(3)],
        )
        self.spec["variants"]["swap"] = {
            "groups": {"fp8_dense": {"algorithm": "gptq"}, "nvfp4_moe": {"algorithm": "rtn"}}
        }
        cfg = genconfig.generate(self.spec, self.run)["swap"]
        flat = flatten_angelslim_yaml(cfg)
        self.assertIn("moe_stats_out", flat)
        self.assertTrue(re.search(flat["modules"], "model.layers.0.self_attn.o_proj"))
        self.assertTrue(re.search(flat["modules"], "model.layers.1.mlp.experts.gate_up_proj"))
        self.assertEqual(genconfig.verify(cfg, index)[1], {1, 2})

    def test_glm_uses_checkpoint_depth_not_a_fixed_draft_id(self):
        keys = self.experts(1, 4) + [
            f"model.layers.{i}.self_attn.q_a_proj.weight" for i in range(4)
        ]
        index = self.source("glm_moe_dsa", keys, n_routed_experts=2)
        self.spec["base"]["calibrate"] = {"tp_size": 1}
        auto = genconfig.generate(self.spec, self.run)["anchor"]
        hits, experts, _ = genconfig.verify(auto, index)
        self.assertEqual(experts, {1, 2})
        self.assertEqual(len(hits["fp8_dense"]), 3)
        hooks = auto["compression"]["calibrate"]["args"]["modules"]
        self.assertTrue(re.search(hooks, "model.layers.1.mlp.experts.gate_up_proj"))
        self.assertFalse(re.search(hooks, "model.layers.3.mlp.experts.gate_up_proj"))
        existing = genconfig.generate(
            self.spec, self.run, template="configs/glm5/ptq/mixed/glm5_nvfp4_gptq.yaml"
        )["anchor"]
        calib = existing["compression"]["calibrate"]
        self.assertNotIn("stats_dir", calib)
        self.assertNotIn("hessian_dir", calib)
        self.assertEqual(calib["distributed_executor_backend"], "mp")
        self.assertEqual(set(genconfig.verify(existing, index)[0]), {"nvfp4_moe"})

    def test_dense_glm_fused_projection_is_not_a_split_up_projection(self):
        from angelslim.models.llm.glm import GLM

        net = torch.nn.Module()
        layer = torch.nn.Module()
        layer.mlp = torch.nn.ModuleDict(
            {k: torch.nn.Linear(2, 4) for k in ("gate_up_proj", "down_proj")}
        )
        net.model = torch.nn.Module()
        net.model.layers = torch.nn.ModuleList([layer])
        fused = "model.layers.0.mlp.gate_up_proj"
        model = SimpleNamespace(
            model=net,
            block_name="model.layers",
            skip_layer_names=lambda: ["down_proj"],
            quant_config=SimpleNamespace(
                quant_algo_info={}, custom_observe_layers_names="default"
            ),
            weight_observer_amax_dict={fused: 3},
            input_observer_amax_dict={fused: 4},
        )
        self.assertEqual(set(GLM.get_observer_layers(model)), {fused})
        self.assertEqual(GLM.fuse_observer_amax(model, layer, fused), (3, 4))

    def test_native_glm_fp8_checks_every_planned_scale(self):
        targets = ["model.layers.0.mlp." + key for key in ("gate_up_proj", "down_proj")]
        tensors = {f"{key}.weight": torch.ones(4, 2) for key in targets}
        tensors[f"{targets[1]}.weight_scale"] = torch.ones(1)
        (self.model / "config.json").write_text('{"quantization_config":{"quant_method":"fp8"}}')
        manifest = {"method": "fp8_dynamic", "fp8_targets": targets}
        save_file(tensors, self.model / "model.safetensors")
        with self.assertRaisesRegex(ValueError, "gate_up_proj"):
            run_ptq.check_export(self.model, manifest)
        tensors[f"{targets[0]}.weight_scale"] = torch.ones(1)
        save_file(tensors, self.model / "model.safetensors")
        run_ptq.check_export(self.model, manifest)
        self.assertEqual(manifest["quantized_tensors"], {"fp8_dynamic": 2})

    def test_native_ptq_keeps_hub_kernels_off_in_child_only(self):
        with (
            patch.dict(os.environ, {"USE_HUB_KERNELS": "1"}),
            patch.object(run_ptq.subprocess, "run", side_effect=RuntimeError("stop")) as child,
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                run_ptq.native_ptq(self.run / "fp8.yaml", self.run / "out", {})
            self.assertEqual(child.call_args.kwargs["env"]["USE_HUB_KERNELS"], "0")
            self.assertEqual(os.environ["USE_HUB_KERNELS"], "1")
            self.assertFalse((self.run / "out").exists())

    def test_one_group_can_mix_linear_and_experts(self):
        index = self.source(
            "glm_moe_dsa",
            self.experts(1, 3) + [f"model.layers.{i}.self_attn.o_proj.weight" for i in range(3)],
        )
        self.spec["base"]["template"] = "configs/glm5/ptq/mixed/glm5_mxfp8.yaml"
        self.spec["linear_scan"] = {"anchor": "anchor", "layers": [1]}
        variants = genconfig.generate(self.spec, self.run)
        hits, experts, fallback = genconfig.verify(variants["anchor_skip_l1"], index)
        self.assertEqual(experts, {1, 2})
        self.assertFalse(fallback)
        self.assertNotIn("model.layers.1.self_attn.o_proj", hits["mxfp8"])
        self.assertIn("model.layers.1.mlp.experts.0.down_proj", hits["mxfp8"])

    def test_ptq_is_not_a_mixed_recipe(self):
        self.source("qwen3", ["model.layers.0.self_attn.q_proj.weight"])
        self.spec["base"]["template"] = "configs/qwen3/ptq/int4_gptq/qwen3-0_6b_int4_gptq.yaml"
        self.spec["variants"]["control"] = {"quant_method": {"actorder": False}}
        variants = genconfig.generate(self.spec, self.run)
        comp = variants["control"]["compression"]
        self.assertEqual(comp["name"], "PTQ")
        self.assertFalse(comp["quantization"]["quant_method"]["actorder"])
        self.assertEqual(comp["quantization"]["quant_method"]["group_size"], 128)
        self.assertNotIn("calibrate", comp)
        self.spec["linear_scan"] = {"anchor": "anchor"}
        with self.assertRaisesRegex(ValueError, "PTQWeightOnly"):
            genconfig.generate(self.spec, self.run)

    def test_vlm_vision_layers_are_protected(self):
        keys = [
            "model.language_model.layers.0.self_attn.q_proj.weight",
            "model.visual.blocks.0.mlp.up_proj.weight",
        ]
        index = self.source(
            "qwen3_5", keys, vision_config={}, text_config={"num_hidden_layers": 1}
        )
        cfg = genconfig.generate(self.spec, self.run)["anchor"]
        hits = genconfig.verify(cfg, index)[0]["int8"]
        self.assertEqual(hits, {"model.language_model.layers.0.self_attn.q_proj"})
        self.assertNotIn("dataset", cfg)

    def test_unknown_incomplete_and_mismatched_models_fail(self):
        for config in (
            {"model_type": "unknown"},
            {"model_type": "qwen3", "architectures": ["Glm4ForCausalLM"]},
            {"model_type": "qwen3_moe", "num_experts": 8},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                detect(config, ["model.layers.0.self_attn.o_proj.weight"])
        self.source("qwen3", ["model.layers.0.self_attn.q_proj.weight"])
        with self.assertRaisesRegex(ValueError, "does not match"):
            genconfig.generate(
                self.spec, self.run, template="configs/glm5/ptq/mixed/glm5_mxfp8.yaml"
            )


if __name__ == "__main__":
    unittest.main()
