# SPDX-License-Identifier: Apache-2.0
"""Offline calibration data, model options and text-only checks."""

import argparse
import json
import os
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml
from PIL import Image

from angelslim.compressor.quant.vllm_calib import hessian_collect, llm
from tools.autoquant.check_runtime import inspect_config
from tools.autoquant.judger import engine
from tools.autoquant.judger.emulation import LinearQDQWorker
from tools.autoquant.quant import genconfig, prepare, run_ptq
from tools.autoquant.quant.adapters import hy4


class ByteTokenizer:
    """A token cut inside an emoji decodes to a replacement character."""

    def encode(self, text, *, add_special_tokens):
        return list(text.encode("utf-8"))

    def decode(self, ids, *, clean_up_tokenization_spaces):
        return bytes(ids).decode("utf-8", errors="replace")


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "raw.jsonl"
        self.out = self.root / "prepared.jsonl"

    def test_text_collectors_preserve_valid_tokens_even_when_pad_is_eos(self):
        import torch

        args = SimpleNamespace(
            dataset="TextDataset", ptq_data_path=str(self.src), max_length=4, num_samples=0
        )
        tokenizer = SimpleNamespace(pad_token_id=7, eos_token_id=7)
        rows = [
            {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([mask])}
            for ids, mask in (
                ([7, 7, 5, 7], [0, 0, 1, 1]),
                ([6, 7, 7, 7], [1, 1, 0, 0]),
            )
        ]
        expected = [{"prompt_token_ids": [5, 7]}, {"prompt_token_ids": [6, 7]}]
        with patch(
            "angelslim.data.dataloader.DataLoaderFactory.create_data_loader", return_value=rows
        ):
            self.assertEqual(llm.text_prompts(args, tokenizer), expected)
            self.assertEqual(hessian_collect.build_inputs(args, tokenizer, None), (expected, 0))
            rows[1]["attention_mask"].zero_()
            with self.assertRaisesRegex(ValueError, "empty calibration prompt at sample 1"):
                llm.text_prompts(args, tokenizer)

    def test_mxfp4_activation_scheme(self):
        from angelslim.compressor.quant.ckpt_convert.convert import build_groups

        def scheme(**options):
            spec = dict(format="mxfp4", targets=["q_proj"], **options)
            return build_groups({"attention": spec})[0].fmt.cs_scheme()

        base = scheme()
        self.assertEqual(base, scheme(act="none"))
        self.assertIsNone(base["input_activations"])
        dynamic = scheme(act="mxfp8")
        self.assertEqual(dynamic["weights"], base["weights"])
        self.assertEqual(
            dynamic["input_activations"],
            {**base["weights"], "dynamic": True, "num_bits": 8},
        )
        with self.assertRaisesRegex(ValueError, "mxfp4 act"):
            scheme(act="fp8")

    def test_direct_mixed_calibration_includes_rtn_expert_stats(self):
        from angelslim.compressor.quant import ckpt_convert

        groups = {
            "attn": dict(format="fp8_block", targets=["q_proj"], algorithm="gptq"),
            "experts": dict(format="nvfp4", targets=["mlp.experts"], algorithm="rtn"),
        }
        spec = ckpt_convert.ConvertSpec(str(self.root), "out", groups)
        (self.root / "config.json").write_text("{}")
        keys = ["self_attn.q_proj", "self_attn.o_proj", "mlp.experts.0.up_proj"]
        index = {f"model.layers.0.{k}.weight": "a.safetensors" for k in keys}
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
        config = SimpleNamespace(
            global_config=SimpleNamespace(save_path=str(self.root)),
            model_config=SimpleNamespace(model_path=spec.model_path),
            dataset_config=SimpleNamespace(data_path="data.jsonl"),
            compression_config=SimpleNamespace(
                calibrate=SimpleNamespace(
                    backend="vllm", args={}, stats_dir=None, hessian_dir=None
                ),
                quantization=SimpleNamespace(
                    name="mixed", config_groups=groups, algorithm="rtn", gptq={}
                ),
            ),
        )
        with (
            patch.object(ckpt_convert, "spec_from_config", return_value=spec),
            patch.object(ckpt_convert.subprocess, "run", side_effect=RuntimeError("stop")) as run,
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            ckpt_convert.run_calibration(config, "recipe.yaml", fit_plan=False)
        cmd = run.call_args.args[0]
        self.assertIn("--moe-stats-out", cmd)
        modules = re.compile(cmd[cmd.index("--modules") + 1])
        self.assertRegex("model.layers.0.self_attn.qkv_proj", modules)
        self.assertRegex("model.layers.0.mlp.experts.gate_up_proj", modules)
        self.assertNotRegex("model.layers.0.self_attn.o_proj", modules)

    def render(self, rows, *options, hf=True, tokenizer=None):
        self.src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        argv = ["--src", str(self.src), "--out", str(self.out), *options]
        if hf:
            argv.extend(["--hf", str(self.root)])
        self.errors = StringIO()
        with (
            patch.object(prepare, "load_tokenizer", return_value=tokenizer or ByteTokenizer()),
            redirect_stdout(StringIO()),
            redirect_stderr(self.errors),
        ):
            prepare.main(argv)
        return list(prepare.jsonl(self.out))

    def test_defaults_and_lossless_chunking(self):
        text = "ab€🙂cd€xy"
        rows = [{"text": text}, {"text": "end"}]
        whole = self.render(rows, "--ctx", "7", hf=False)
        self.assertEqual([r["applied_message"] for r in whole], [text, "end"])
        for mode in ("whole", "mixed"):
            with self.subTest(mode=mode), self.assertRaises(SystemExit):
                self.render(rows[::-1], "--ctx", "7", "--mode", mode)
            self.assertIn("exceed --ctx", self.errors.getvalue())
            self.assertEqual(list(prepare.jsonl(self.out)), whole)  # no partial replacement
        chunks = self.render(rows, "--ctx", "7", "--mode", "chunked")
        parts = [r["applied_message"] for r in chunks]
        self.assertEqual("".join(parts[:-1]), text)
        self.assertEqual(parts[-1], "end")
        self.assertTrue(all(len(p.encode()) <= 7 for p in parts))

    def test_explicit_utf8_safe_cuts(self):
        rows = [{"text": "€🙂middle🙂★"}]
        for mode, strategy, expected in (
            ("whole", "head", "€🙂mid"),
            ("mixed", "keep-tail", "€🙂★"),
        ):
            with self.subTest(strategy=strategy):
                (row,) = self.render(rows, "--ctx", "10", "--mode", mode, "--truncate", strategy)
                self.assertEqual(row["applied_message"], expected)
                self.assertEqual(row["truncated"], strategy)
                self.assertIn("truncated 1", self.errors.getvalue())
        with self.assertRaises(SystemExit):
            self.render(rows, "--ctx", "2", "--truncate", "head")
        self.assertIn("boundary", self.errors.getvalue())

    def test_limit_precedes_sampling_and_preserves_chat_options(self):
        class ChatTokenizer(ByteTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                self.options = kwargs
                return messages[0]["content"]

        tokenizer = ChatTokenizer()
        first = {
            "messages": [{"role": "user", "content": "abcdefgh"}],
            "reasoning_effort": "high",
            "tools": [{"type": "function"}],
        }
        options = "--limit 1 --num-samples 1 --max-length 5 --mode chunked".split()
        rows = self.render([first, {"bad": True}], *options, tokenizer=tokenizer)
        self.assertEqual([row["applied_message"] for row in rows], ["abcd", "efgh"])
        self.assertEqual(tokenizer.options["reasoning_effort"], "high")
        self.assertEqual(tokenizer.options["tools"], first["tools"])
        with self.assertRaises(SystemExit):
            self.render([first], "--limit", "1", "--num-samples", "2")

    def test_mixed_preserves_order_sources_and_last_partial_pack(self):
        rows = [
            {"source": "a", "text": "€"},
            {"source": "a", "input": "x", "output": "y"},
            {"data_source": "b", "text": "b"},
            {"topic": "a", "text": "xy"},
            {"source": "a", "text": "HEADmiddleTAIL"},
            {"source": "a", "text": "🙂"},
            {"source": "a", "text": "end"},
            {"source": "a", "text": "z"},
        ]
        result = self.render(rows, "--mode", "mixed", "--ctx", "8", "--truncate", "keep-tail")
        self.assertEqual(
            [r["applied_message"] for r in result],
            ["€\nxy", "b", "xy", "HEADTAIL", "🙂\nend", "z"],
        )
        ids = [key for r in result for key in r.get("packed_ids", [r["id"]])]
        self.assertEqual(ids, [f"{i}:0" for i in range(len(rows))])
        self.assertEqual([r["source"] for r in result], ["a", "b", "a", "a", "a", "a"])
        spec = self.root / "mix.yaml"
        spec.write_text(
            "picks:\n"
            "  - {src: prepared.jsonl, n: 1, where: {source: b}}\n"
            "  - {src: prepared.jsonl, n: 2, where: {source: a}}\n"
        )
        mixed = list(prepare.mix(spec, self.root / "mixed.jsonl"))
        self.assertEqual(sorted(r["source"] for r in mixed), ["a", "a", "b"])

        rows = [{"source": 0, "text": "left"}, {"text": "right"}]
        result = self.render(rows, "--mode", "mixed")
        self.assertEqual([r["source"] for r in result], ["0", "raw"])

    def test_pack_rechecks_non_additive_length_without_truncating(self):
        class ExpandingTokenizer(ByteTokenizer):
            def encode(self, text, **kwargs):
                return super().encode(text, **kwargs) + ([0] * 5 if text == "a\nb" else [])

        options = "--mode mixed --ctx 4 --truncate head".split()
        result = self.render(
            [{"text": "a"}, {"text": "b"}], *options, tokenizer=ExpandingTokenizer()
        )
        self.assertEqual([r["applied_message"] for r in result], ["a", "b"])

    def test_images_never_pack_split_or_truncate(self):
        Image.new("RGB", (2, 2), "red").save(self.root / "one.png")
        span = "<｜hy_image▁start｜><｜hy_image▁pad｜><｜hy_image▁end｜>"
        image = {"text": span, "images": ["one.png"]}
        rows = [{"text": "a"}, image, {"text": "b"}]
        result = self.render(rows, "--mode", "mixed")
        self.assertEqual([r["applied_message"] for r in result], ["a", span, "b"])
        (name,) = result[1]["images"]
        self.assertTrue((self.root / "images" / name).is_file())
        for mode, strategy in (("mixed", "head"), ("whole", "keep-tail"), ("chunked", "error")):
            with self.subTest(mode=mode), self.assertRaises(SystemExit):
                self.render(rows, "--ctx", "8", "--mode", mode, "--truncate", strategy)
            self.assertIn("image record", self.errors.getvalue())
            self.assertEqual(list(prepare.jsonl(self.out)), result)
        with self.assertRaises(SystemExit):
            self.render([{"text": "prefix" + span}], "--ctx", "4", "--truncate", "head")
        self.assertIn("without local images", self.errors.getvalue())
        with self.assertRaises(SystemExit):
            self.render([{"messages": [{"content": [{"type": "image"}]}]}], "--mode", "mixed")
        self.assertIn("corresponding local image", self.errors.getvalue())

    def test_rejects_ambiguous_options(self):
        for args in (("--mode", "mixed"), ("--mode", "chunked"), ("--truncate", "head")):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.render([{"text": "a"}], *args, hf=False)
            self.assertIn("requires --hf", self.errors.getvalue())
        with self.assertRaises(SystemExit):
            self.render([{"text": "a"}], "--mode", "chunked", "--truncate", "keep-tail")
        self.assertIn("cannot be combined", self.errors.getvalue())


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
            "architectures": [hy4.ARCH],
            "model_type": "hy_v4_vl_v1",
            "text_config": self.text,
            "vision_config": {"hidden_size": 64},
            "image_token_id": 101,
        }
        self.cfg.write_text(json.dumps(self.config))
        self.index = dict.fromkeys(
            [
                "model.layers.0.self_attn.linear_gate.weight",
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
        env = patch.dict(os.environ, VLLM_BATCH_INVARIANT="0")
        env.start()
        self.addCleanup(env.stop)

    def preflight(self, cfg, index):
        path = self.root / (Path(cfg["global"]["save_path"]).name + ".yaml")
        path.write_text(yaml.safe_dump(cfg, sort_keys=False))
        before = path.read_bytes()
        (self.model / "test.safetensors").touch()
        with patch.object(genconfig, "model_keys", return_value=index):
            result = run_ptq.preflight(path, False)
        self.assertEqual(path.read_bytes(), before)
        return result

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
            architectures=[hy4.ARCH],
            model_type=hy4.MODEL_TYPE,
            text_config=SimpleNamespace(**self.text),
        )

        def load(path, *, trust_remote_code, hf_overrides_kw):
            self.assertEqual(Path(path), self.model)
            self.assertFalse(trust_remote_code)
            self.assertEqual(hf_overrides_kw, {"model_type": "hy_v4_vl"})
            return parsed

        info = inspect_config(self.model, [hy4.ARCH], load, hy4_text_only=True)
        self.assertEqual(info["resolved_model_type"], "hy_v4_vl")
        self.assertEqual(self.cfg.read_bytes(), before)
        parsed.text_config.learnable_sink = False
        info = inspect_config(self.model, [hy4.ARCH], load, hy4_text_only=True)
        self.assertIn("changed during resolution", info["config_error"])
        self.assertNotIn("parsed_config", info)

    def test_flash_uses_native_vl_resolution(self):
        self.text.update(model_type="hy_v4_flash", architectures=["HYV4FlashForCausalLM"])
        self.config.update(
            model_type="hy_v4_flash", architectures=["HYV4FlashForConditionalGeneration"]
        )
        self.cfg.write_text(json.dumps(self.config))
        parsed = SimpleNamespace(
            architectures=["HYV4FlashVLForConditionalGeneration"],
            model_type="hy_v4_flash_vl",
            text_config=SimpleNamespace(**self.text),
        )
        load = Mock(return_value=parsed)
        registry = SimpleNamespace(get_supported_archs=lambda: parsed.architectures)
        with patch.dict(sys.modules, {"vllm": SimpleNamespace(ModelRegistry=registry)}):
            engine.check_architecture(self.config)
        for text_only in (False, True):
            info = inspect_config(self.model, parsed.architectures, load, hy4_text_only=text_only)
            self.assertEqual(info["architectures"], self.config["architectures"])
            self.assertEqual(info["registered"], parsed.architectures)
            self.assertEqual(info["resolved_model_type"], parsed.model_type)
        cfg = {
            "model": {"model_path": self.model},
            "compression": {"quantization": {"config_groups": {}}},
        }
        args = hy4.HY4.calibration_args(cfg, {"language_model_only": True})
        self.assertEqual(args, info["hy4_text_options"])
        self.assertEqual(args["hf_overrides"], {"model_type": "hy_v4_flash_vl"})
        key = "model.dfly_layers.logit_correction.down_proj.weight"
        (self.model / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {key: "draft.safetensors"}})
        )
        for release in ("0.35.0", "0.36.0"):
            info = inspect_config(self.model, parsed.architectures, load, vllm_version=release)
            self.assertIn("logit_correction", info["config_error"])
        info = inspect_config(
            self.model, parsed.architectures, load, vllm_version="0.36.0rc1.dev763"
        )
        self.assertNotIn("config_error", info)
        parsed.architectures = [hy4.ARCH]
        info = inspect_config(self.model, [hy4.ARCH], load, hy4_text_only=True)
        self.assertIn("changed during resolution", info["config_error"])
        self.text["model_type"] = "hy_v4"
        with self.assertRaises(ValueError):
            hy4.text_options(self.model, config=self.config)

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
                hy4.text_options(self.model)
        self.config["model_type"] = "hy_v4_vl"
        self.text["model_type"] = "hy_v4"
        self.cfg.write_text(json.dumps(self.config))
        self.assertTrue(hy4.text_options(self.model)["language_model_only"])
        with (
            patch.dict(os.environ, VLLM_BATCH_INVARIANT="1"),
            self.assertRaisesRegex(ValueError, "BATCH_INVARIANT"),
        ):
            hy4.text_options(self.model)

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
        cfg = {
            "model": {"model_path": self.model},
            "compression": {"quantization": {"config_groups": {}}},
        }
        options = hy4.HY4.calibration_args(
            cfg, {"language_model_only": True, "cpu_offload_gb": 4.5}
        )
        collector = llm.collector_options(SimpleNamespace(**options, enable_mtp=False))
        self.assertFalse(collector["trust_remote_code"])
        self.assertFalse(collector["enable_prefix_caching"])
        for key, value in collector.items():
            self.assertEqual({**common, **bf16}[key], value)
        args.trust_remote_code = True
        with self.assertRaisesRegex(ValueError, "built-in"):
            engine.engine_options(args)
        for key, value in (
            ("enable_mtp", True),
            ("trust_remote_code", True),
            ("hf_overrides", {"model_type": "other"}),
            ("cpu_offload_params", ["lm_head"]),
            ("language_model_only", "true"),
            ("async_scheduling", True),
            ("dtype", "float16"),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                hy4.HY4.calibration_args(cfg, {**options, key: value})
        for bad in (-1, float("nan"), float("inf"), "4", True):
            with self.subTest(gib=bad), self.assertRaises(ValueError):
                hy4.expert_offload(bad)
        args.hy4_text_only = False
        with self.assertRaisesRegex(ValueError, "requires"):
            engine.engine_options(args)
        args.bf16_expert_offload_gb = 0
        self.assertEqual(engine.reference_options(args), {})
        self.assertNotIn("language_model_only", engine.engine_options(args))

    def test_worker_requires_active_fp32_sinks_sparse_prefill_and_clamp(self):
        model = type(hy4.ARCH, (), {})()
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
        flash = type(hy4.FLASH_ARCH, (), {})()
        flash.config, flash.named_modules = model.config, model.named_modules
        with patch.object(flash.config.text_config, "model_type", "hy_v4_flash"):
            self.assertEqual(hy4.verify_text_model(flash), profile)
            with self.assertRaises(ValueError):
                hy4.verify_text_model(model)
        with patch.object(model.config.text_config, "mlp_layer_types", None):
            self.assertEqual(worker.autoquant_hy4_text_profile()["moe_layers"], 1)
        for obj, key, value in (
            (model, "visual", object()),
            (model.config.text_config, "mlp_layer_types", ["sparse", "sparse"]),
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
        llm.store_true(parser, "--enable-mtp")
        args = parser.parse_args(["--model-path", str(self.model)])
        # An absent CLI option must not override values supplied by a YAML file.
        self.assertIsNone(args.language_model_only)
        self.assertIsNone(args.cpu_offload_gb)
        self.assertEqual(llm.collector_options(args), {})
        with (
            patch.object(llm, "hf_config") as config,
            patch("transformers.AutoTokenizer.from_pretrained") as tokenizer,
        ):
            llm.collector_hf_inputs(args, llm.collector_options(args))
            config.assert_called_once_with(str(self.model), None, trust_remote_code=True)
            tokenizer.assert_called_once_with(str(self.model), trust_remote_code=True)
            args.hf_overrides = {"model_type": "hy_v4_vl"}
            self.assertEqual(llm.collector_options(args), {"hf_overrides": args.hf_overrides})
            text = ["--model-path", str(self.model), "--language-model-only", "--enable-mtp"]
            for flags, trust in (
                ([], False),
                (["--no-trust-remote-code"], False),
                (["--trust-remote-code"], True),
            ):
                parsed = parser.parse_args(text + flags)
                options = llm.collector_options(parsed)
                self.assertTrue(options["language_model_only"])
                llm.collector_hf_inputs(parsed, options)
                config.assert_called_with(str(self.model), None, trust_remote_code=trust)
                tokenizer.assert_called_with(str(self.model), trust_remote_code=trust)
        for key, value in (
            ("trust_remote_code", "false"),
            ("cpu_offload_gb", -1),
            ("cpu_offload_params", ["weight"]),
        ):
            with patch.object(args, key, value), self.assertRaises(ValueError):
                llm.collector_options(args)

    def test_image_preflight_checks_local_images(self):
        data = self.root / "input.jsonl"
        data.write_text('{"applied_message":"image","images":["a.png"]}\n')
        (self.root / "images").mkdir()
        Image.new("RGB", (64, 96)).save(self.root / "images/a.png")
        cfg = {"dataset": {"data_path": str(data)}, "compression": {}}
        result = run_ptq.check_config(cfg, require_images=True, requirements=("vllm", True, False))
        self.assertEqual((result["rows"], result["image_rows"], result["images"]), (1, 1, 1))
        (self.root / "images/a.png").unlink()
        with self.assertRaises(FileNotFoundError):
            run_ptq.check_config(cfg, require_images=True, requirements=("vllm", True, False))

    def test_collectors_reject_images_before_building_text_prompts(self):
        data = self.root / "input.jsonl"
        data.write_text('{"text":"hello","images":["image.png"]}\n', encoding="utf-8")
        args = SimpleNamespace(
            ptq_data_path=data,
            num_samples=0,
            image_dir=None,
            max_length=64,
            max_images_per_prompt=2,
            language_model_only=True,
        )
        with patch.object(llm, "build_prompts") as build:
            with self.assertRaisesRegex(ValueError, "cannot use images"):
                llm.load_rollout_prompts(args, "tokenizer", 101)
            build.assert_not_called()
            args.language_model_only = False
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
        (self.root / "data.jsonl").write_text('{"applied_message":"local calibration"}\n')
        spec = {
            "base": {
                "model_path": str(self.model),
                "dataset": {"data_path": "data.jsonl"},
                "calibrate": {"args": {"hy4_text_only": True, "bf16_expert_offload_gb": 6}},
            },
            "variants": {"grid": {}},
        }
        with patch.object(genconfig, "model_keys", return_value=self.index):
            cfg = genconfig.generate(spec, self.root)["grid"]
        args = cfg["compression"]["calibrate"]["args"]
        self.assertFalse(args["enable_mtp"])
        self.assertEqual(args["cpu_offload_gb"], 6)
        self.assertTrue(args["language_model_only"])
        self.assertEqual(args["hf_overrides"], {"model_type": "hy_v4_vl"})
        self.assertNotIn("hy4_text_only", args)
        self.assertNotIn("bf16_expert_offload_gb", args)
        hits, routed, fallback = genconfig.verify(cfg, self.index)
        self.assertEqual(set(hits), {"linear_mxfp8", "moe_fp8"})
        self.assertEqual((routed, fallback), ({1}, set()))
        with self.assertRaisesRegex(ValueError, "require-images"):
            run_ptq.check_config(cfg, require_images=True, requirements=("vllm", True, False))
        with patch.dict(args, enable_mtp=True), self.assertRaisesRegex(ValueError, "without MTP"):
            genconfig.verify(cfg, self.index)
        with (
            patch.dict(args, language_model_only=False),
            self.assertRaisesRegex(ValueError, "require language_model_only"),
        ):
            genconfig.verify(cfg, self.index)
        config, info = self.preflight(cfg, self.index)
        # Exercise the real command builder, stopping before the GPU subprocess starts.
        with (
            patch("torch.cuda.device_count", return_value=8),
            patch.object(run_ptq.subprocess, "run", side_effect=RuntimeError("stop")) as spawn,
            self.assertRaisesRegex(RuntimeError, "stop"),
        ):
            run_ptq.collect(config, info["inputs"], self.root)
        cmd = spawn.call_args.args[0]
        self.assertTrue(cmd[2].endswith(".hessian_collect"))
        parsed = hessian_collect.parse_args(cmd[3:])
        self.assertEqual(parsed.hf_overrides, args["hf_overrides"])
        self.assertFalse(parsed.async_scheduling)
        self.assertNotIn("image_embeds_dir", info["inputs"]["calibrate"]["args"])
        engine_stub = Mock()
        llm.check_loaded_model(engine_stub, parsed)
        engine_stub.apply_model.assert_called_once_with(hy4.verify_text_model)

    def test_flash_template_checks_groups_drafts_and_collection(self):
        self.cfg.write_text(json.dumps({"model_type": "hy_v4_flash", "num_hidden_layers": 3}))
        index = {**self.index, "model.layers.2.self_attn.o_proj.weight": "test.safetensors"}
        (self.root / "data.jsonl").write_text('{"applied_message":"local calibration"}\n')
        spec = {
            "base": {
                "template": "configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml",
                "dataset": {"data_path": "data.jsonl"},
            },
            "variants": {
                "anchor": {},
                "linear_rtn": {"groups": {"linear_mxfp8": {"algorithm": "rtn"}}},
                "moe_control": {"groups": {"linear_mxfp8": {"enabled": False}}},
                "no_o": {"groups": {"linear_mxfp8": {"skip_modules": ["o_proj"]}}},
                "expert_grid": {"groups": {"moe_fp8": {"alpha_list": [0.95, 1.0, 1.05]}}},
            },
            "linear_scan": {"anchor": "anchor", "group": "linear_mxfp8", "layers": "all"},
        }
        with patch.object(genconfig, "model_keys", return_value=index):
            variants = genconfig.generate(spec, self.root, model=self.model)
        self.assertEqual(
            set(variants), set(spec["variants"]) | {"anchor_skip_l1", "anchor_skip_l2"}
        )
        control = variants["moe_control"]["compression"]["quantization"]["config_groups"]
        self.assertNotIn("linear_mxfp8", control)
        self.assertIn("moe_fp8", control)
        cfg = variants["anchor"]
        hits, layers, fallback = genconfig.verify(cfg, index)
        self.assertEqual((layers, fallback), ({1}, set()))
        self.assertEqual(
            hits["linear_mxfp8"],
            {"model.layers.1.self_attn.linear_gate", "model.layers.2.self_attn.o_proj"},
        )
        no_o = genconfig.verify(variants["no_o"], index)[0]
        self.assertEqual(no_o["linear_mxfp8"], {"model.layers.1.self_attn.linear_gate"})
        self.assertEqual(no_o["moe_fp8"], hits["moe_fp8"])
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

    def test_copied_flash_template_drops_only_unavailable_optional_groups(self):
        template = genconfig.ROOT / "configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml"
        cfg = yaml.safe_load(template.read_text())
        cfg["model"]["model_path"] = str(self.model)
        cfg["global"]["save_path"] = str(self.root / "checkpoints/anchor")
        data = self.root / "data.jsonl"
        data.write_text('{"applied_message":"local calibration"}\n')
        cfg["dataset"]["data_path"] = str(data)
        index = {key: val for key, val in self.index.items() if key.startswith("model.layers.")}
        _, info = self.preflight(cfg, index)
        self.assertEqual(info["group_hits"], {"linear_mxfp8": 1, "moe_fp8": 2})
        self.assertNotIn("model_check", info["inputs"])
        cfg["compression"]["calibrate"]["args"]["enable_mtp"] = True
        with self.assertRaisesRegex(ValueError, "without MTP weights"):
            self.preflight(cfg, index)

    def test_text_example_exports_fp8_without_calibration(self):
        import torch
        from safetensors.torch import save_file

        tensors = {
            "model.layers.1.self_attn.o_proj.weight": torch.ones(32, 32, dtype=torch.bfloat16),
            "model.layers.1.mlp.experts.gate_up_proj": torch.ones(8, 64, 32, dtype=torch.bfloat16),
            "model.layers.1.mlp.experts.down_proj": torch.ones(8, 32, 32, dtype=torch.bfloat16),
        }
        save_file(tensors, self.model / "model.safetensors")
        template = genconfig.ROOT / "configs/Hy4/ptq/mixed/Hy4_autoquant_fp8.yaml"
        cfg = yaml.safe_load(template.read_text())
        cfg["model"]["model_path"] = str(self.model)
        cfg["global"]["save_path"] = str(self.root / "checkpoints/grid")
        cfg["compression"]["quantization"]["num_workers"] = 1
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

    def test_generic_collector_never_imports_a_check_from_yaml(self):
        path = self.root / "collector.yaml"
        path.write_text("model_check: untrusted_module:check\nlanguage_model_only: true\n")
        args = hessian_collect.parse_args(
            ["-c", str(path), "--model-path", "m", "--data-path", "d", "--hessian-dir", "h"]
        )
        with patch.object(llm, "import_module", side_effect=AssertionError):
            llm.check_loaded_model(Mock(), args)


if __name__ == "__main__":
    unittest.main()
