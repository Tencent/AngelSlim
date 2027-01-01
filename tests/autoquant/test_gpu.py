# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent opt-in GPU suites for offline scoring and real calibration/export."""

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "autoquant"
JUDGE = TOOLS / "judger"
QUANT = TOOLS / "quant"
WORDS = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"] + [str(i) for i in range(4, 128)]


def cli(*command, timeout=300):
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH")))),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    subprocess.run(
        [sys.executable, *map(str, command)], cwd=ROOT, env=env, check=True, timeout=timeout
    )


def make_model(path, family):
    import torch
    import transformers as hf
    from tokenizers import Tokenizer, models, pre_tokenizers

    torch.manual_seed(7)
    options = dict(
        vocab_size=len(WORDS),
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256 if family == "qwen2_moe" else 512,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    if family != "qwen3":
        options.update(num_experts_per_tok=2, moe_intermediate_size=256)
    build = hf.AutoModelForCausalLM.from_config
    if family == "qwen2_moe":
        cfg = hf.Qwen2MoeConfig(num_experts=4, shared_expert_intermediate_size=256, **options)
        build = hf.Qwen2MoeForCausalLM
    elif family == "qwen3":
        cfg = hf.Qwen3Config(head_dim=64, **options)
    elif family == "qwen3_moe":
        cfg = hf.Qwen3MoeConfig(num_experts=4, **options)
    elif family == "glm4_moe":
        cfg = hf.Glm4MoeConfig(head_dim=64, n_routed_experts=4, **options)
    elif family == "glm_moe_dsa":
        # Keep the real DSA head geometry; shrink hidden size, depth and expert count.
        options.update(num_attention_heads=64, num_key_value_heads=64)
        cfg = hf.GlmMoeDsaConfig(
            n_routed_experts=4,
            mlp_layer_types=["dense", "sparse"],
            first_k_dense_replace=1,
            topk_method="noaux_tc",
            q_lora_rank=256,
            **options,
        )
    else:
        raise ValueError(family)
    model = build(cfg).bfloat16().eval()
    model.save_pretrained(path)
    vocab = {word: i for i, word in enumerate(WORDS)}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    )
    if family == "qwen2_moe":
        tokenizer.chat_template = "{% for msg in messages %}{{ msg.content }} {% endfor %}"
    tokenizer.save_pretrained(path)
    return model


def export_candidate(run, family, template="auto"):
    import yaml

    model = run / "bf16"
    make_model(model, family)
    rng = random.Random(7)
    raw, data = run / "source.jsonl", run / "calibration/ptq_data.jsonl"
    with raw.open("w", encoding="utf-8") as f:
        for _ in range(64):
            text = " ".join(str(rng.randrange(4, len(WORDS))) for _ in range(128))
            print(json.dumps({"text": text}), file=f)
    cli(QUANT / "prepare.py", "--src", raw, "--hf", model, "--out", data, timeout=480)
    base = {
        "model_path": "bf16",
        "template": template,
        "dataset": {"data_path": "calibration/ptq_data.jsonl", "max_seq_length": 128},
    }
    if template == "auto":
        base.update(
            num_workers=1,
            calibrate={
                "tp_size": 1,
                "max_num_seqs": 2,
                "args": {"gpu_memory_utilization": 0.15, "max_num_batched_tokens": 512},
            },
        )
    spec = run / "spec.yaml"
    spec.write_text(yaml.safe_dump({"base": base, "variants": {"anchor": {}}}))
    cli(QUANT / "genconfig.py", "--spec", spec, timeout=480)
    config = run / "configs/anchor.yaml"
    cli(QUANT / "run_ptq.py", "-c", config, "--dry-run", timeout=480)
    cli(QUANT / "run_ptq.py", "-c", config, timeout=480)
    return json.loads((run / "anchor/manifest.json").read_text())


@unittest.skipUnless(
    os.environ.get("AUTOQUANT_MODEL_GPU_TEST") == "1", "opt in with AUTOQUANT_MODEL_GPU_TEST=1"
)
class NativeProducerTest(unittest.TestCase):
    def check_case(self, family, template="auto"):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "group"
            result = export_candidate(run, family, template)
            self.assertEqual(result["model_type"], family)
            self.assertEqual(result["is_moe"], "moe" in family)
            self.assertTrue((run / "checkpoints/anchor/out/config.json").is_file())
            self.assertEqual(
                json.loads((run / "anchor/state.json").read_text())["stage"], "quantized"
            )
            self.assertFalse(result["gptq_fallbacks"])
            if template == "auto":
                cache = Path(result["cache_dir"])
                self.assertTrue((cache / "hessian/hessian_meta.json").is_file())
                self.assertEqual(
                    (cache / "stats/moe_expert_stats.json").is_file(), result["is_moe"]
                )
            else:
                self.assertEqual(result["pipeline"], "PTQ")
                self.assertIsNone(result["cache_dir"])

    def test_qwen_dense(self):
        self.check_case("qwen3")

    def test_qwen_experts(self):
        self.check_case("qwen3_moe")

    def test_glm_experts(self):
        self.check_case("glm4_moe")

    def test_glm_moe_dsa(self):
        # The KL smoke test opts into batch invariance. Sparse MLA does not
        # support that flag on either tested release, even for a tiny model.
        with patch.dict(os.environ):
            os.environ.pop("VLLM_BATCH_INVARIANT", None)
            self.check_case("glm_moe_dsa")

    def test_hf_ptq(self):
        self.check_case("qwen3", "configs/qwen3/ptq/int4_gptq/qwen3-0_6b_int4_gptq.yaml")


def tiny_moe(work):
    import torch

    from angelslim.compressor.quant.ckpt_convert import ConvertSpec, convert_checkpoint

    bf16 = work / "base"
    model = make_model(bf16, "qwen2_moe")

    # Measure input ranges on distinct synthetic calibration tokens. This small
    # fixture checks packing and loading, not the quality of any real recipe.
    stats = {}

    def measure(experts, args, index):
        h, selected, _ = args
        down_max = 0.0
        for e, weights in enumerate(experts.gate_up_proj):
            inputs = h[(selected == e).any(dim=1)]
            if inputs.numel():
                gate, up = (inputs @ weights.T).chunk(2, dim=-1)
                down = torch.nn.functional.silu(gate) * up
                down_max = max(down_max, down.abs().max().item())
        prefix = f"model.layers.{index}.mlp.experts"
        stats[f"{prefix}.gate_up_proj"] = {"max": h.abs().max().item()}
        stats[f"{prefix}.down_proj"] = {"max": down_max}

    for i, layer in enumerate(model.model.layers):
        layer.mlp.experts.register_forward_pre_hook(lambda m, args, i=i: measure(m, args, i))
    with torch.inference_mode():
        # A synthetic one-token agreement task, not an accuracy benchmark.
        prompts = torch.tensor([[40, 41, 42], [51, 52, 53]])
        targets = model(prompts).logits[:, -1].argmax(dim=-1).tolist()
        with (work / "test.jsonl").open("w") as f:
            for prompt, target in zip(prompts.tolist(), targets):
                text = " ".join(map(str, prompt))
                print(json.dumps({"prompt": text, "answer": WORDS[target]}), file=f)
        model(torch.arange(60, 124).view(1, -1))
    (work / "moe_expert_stats.json").write_text(json.dumps(stats))
    # Keep the first MoE layer in BF16. Forcing a global NVFP4 backend breaks it.
    groups = {"experts": {"format": "nvfp4", "targets": [".layers.1.mlp.experts."]}}
    for variant in ("moe", "mixed", "dual"):
        if variant == "mixed":
            groups["linear"] = {"format": "mxfp8", "targets": [".self_attn.o_proj"]}
        if variant == "dual":
            # The exporter coalesces identical schemes into one target list.
            groups["linear"]["targets"].append(".layers.0.mlp.experts.")
        path = work / variant / "out"
        convert_checkpoint(
            ConvertSpec(
                model_path=str(bf16),
                save_path=str(path),
                config_groups=groups,
                stats_dir=str(work),
                num_workers=1,
            )
        )
        exported = json.loads((path / "config.json").read_text())["quantization_config"]
        assert set(exported["config_groups"]) == set(groups)
    return bf16


@unittest.skipUnless(
    os.environ.get("AUTOQUANT_GPU_TEST") == "1", "opt in with AUTOQUANT_GPU_TEST=1"
)
class GPUIntegration(unittest.TestCase):
    def test_generation_with_and_without_expert_instrumentation(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            base = tiny_moe(work)
            prompts = work / "prompts.jsonl"
            row = dict(id="q", prompt="40 41 42", benchmark="aa_lcr", generation_only=True)
            prompts.write_text(json.dumps(row) + "\n")
            for name, model, cmd in (
                ("plain", base, [ROOT / "evaluation/generate_answers.py"]),
                (
                    "probe",
                    work / "mixed/out",
                    [
                        TOOLS / "benchmarks/run.py",
                        "generate",
                        "--moe-backend",
                        "emulation_pertoken",
                        "--linear-backend",
                        "emulation",
                        "--mxfp8-linear-qdq",
                    ],
                ),
            ):
                out = work / f"{name}.jsonl"
                cli(
                    *cmd,
                    "--model",
                    model,
                    "--prompts",
                    prompts,
                    "--output",
                    out,
                    "--max-model-len",
                    128,
                    "--max-gen-toks",
                    2,
                    "--gpu-memory-utilization",
                    0.1,
                )
                manifest = json.loads(out.with_suffix(".manifest.json").read_text())
                self.assertEqual(json.loads(out.read_text())["id"], "q")
                self.assertFalse(manifest["scored"])
                if name == "plain":
                    self.assertNotIn("workers", manifest["execution"])
                else:
                    layers = manifest["execution"]["workers"][0]["layers"]
                    self.assertIn("per_token", {r["activation_scale"] for r in layers})
                    self.assertIn("block", {r["activation_scale"] for r in layers})

    def test_mxfp8_qdq_matches_vllm(self):
        import torch
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
            mxfp8_e4m3_quantize,
        )

        from tools.autoquant.judger.emulation.mxfp8 import mxfp8_qdq

        x = torch.randn(2, 6, 96, device="cuda", dtype=torch.bfloat16)[:, ::2, :]
        x[0, :, :32] = 0
        q, scale = mxfp8_e4m3_quantize(x.reshape(-1, 96).contiguous())
        expected = dequant_mxfp8_to_bf16(q, scale).view_as(x)
        torch.testing.assert_close(mxfp8_qdq(x), expected, rtol=0, atol=0)

    def test_per_token_matches_vllm_one_row_at_a_time(self):
        import torch
        from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
            ref_nvfp4_quant_dequant,
        )

        from tools.autoquant.judger.emulation.nvfp4_pertoken import per_token_nvfp4

        torch.manual_seed(48)
        for rows, width in ((32, 1024), (3, 48), (5, 2048)):
            x = torch.randn(rows, width, device="cuda")
            x = (x * torch.logspace(-2, 2, rows, device="cuda")[:, None]).bfloat16()
            x[1, :16] = 0
            if width == 48:
                x[0] = 0
            expected = torch.cat(
                [
                    ref_nvfp4_quant_dequant(
                        row[None], 2688 / row.float().abs().max().clamp_min(1e-30), block_size=16
                    )
                    for row in x
                ]
            )
            torch.testing.assert_close(per_token_nvfp4(x), expected, rtol=0, atol=0)

    def test_matrix_weight_rounding_matches_scalar_expert_reference(self):
        import torch
        from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
            cast_to_fp4,
        )

        from tools.autoquant.judger.emulation.ablation import round_projections

        torch.manual_seed(36)
        w13 = torch.randn((4, 512, 256), device="cuda", dtype=torch.bfloat16)
        w2 = torch.randn((4, 256, 256), device="cuda", dtype=torch.bfloat16)
        w13[0].zero_()
        w13[1, :8, :16] = 0
        old = w13.clone()
        round_projections(w13, w2, ["gate"])
        self.assertTrue(torch.equal(w13[:, 256:], old[:, 256:]))
        for got, source in zip(w13[:, :256], old[:, :256]):
            x = source.float().reshape(-1, 16)
            if not x.any():
                self.assertFalse(got.any())
                continue
            gs = 2688 / x.abs().max()
            packed = (gs * x.abs().amax(-1, keepdim=True) * (1 / 6)).to(torch.float8_e4m3fn)
            scale = packed.float() / gs
            codes = cast_to_fp4((x / torch.where(scale == 0, 1, scale)).clamp(-6, 6))
            expected = (codes * scale).reshape_as(source).bfloat16()
            torch.testing.assert_close(got, expected, rtol=0, atol=0)

    # Projection ablations need the unshuffled Triton layout on every BF16 pass.
    @patch.dict(os.environ, VLLM_BATCH_INVARIANT="1")
    def test_local_mixed_moe(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "demo"
            work.mkdir()
            base = tiny_moe(work)
            val = work / "val.jsonl"
            data = work / "source.jsonl"
            with data.open("w") as f:
                for i in range(4):
                    text = " ".join(map(str, range(4 + i, 32 + i)))
                    print(json.dumps({"id": i, "source": "tiny", "text": text}), file=f)
            cli(JUDGE / "build_val_set.py", "--input", data, "--model", base, "--out", val)
            spec = work / "tasks.yaml"
            spec.write_text(
                "tasks:\n  tiny: {data_path: test.jsonl, max_gen_toks: 1, allowed_drop: 0}\n"
            )
            engine = ["--run-dir", work, "--max-model-len", 128, "--gpu-memory-utilization", 0.1]
            kernels = [
                "--linear-backend",
                "emulation",
                "--moe-backend",
                "emulation",
                "--mxfp8-linear-qdq",
            ]
            ctl = [TOOLS / "expctl.py", "--run-dir", work, "set"]
            bench = [TOOLS / "benchmarks" / "run.py", "--config", spec, *engine]
            cli(*bench, "--baseline", "--model", base)
            opts = [*engine, "--val", val, "--k", 128]
            score = JUDGE / "kl_score.py"
            cli(score, "ref", "--model", base, *opts)
            cli(score, "score", "--model", base, "--bf16", *opts)
            for flag, algorithm in (
                ("--moe-ablate-proj", "matrix_rtn_v2"),
                ("--moe-mxfp4-proj", "block_mxfp4"),
            ):
                diag = work / "diagnostics" / algorithm
                cli(
                    score,
                    "score",
                    "--model",
                    base,
                    flag,
                    "gate,down",
                    "--name",
                    "probe",
                    "--out",
                    diag,
                    *opts,
                )
                probe = json.loads((diag / "kl_probe.json").read_text())
                self.assertTrue(probe["diagnostic_only"])
                self.assertGreater(probe["mean"]["fkl"], 0)
                evidence = probe["execution"]["workers"][0]["ablation"]
                self.assertEqual((evidence["modules"], evidence["algorithm"]), (2, algorithm))
                cli(
                    JUDGE / "report.py",
                    "--kl-dir",
                    diag,
                    "--ablation",
                    "--baseline",
                    work / "kl/kl_bf16.json",
                )
            for variant in ("moe", "mixed"):
                ckpt = work / variant / "out"
                cli(*ctl, variant, "--stage", "scoring", "--ckpt", ckpt)
                cli(score, "score", "--model", ckpt, *opts, *kernels)
                kl = work / "kl" / f"kl_{variant}.json"
                result = json.loads(kl.read_text())
                self.assertGreater(result["mean"]["fkl"], 0)
                self.assertAlmostEqual(result["mean"]["coverage"], 1)
                self.assertIsNotNone(result["mean"]["ppl_cov"])
                self.assertLess(result["mean"]["fkl_formula_err"], 1e-12)
                self.assertEqual(len(result["samples"]), 4)
                layers = result["execution"]["workers"][0]["layers"]
                self.assertEqual(
                    {
                        (r["format"], r["precision"], r["activation_scale"])
                        for r in layers
                        if r["kind"] == "moe"
                    },
                    {("BF16", "W16A16", "none"), ("NVFP4", "W4A4", "static")},
                )
                cli(*ctl, variant, "--stage", "scored", "--kl", kl)
            original_mtime = kl.stat().st_mtime_ns
            cli(score, "score", "--model", ckpt, "--skip-done", *opts, *kernels)
            self.assertEqual(kl.stat().st_mtime_ns, original_mtime)
            cli(JUDGE / "report.py", "--kl-dir", work / "kl", "--baseline", "moe", "--per-source")
            cli(*ctl, "mixed", "--stage", "evaluating")
            cli(*bench, "--variant", "mixed", "--model", work / "mixed/out", *kernels)
            cli(*ctl, "mixed", "--stage", "done", "--eval", work / "eval/mixed/metrics.json")
            cli(TOOLS / "track.py", "--run-dir", work)
            summary = json.loads((work / "summary.json").read_text())
            self.assertGreater(summary["baseline"]["tiny"]["score"], 0)
            rows = summary["variants"]
            self.assertIn(rows["mixed"]["verdict"], ("pass", "fail"))
            self.assertEqual(rows["moe"]["verdict"], "unassessed")
            cli(
                score,
                "score",
                "--model",
                ckpt,
                "--name",
                "mixed_act",
                "--linear-act-probe",
                "--moe-backend",
                "emulation",
                *opts,
            )
            act = json.loads((work / "diagnostics/kl_mixed_act.json").read_text())
            self.assertTrue(act["diagnostic_only"])
            self.assertEqual(act["execution"], result["execution"])
            dynamic = kernels.copy()
            dynamic[dynamic.index("--moe-backend") + 1] = "emulation_pertoken"
            cli(
                score,
                "score",
                "--model",
                work / "mixed/out",
                "--name",
                "dynamic",
                "--out",
                work / "dynamic",
                *opts,
                *dynamic,
            )
            per_token = json.loads((work / "dynamic/kl_dynamic.json").read_text())
            layers = per_token["execution"]["workers"][0]["layers"]
            self.assertTrue(
                any(
                    r["precision"] == "W4A4" and r["activation_scale"] == "per_token"
                    for r in layers
                )
            )
            self.assertNotEqual(per_token["mean"]["fkl"], result["mean"]["fkl"])
            for name, extra, expected in (
                ("full", [], {"MXFP8": "W8A8", "NVFP4": "W4A4"}),
                ("weights", ["--moe-weight-only", "all"], {"MXFP8": "W8A16", "NVFP4": "W4A16"}),
            ):
                cli(
                    score,
                    "score",
                    "--model",
                    work / "dual/out",
                    "--name",
                    name,
                    "--out",
                    work / "dual_scores",
                    *opts,
                    *dynamic,
                    *extra,
                )
                measured = json.loads((work / "dual_scores" / f"kl_{name}.json").read_text())
                layers = measured["execution"]["workers"][0]["layers"]
                self.assertEqual(
                    {r["format"]: r["precision"] for r in layers if r["kind"] == "moe"}, expected
                )
            cli(
                JUDGE / "report.py",
                "--kl-dir",
                work / "dual_scores",
                "--baseline",
                "weights",
                "--ablation",
                "--per-source",
            )


if __name__ == "__main__":
    unittest.main()
