# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in GPU smoke: random tiny MoE, real AngelSlim exports and local vLLM, no download."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "autoquant"
JUDGE = TOOLS / "judger"


def tiny_moe(work):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        PreTrainedTokenizerFast,
        Qwen2MoeConfig,
        Qwen2MoeForCausalLM,
    )

    from angelslim.compressor.quant.ckpt_convert import ConvertSpec, convert_checkpoint

    torch.manual_seed(7)
    config = Qwen2MoeConfig(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=256,
        shared_expert_intermediate_size=256,
        max_position_embeddings=256,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    bf16 = work / "base"
    model = Qwen2MoeForCausalLM(config).bfloat16().eval()
    model.save_pretrained(bf16)
    words = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"] + [str(i) for i in range(4, 128)]
    tokenizer = Tokenizer(models.WordLevel(dict(zip(words, range(128))), unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    ).save_pretrained(bf16)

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
                print(json.dumps({"prompt": text, "answer": words[target]}), file=f)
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
    def test_mxfp8_qdq_matches_vllm(self):
        import torch
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
            mxfp8_e4m3_quantize,
        )

        from tools.autoquant.judger.qdq import mxfp8_qdq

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

        from tools.autoquant.judger.emulation import per_token_nvfp4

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

    def test_local_mixed_moe(self):
        def cli(*args):
            subprocess.run(
                [sys.executable, *map(str, args)],
                cwd=ROOT,
                env=dict(os.environ, HF_HUB_OFFLINE="1", VLLM_NO_USAGE_STATS="1"),
                check=True,
                timeout=300,
            )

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
            cli(
                score,
                "score",
                "--model",
                base,
                "--moe-ablate-proj",
                "gate,down",
                "--name",
                "probe",
                *opts,
            )
            probe = json.loads((work / "diagnostics/kl_probe.json").read_text())
            self.assertTrue(probe["diagnostic_only"])
            self.assertGreater(probe["mean"]["fkl"], 0)
            self.assertEqual(probe["execution"]["workers"][0]["ablation"]["modules"], 2)
            cli(
                JUDGE / "report.py",
                "--kl-dir",
                work / "diagnostics",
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
