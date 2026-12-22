# SPDX-License-Identifier: Apache-2.0
"""Opt-in offline GPU tests of the real search CLI (including calibration, no fake stats)."""

import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
QUANT = ROOT / "tools/autoquant/quant"


def make_model(path, family):
    import torch
    import transformers as hf
    from tokenizers import Tokenizer, models, pre_tokenizers

    torch.manual_seed(7)
    options = dict(
        vocab_size=128,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    if family == "qwen3":
        cfg = hf.Qwen3Config(head_dim=64, **options)
    elif family == "qwen3_moe":
        cfg = hf.Qwen3MoeConfig(
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=256, **options
        )
    elif family == "glm4_moe":
        cfg = hf.Glm4MoeConfig(
            head_dim=64,
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=256,
            **options,
        )
    elif family == "glm_moe_dsa":
        # Keep the real DSA head geometry; shrink the hidden size, depth and expert count.
        options.update(num_attention_heads=64, num_key_value_heads=64)
        cfg = hf.GlmMoeDsaConfig(
            n_routed_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=256,
            mlp_layer_types=["dense", "sparse"],
            first_k_dense_replace=1,
            topk_method="noaux_tc",
            q_lora_rank=256,
            **options,
        )
    else:
        raise ValueError(family)
    hf.AutoModelForCausalLM.from_config(cfg).bfloat16().eval().save_pretrained(path)
    words = ["[PAD]", "[BOS]", "[EOS]", "[UNK]"] + [str(i) for i in range(4, 128)]
    tokenizer = Tokenizer(models.WordLevel(dict(zip(words, range(128))), unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    hf.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
    ).save_pretrained(path)


def run_cli(*command):
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT),
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    subprocess.run(
        [sys.executable, *map(str, command)], cwd=ROOT, env=env, check=True, timeout=480
    )


def export_candidate(run, family, template="auto"):
    model = run / "bf16"
    make_model(model, family)
    rng = random.Random(7)
    raw, data = run / "source.jsonl", run / "calibration/ptq_data.jsonl"
    with raw.open("w", encoding="utf-8") as f:
        for _ in range(64):
            text = " ".join(str(rng.randrange(4, 128)) for _ in range(128))
            print(json.dumps({"text": text}), file=f)
    run_cli(QUANT / "prepare.py", "--src", raw, "--hf", model, "--out", data)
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
    run_cli(QUANT / "genconfig.py", "--spec", spec)
    config = run / "configs/anchor.yaml"
    run_cli(QUANT / "run_ptq.py", "-c", config, "--dry-run")
    run_cli(QUANT / "run_ptq.py", "-c", config)
    return json.loads((run / "anchor/manifest.json").read_text())


@unittest.skipUnless(os.environ.get("AUTOQUANT_MODEL_GPU_TEST") == "1", "opt-in GPU tests")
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
        self.check_case("glm_moe_dsa")

    def test_hf_ptq(self):
        self.check_case("qwen3", "configs/qwen3/ptq/int4_gptq/qwen3-0_6b_int4_gptq.yaml")


if __name__ == "__main__":
    unittest.main()
