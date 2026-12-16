# Copyright 2025 Tencent Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""``quantization.ignore_layers`` must keep the listed layers unquantized in PTQ."""

import json

import pytest
import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from angelslim.compressor.quant.ptq import PTQ
from angelslim.models.llm.llama import Llama
from angelslim.models.llm.qwen import Qwen
from angelslim.utils.config_parser import (
    CompressionConfig,
    GlobalConfig,
    QuantizationConfig,
)

HIDDEN, SEQ, VOCAB = 64, 32, 128
PER_TENSOR = {"weight": "per-tensor", "activation": "per-tensor"}
QWEN = (Qwen, Qwen3ForCausalLM, Qwen3Config)
LLAMA = (Llama, LlamaForCausalLM, LlamaConfig)


class _Tokenizer:
    def save_pretrained(self, save_path):
        pass


def _run_ptq(family, name, quant_method, ignore_layers, save_path):
    """Run PTQ on a two-layer random model; return the exported tensors and config."""
    adapter, model_cls, config_cls = family
    torch.manual_seed(0)
    model = model_cls(
        config_cls(
            vocab_size=VOCAB,
            hidden_size=HIDDEN,
            intermediate_size=2 * HIDDEN,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=16,
            max_position_embeddings=SEQ,
        )
    )
    model = model.to(torch.bfloat16).eval()
    original = {k: v.clone() for k, v in model.state_dict().items()}

    slim_model = adapter(model=model)
    slim_model.tokenizer = _Tokenizer()
    quantization = QuantizationConfig(
        name=name, quant_method=quant_method, ignore_layers=ignore_layers
    )
    ptq = PTQ(
        slim_model,
        {
            "compress_config": CompressionConfig(name="PTQ", quantization=quantization),
            "global_config": GlobalConfig(max_seq_length=SEQ, hidden_size=HIDDEN),
        },
    )
    ids = torch.randint(0, VOCAB, (2, 1, SEQ))
    ptq.calibrate(
        [{"input_ids": x, "labels": x, "attention_mask": torch.ones_like(x)} for x in ids]
    )
    ptq.convert()
    ptq.save(str(save_path))

    config = json.loads((save_path / "config.json").read_text())["quantization_config"]
    return original, load_file(save_path / "model.safetensors"), config


@pytest.mark.parametrize("family", [QWEN, LLAMA], ids=["qwen", "llama"])
@pytest.mark.parametrize(
    "name, quant_method, quant_dtype",
    [
        ("fp8_static", PER_TENSOR, torch.float8_e4m3fn),
        ("int8_dynamic", {"weight": "per-channel", "activation": "per-token"}, torch.int8),
    ],
)
def test_ignored_layers_are_exported_unquantized(
    tmp_path, family, name, quant_method, quant_dtype
):
    ignore_layers = ["lm_head", "self_attn.o_proj", r"re:.*layers\.0\.mlp\.down_proj$"]
    original, exported, config = _run_ptq(
        family, name, quant_method, list(ignore_layers), tmp_path
    )

    ignored = [
        "model.layers.0.mlp.down_proj",
        "model.layers.0.self_attn.o_proj",
        "model.layers.1.self_attn.o_proj",
    ]
    for layer in ignored:
        assert torch.equal(exported[f"{layer}.weight"], original[f"{layer}.weight"])
        assert f"{layer}.weight_scale" not in exported
        assert f"{layer}.input_scale" not in exported
        # compressed-tensors and vLLM match this list by exact name.
        assert layer in config["ignore"]

    quantized = {k for k, v in exported.items() if v.dtype == quant_dtype}
    assert len(quantized) == 2 * 7 - len(ignored)
    assert "model.layers.1.mlp.down_proj.weight" in quantized


@pytest.mark.parametrize("family", [QWEN, LLAMA], ids=["qwen", "llama"])
def test_default_ignore_layers_still_quantizes_every_block_layer(tmp_path, family):
    _, exported, _ = _run_ptq(family, "fp8_static", PER_TENSOR, ["lm_head"], tmp_path)

    quantized = [k for k, v in exported.items() if v.dtype == torch.float8_e4m3fn]
    assert len(quantized) == 2 * 7
