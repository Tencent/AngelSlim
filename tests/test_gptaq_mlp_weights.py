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

"""int4_gptaq must not reorder the MLP layers that feed ``down_proj``."""

import copy

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from angelslim.compressor.quant.ptq import PTQ
from angelslim.models.llm.qwen import Qwen
from angelslim.utils.config_parser import (
    CompressionConfig,
    GlobalConfig,
    QuantizationConfig,
)

HIDDEN, SEQ, VOCAB = 64, 32, 128


def _tiny_model():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        max_position_embeddings=SEQ,
    )
    return Qwen3ForCausalLM(config).to(torch.bfloat16).eval()


def _rel_err(actual, expected):
    actual, expected = actual.float().cpu(), expected.float().cpu()
    return ((actual - expected).norm() / expected.norm()).item()


@pytest.mark.parametrize("actorder", [True, False])
def test_gptaq_mlp_matches_original(monkeypatch, actorder):
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)

    model = _tiny_model()
    original = copy.deepcopy(model)
    quantization = QuantizationConfig(
        name="int4_gptaq",
        bits=4,
        quant_method={"weight": "per-group", "group_size": 32, "actorder": actorder},
        ignore_layers=["lm_head"],
    )
    ptq = PTQ(
        Qwen(model=model),
        {
            "compress_config": CompressionConfig(name="PTQ", quantization=quantization),
            "global_config": GlobalConfig(max_seq_length=SEQ, hidden_size=HIDDEN),
        },
    )
    ids = torch.randint(0, VOCAB, (8, 1, SEQ))
    ptq.calibrate(
        [{"input_ids": x, "labels": x, "attention_mask": torch.ones_like(x)} for x in ids]
    )

    # 4-bit rounding of these weights costs about 11-14%. Anything close to 100%
    # means the rows of a layer were replaced.
    for layer, reference in zip(model.model.layers, original.model.layers):
        for name in ("gate_proj", "up_proj", "down_proj"):
            weight = getattr(layer.mlp, name).weight
            assert _rel_err(weight, getattr(reference.mlp, name).weight) < 0.25, name

    # The packed layers must compute the same MLP as well.
    ptq.convert()
    x = torch.randn(1, SEQ, HIDDEN)
    for layer, reference in zip(model.model.layers, original.model.layers):
        assert _rel_err(layer.mlp.float()(x), reference.mlp.float()(x)) < 0.35
