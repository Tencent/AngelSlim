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

"""GPTQ ``ignore_layers`` must accept full layer names and ``re:`` patterns."""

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

HIDDEN, SEQ, VOCAB = 64, 16, 128


@pytest.mark.parametrize("algo", ["int4_gptq", "int4_gptaq"])
@pytest.mark.parametrize(
    "pattern, ignored",
    [
        ("mlp.down_proj", [0, 1]),
        ("model.layers.0.mlp.down_proj", [0]),
        (r"re:model\.layers\.0\..*", [0]),
    ],
)
def test_ignore_layers(monkeypatch, algo, pattern, ignored):
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)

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
    model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
    original = copy.deepcopy(model)

    quantization = QuantizationConfig(
        name=algo,
        bits=4,
        quant_method={"weight": "per-group", "group_size": 32, "actorder": False},
        ignore_layers=["lm_head", pattern],
    )
    ptq = PTQ(
        Qwen(model=model),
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

    for i, (layer, reference) in enumerate(zip(model.model.layers, original.model.layers)):
        down_proj = layer.mlp.down_proj
        if i in ignored:
            assert type(down_proj) is torch.nn.Linear
            assert torch.equal(down_proj.weight, reference.mlp.down_proj.weight)
        else:
            assert type(down_proj) is not torch.nn.Linear
