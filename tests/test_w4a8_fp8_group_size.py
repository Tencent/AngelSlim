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

"""PTQ ``w4a8_fp8`` must export with the configured ``group_size``."""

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

HIDDEN, SEQ, VOCAB = 256, 16, 128


@pytest.mark.parametrize("group_size", [64, 128])
def test_w4a8_fp8_group_size(monkeypatch, group_size):
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=64,
        max_position_embeddings=SEQ,
    )
    model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
    weight = model.model.layers[0].mlp.down_proj.weight.detach().float().clone()

    quantization = QuantizationConfig(
        name="w4a8_fp8",
        bits=8,
        quant_method={
            "weight": "per-group",
            "activation": "per-tensor",
            "group_size": group_size,
        },
        ignore_layers=["lm_head"],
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

    down_proj = model.model.layers[0].mlp.down_proj
    out_features, in_features = weight.shape
    assert down_proj.weight_scale_int4.shape == (out_features, in_features // group_size)
    # One int4 step per group is the abs-max of that group divided by 8.
    absmax = weight.reshape(out_features, -1, group_size).abs().amax(-1)
    torch.testing.assert_close(
        down_proj.weight_scale_int4.float(), absmax / 8, rtol=1e-2, atol=1e-6
    )
