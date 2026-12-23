# Copyright 2026 Tencent Inc. All Rights Reserved.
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

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from angelslim.compressor.quant.modules.helper_layer import QDQModule
from angelslim.compressor.quant.ptq import PTQ
from angelslim.models.llm.qwen import Qwen
from angelslim.utils.config_parser import (
    CompressionConfig,
    GlobalConfig,
    QuantizationConfig,
)


def test_dynamic_fp8_after_conversion(monkeypatch):
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)

    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=32,
    )
    model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
    quantization = QuantizationConfig(
        name="fp8_dynamic",
        bits=8,
        quant_method={"weight": "per-tensor", "activation": "per-tensor"},
        ignore_layers=["lm_head"],
    )
    ptq = PTQ(
        Qwen(model=model),
        {
            "compress_config": CompressionConfig(name="PTQ", quantization=quantization),
            "global_config": GlobalConfig(max_seq_length=16, hidden_size=config.hidden_size),
        },
    )
    ids = torch.randint(0, config.vocab_size, (1, 16))
    ptq.calibrate([{"input_ids": ids, "labels": ids, "attention_mask": torch.ones_like(ids)}])
    ptq.convert()

    proj = model.model.layers[0].self_attn.q_proj
    assert isinstance(proj, QDQModule)
    assert proj.input_scale is None
    with torch.no_grad():
        logits = model(ids).logits
    assert logits.shape == (1, 16, config.vocab_size)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("dynamic", [True, False])
def test_fp8_activation_scale(dynamic):
    scale = None if dynamic else torch.tensor(0.125)
    layer = QDQModule(
        quant_algo="fp8_dynamic" if dynamic else "fp8_static",
        weight=torch.eye(3),
        weight_scale=torch.tensor(1.0),
        bias=None,
        input_scale=scale,
    )
    for magnitude in (0.0, 0.25, 128.0):
        x = torch.tensor([[1.0, -0.35, 0.125]]) * magnitude
        step = max(magnitude / 448, torch.finfo(x.dtype).tiny) if dynamic else scale
        expected = (x / step).clamp(-448, 448).to(torch.float8_e4m3fn).float() * step
        torch.testing.assert_close(layer(x), expected)
    assert layer(torch.empty(0, 3)).shape == (0, 3)
    assert ("input_scale" in layer.state_dict()) == (not dynamic)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dynamic_fp8_scale_range(dtype):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    layer = QDQModule(
        quant_algo="fp8_dynamic",
        weight=torch.eye(2, device=device, dtype=dtype),
        weight_scale=torch.tensor(1.0, device=device),
        bias=None,
    )
    x = torch.tensor([[0.0, 2**-18]], device=device, dtype=dtype)
    torch.testing.assert_close(layer(x), x, atol=0, rtol=0)
    torch.testing.assert_close(layer(torch.zeros_like(x)), torch.zeros_like(x), atol=0, rtol=0)
    limits = torch.finfo(dtype)
    x = torch.tensor([[limits.max, 0.0]], device=device, dtype=dtype)
    torch.testing.assert_close(layer(x), x, atol=0, rtol=2 * limits.eps)
