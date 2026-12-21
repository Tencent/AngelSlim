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

"""GPTAQ must build the right Hessian when a layer sees a single token."""

import pytest
import torch
from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

from angelslim.compressor.quant.modules.gptq.gptaq_module import GPTAQModule
from angelslim.compressor.quant.ptq import PTQ
from angelslim.models.llm.qwen import Qwen
from angelslim.utils.config_parser import (
    CompressionConfig,
    GlobalConfig,
    QuantizationConfig,
)

HIDDEN, SEQ, VOCAB = 64, 16, 128


@pytest.mark.parametrize("shape", [(1, 8), (1, 1, 8), (5, 8), (1, 5, 8)])
def test_add_batch_hessian(shape):
    torch.manual_seed(0)
    x = torch.randn(shape)
    module = GPTAQModule(torch.nn.Linear(8, 4, bias=False), quant_bits=4)
    module.add_batch(x, None, x.clone())

    rows = x.reshape(-1, 8)
    assert module.nsamples == 1
    torch.testing.assert_close(module.h, 2 * rows.t() @ rows)
    assert module.dXXT.abs().max() == 0


def test_moe_experts_with_one_token(monkeypatch):
    if not torch.cuda.is_available():
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)

    torch.manual_seed(0)
    config = Qwen3MoeConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=2 * HIDDEN,
        moe_intermediate_size=32,
        num_experts=8,
        num_experts_per_tok=2,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=16,
        max_position_embeddings=SEQ,
    )
    model = Qwen3MoeForCausalLM(config).to(torch.bfloat16).eval()

    # Each add_batch call counts as one sample, so nsamples can never exceed
    # the number of calls. Before the fix, a one-token call counted as
    # in_features samples.
    calls, modules = {}, {}
    add_batch = GPTAQModule.add_batch

    def counting_add_batch(self, inp, out, native_inp):
        calls[id(self)] = calls.get(id(self), 0) + 1
        modules[id(self)] = self
        add_batch(self, inp, out, native_inp)

    monkeypatch.setattr(GPTAQModule, "add_batch", counting_add_batch)

    quantization = QuantizationConfig(
        name="int4_gptaq",
        bits=4,
        quant_method={"weight": "per-group", "group_size": 32, "actorder": False},
        ignore_layers=["lm_head"],
    )
    ptq = PTQ(
        Qwen(model=model),
        {
            "compress_config": CompressionConfig(name="PTQ", quantization=quantization),
            "global_config": GlobalConfig(max_seq_length=SEQ, hidden_size=HIDDEN),
        },
    )
    ids = torch.randint(0, VOCAB, (4, 1, SEQ))
    ptq.calibrate(
        [{"input_ids": x, "labels": x, "attention_mask": torch.ones_like(x)} for x in ids]
    )

    assert modules
    for key, module in modules.items():
        assert module.nsamples == calls[key]
