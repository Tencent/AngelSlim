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

from types import SimpleNamespace

import torch
import torch.nn as nn

from angelslim.compressor.qat.modules.quantizer import QuantLinear
from angelslim.compressor.qat.qat import _qdq_weight_scale
from angelslim.compressor.quant.core.packing_utils import unpack_weight_omni
from angelslim.compressor.quant.modules.helper_layer import QDQModule

GROUP = 16


def _dequant_int4(qdq):
    q = unpack_weight_omni(qdq.qweight, save_bit=4, pack_bit=8).float()
    return q, q * qdq.weight_scale_int4.float().repeat_interleave(GROUP, dim=-1)


def test_w4a8_fp8_qdq_module_uses_exported_int4_grid():
    torch.manual_seed(0)
    weight = torch.randn(8, 64)
    absmax = weight.reshape(8, -1, GROUP).abs().amax(-1)

    qdq = QDQModule("w4a8_fp8", weight.clone(), absmax.clone(), None, group_size=GROUP)
    q, dequant = _dequant_int4(qdq)

    step = (absmax / 8).repeat_interleave(GROUP, dim=-1)
    expected_q = torch.clamp(torch.round(weight / step), -8, 7)
    assert torch.equal(q, expected_q)
    assert torch.allclose(qdq.weight_scale_int4, absmax / 8)
    # Round-to-nearest on a step of absmax/8: error is at most half a step
    # (plus the clipped +absmax end, which lands on 7 * step).
    assert ((dequant - weight).abs() <= step + 1e-6).all()
    gain = (dequant * weight).sum() / (weight * weight).sum()
    assert abs(gain.item() - 1.0) < 0.05


def test_w4a8_fp8_qat_real_export_matches_fake_quant():
    torch.manual_seed(0)
    quant_info = SimpleNamespace(
        quant_algo="w4a8_fp8",
        quant_algo_info={
            "w": "int4_per-group",
            "a": "fp8_per-token-dynamic",
            "w_group_size": GROUP,
        },
    )
    linear = nn.Linear(64, 8, bias=False)
    qlinear = QuantLinear(linear, {}, quant_info, True, False)
    quantizer = qlinear.weight_quantizer
    with torch.no_grad():
        # Emulate a learned scale that differs from the abs-max init.
        quantizer.scale.mul_(0.9)
        x = linear.weight.detach().reshape(8, -1, GROUP)
        int4_fake = torch.clamp(torch.round(x / quantizer.scale.unsqueeze(-1)), -8, 7)
        fake = (int4_fake * quantizer.scale.unsqueeze(-1)).reshape(8, 64)

    qdq = QDQModule(
        "w4a8_fp8",
        linear.weight.detach().clone(),
        _qdq_weight_scale(quantizer, quantizer.scale),
        None,
        group_size=GROUP,
    )
    q, dequant = _dequant_int4(qdq)

    assert torch.equal(q, int4_fake.reshape(8, 64))
    torch.testing.assert_close(dequant, fake)
