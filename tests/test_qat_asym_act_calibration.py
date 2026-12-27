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

import pytest
import torch

from angelslim.compressor.qat.modules.quantizer import Quantizer
from angelslim.compressor.qat.plugins.learnable_scale import _finalize_quantizer


def _asym_act_quantizer(granularity="per-tensor", num_heads=-1):
    quant_info = SimpleNamespace(
        quant_algo="int8",
        quant_algo_info={"w": "int8_per-channel", "a": "int8_per-tensor"},
    )
    config = {
        "activation": {
            "qtype": "int8",
            "granularity": granularity,
            "is_sym": False,
            "dynamic": False,
        }
    }
    return Quantizer(config, quant_info, is_act=True, num_heads=num_heads)


def _calibrate(quantizer, batches):
    for batch in batches:
        assert torch.equal(quantizer(batch), batch)  # calibration passes through
    _finalize_quantizer(quantizer, torch.float32, "cpu")


@pytest.mark.parametrize(
    "ranges",
    [
        [(0.0, 10.0), (-10.0, 0.0)],  # min and max seen in different batches
        [(-1.0, 9.0), (-3.0, 5.0)],
        [(-3.0, 5.0), (-1.0, 9.0)],
    ],
)
def test_static_asymmetric_range_covers_all_calibration_batches(ranges):
    batches = [torch.linspace(lo, hi, 257).reshape(1, 1, -1) for lo, hi in ranges]
    quantizer = _asym_act_quantizer()
    _calibrate(quantizer, batches)

    x = torch.cat(batches, dim=-1)
    out = quantizer(x)
    step = quantizer.scale.detach().max().item()
    assert out.min().item() <= x.min().item() + step
    assert out.max().item() >= x.max().item() - step
    assert (out - x).abs().max().item() <= step


def test_static_asymmetric_per_head_range_covers_all_calibration_batches():
    num_heads, head_dim = 2, 8
    first = torch.zeros(1, 4, num_heads * head_dim)
    second = torch.zeros(1, 4, num_heads * head_dim)
    first[..., :head_dim] = torch.linspace(0.0, 4.0, head_dim)  # head 0 positive here
    second[..., :head_dim] = torch.linspace(-4.0, 0.0, head_dim)  # and negative here
    first[..., head_dim:] = torch.linspace(-2.0, 1.0, head_dim)
    second[..., head_dim:] = torch.linspace(-1.0, 2.0, head_dim)

    quantizer = _asym_act_quantizer("per-head", num_heads=num_heads)
    _calibrate(quantizer, [first, second])

    x = torch.cat([first, second], dim=1)
    step = quantizer.scale.detach().max().item()
    assert (quantizer(x) - x).abs().max().item() <= step
    assert not hasattr(quantizer, "calib_min")


def test_single_batch_scale_and_zero_point_unchanged():
    x = torch.linspace(-1.0, 3.0, 129).reshape(1, 1, -1)
    quantizer = _asym_act_quantizer()
    _calibrate(quantizer, [x])

    scale, zp = quantizer._compute_scales_and_zero_points(x, "per-tensor")
    assert torch.allclose(quantizer.scale.detach(), torch.as_tensor(4.0 / 255))
    assert torch.equal(quantizer.zero_point.detach(), torch.round(1.0 / scale))
    assert torch.equal(zp, quantizer.zero_point.detach())
