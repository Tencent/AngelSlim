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

"""``create_fp8_quantized_param`` must quantize every 128x128 tile with its own scale."""

import math

import pytest
import torch

from angelslim.compressor.quant.core import weight_quantize
from angelslim.compressor.quant.core.weight_quantize import create_fp8_quantized_param

BLOCK = (128, 128)


def _reference_scale_inv(weight, block=BLOCK):
    """Per-tile ``amax / 448`` (1.0 for all-zero tiles), shape (rows/bm, cols/bn)."""
    bm, bn = block
    rows, cols = weight.shape
    out = torch.ones(math.ceil(rows / bm), math.ceil(cols / bn))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            amax = weight[i * bm : (i + 1) * bm, j * bn : (j + 1) * bn].abs().max()
            if amax > 0:
                out[i, j] = amax / torch.finfo(torch.float8_e4m3fn).max
    return out


def _dequant(q, scale_inv, block=BLOCK):
    bm, bn = block
    rows, cols = q.shape
    full = scale_inv.repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)
    return q.float() * full[:rows, :cols]


@pytest.mark.parametrize(
    "shape",
    [
        (256, 256),  # divisible
        (320, 256),  # rows need padding
        (256, 320),  # cols need padding
        (320, 320),  # both need padding
        (128, 896),  # a single row of tiles
        (896, 128),  # a single column of tiles
    ],
)
def test_blockwise_scales_match_tiles(shape):
    torch.manual_seed(0)
    weight = torch.randn(shape) * 0.01
    # Give one tile a much larger range so any tile mix-up is visible.
    weight[:128, -64:] *= 1000

    q, scale_inv = create_fp8_quantized_param(weight, BLOCK)

    assert q.shape == weight.shape
    assert q.dtype == torch.float8_e4m3fn
    expected = _reference_scale_inv(weight)
    assert scale_inv.shape == expected.shape
    torch.testing.assert_close(scale_inv.float(), expected, rtol=1e-6, atol=0)

    deq = _dequant(q, scale_inv)
    # FP8 E4M3 keeps ~3 mantissa bits: every element stays within 1/16 relative error
    # of its own tile's range.
    tile_amax = expected.repeat_interleave(128, 0).repeat_interleave(128, 1)[
        : shape[0], : shape[1]
    ]
    tile_amax = tile_amax * torch.finfo(torch.float8_e4m3fn).max
    assert ((deq - weight).abs() <= tile_amax / 16).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("block", [(8, 4), (-1, -1)])
def test_chunked_experts_match_individual_matrices(monkeypatch, dtype, block):
    torch.manual_seed(42)
    weight = torch.randn(2, 3, 19, 13, dtype=dtype)
    weight[0, 0] = 0
    weight[1, 2, -1, -1] = 100
    original = weight.clone()
    expected = [create_fp8_quantized_param(matrix, block) for matrix in weight.flatten(0, 1)]

    # Force chunk boundaries inside and between experts, including a partial tail.
    monkeypatch.setattr(weight_quantize, "_FP8_CHUNK_ELEMENTS", 2 * 8 * 16)
    q, scales = create_fp8_quantized_param(weight, block)
    assert q.shape == weight.shape
    assert scales.shape == ((2, 3) if block == (-1, -1) else (2, 3, 3, 4))
    assert q.is_contiguous() and scales.is_contiguous()
    assert torch.equal(weight, original)
    for i, (expected_q, expected_scale) in enumerate(expected):
        actual = q.flatten(0, 1)[i]
        assert torch.equal(actual.view(torch.uint8), expected_q.view(torch.uint8))
        assert torch.equal(scales.flatten(0, 1)[i], expected_scale)


def test_all_zero_tile_stays_finite():
    torch.manual_seed(0)
    weight = torch.randn(256, 256)
    weight[:128, :128] = 0

    q, scale_inv = create_fp8_quantized_param(weight, BLOCK)

    assert torch.isfinite(q.float()).all()
    assert torch.isfinite(scale_inv).all()
    assert (q.float()[:128, :128] == 0).all()
    torch.testing.assert_close(_dequant(q, scale_inv)[:128, :128], weight[:128, :128])


def test_tensorwise_scale_is_scalar():
    torch.manual_seed(0)
    weight = torch.randn(200, 300)

    q, scale = create_fp8_quantized_param(weight, (-1, -1))

    assert q.shape == weight.shape
    assert scale.dim() == 0
    expected = weight.abs().max() / torch.finfo(torch.float8_e4m3fn).max
    torch.testing.assert_close(scale.float(), expected, rtol=1e-6, atol=0)
