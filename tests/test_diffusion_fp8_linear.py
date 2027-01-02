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

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from angelslim.compressor.diffusion import DynamicDiTQuantizer
from angelslim.compressor.diffusion.quant import quant_func
from angelslim.compressor.diffusion.quant.modules import linear as linear_mod
from angelslim.compressor.diffusion.quant.modules.linear import FP8DynamicLinear
from angelslim.compressor.diffusion.quant.quant_func import (
    fp8_per_block_quant,
    fp8_per_channel_quant,
    fp8_per_token_group_quant,
)

HAS_CUDA = torch.cuda.is_available()
HAS_NATIVE_FP8_CUDA = HAS_CUDA and torch.cuda.get_device_capability() >= (8, 9)

DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=pytest.mark.skipif(not HAS_CUDA, reason="CUDA required"),
    ),
]


class _TinyDiTBlock(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.block_proj = nn.Linear(in_features, out_features, bias=bias, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block_proj(x)
        if x.shape[-1] == out.shape[-1]:
            return x + out
        return out


def _rel_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


@pytest.mark.parametrize("device", DEVICES)
def test_fp8_per_block_native_false_shapes_and_accuracy(device):
    torch.manual_seed(0)
    ref_model = _TinyDiTBlock(256, 256, bias=True).to(device).eval()
    q_model = copy.deepcopy(ref_model)
    DynamicDiTQuantizer(quant_type="fp8-per-block", native_fp8_support=False).convert_linear(
        q_model
    )

    assert isinstance(q_model.block_proj, FP8DynamicLinear)

    # Covers M > 128, non-multiples of 128, B > 1 CFG batches, 4D spatial tensors, and empty input.
    shapes = [
        (200, 256),
        (2, 100, 256),
        (2, 4, 8, 256),
    ]
    with torch.no_grad():
        for shape in shapes:
            x = torch.randn(*shape, device=device, dtype=torch.bfloat16)
            ref = ref_model(x)
            out = q_model(x)
            assert out.shape == ref.shape
            assert out.dtype == torch.bfloat16
            assert torch.isfinite(out).all()
            assert _rel_error(out, ref) < 0.08

        # Non-contiguous 3D input (e.g., transposed sequence/batch layout)
        x_nc = torch.randn(100, 2, 256, device=device, dtype=torch.bfloat16).transpose(0, 1)
        assert not x_nc.is_contiguous()
        ref_nc = ref_model(x_nc)
        out_nc = q_model(x_nc)
        assert out_nc.shape == ref_nc.shape
        assert _rel_error(out_nc, ref_nc) < 0.08

        # Empty 3D input preserves prefix dimensions
        x_empty = torch.empty(2, 0, 256, device=device, dtype=torch.bfloat16)
        out_empty = q_model(x_empty)
        assert out_empty.shape == (2, 0, 256)

        # Bias-free layer with float32 and float16 inputs
        no_bias_ref = _TinyDiTBlock(256, 256, bias=False).to(device).eval()
        no_bias_q = copy.deepcopy(no_bias_ref)
        DynamicDiTQuantizer(quant_type="fp8-per-block", native_fp8_support=False).convert_linear(
            no_bias_q
        )
        for dtype, expected_dtype in [
            (torch.float32, torch.bfloat16),
            (torch.float16, torch.float16),
        ]:
            x_dt = torch.randn(2, 32, 256, device=device, dtype=dtype)
            out_dt = no_bias_q.block_proj(x_dt)
            ref_dt = no_bias_ref.block_proj(x_dt.to(torch.bfloat16))
            assert out_dt.shape == (2, 32, 256)
            assert out_dt.dtype == expected_dtype
            assert _rel_error(out_dt, ref_dt) < 0.08


@pytest.mark.parametrize("device", DEVICES)
def test_fp8_per_block_non_multiple_k_and_n(device):
    torch.manual_seed(1)
    w = torch.randn(192, 192, device=device, dtype=torch.bfloat16)
    b = torch.randn(192, device=device, dtype=torch.bfloat16)
    qw, ws = fp8_per_block_quant(w, block_size=128)
    layer = FP8DynamicLinear(
        weight=qw,
        weight_scale=ws,
        bias=nn.Parameter(b, requires_grad=False),
        native_fp8_support=False,
        quant_type="fp8-per-block",
        block_size=128,
    )

    x = torch.randn(2, 77, 192, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        ref = nn.functional.linear(x, w, b)
        out = layer(x)

    assert out.shape == (2, 77, 192)
    assert torch.isfinite(out).all()
    assert _rel_error(out, ref) < 0.08


@pytest.mark.parametrize("device", DEVICES)
def test_fp8_per_block_custom_block_size(device):
    torch.manual_seed(2)
    block_size = 64
    w = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    b = torch.randn(256, device=device, dtype=torch.bfloat16)
    qw, ws = fp8_per_block_quant(w, block_size=block_size)
    assert ws.shape == (4, 4)

    layer = FP8DynamicLinear(
        weight=qw,
        weight_scale=ws,
        bias=nn.Parameter(b, requires_grad=False),
        native_fp8_support=False,
        quant_type="fp8-per-block",
        block_size=block_size,
    )

    x = torch.randn(2, 70, 256, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        ref = nn.functional.linear(x, w, b)
        out = layer(x)

    assert out.shape == (2, 70, 256)
    assert torch.isfinite(out).all()
    assert _rel_error(out, ref) < 0.08


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("block_size", [128, 64])
def test_fp8_per_block_native_true_block_size_and_shape(monkeypatch, device, block_size):
    torch.manual_seed(3)
    w = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    b = torch.randn(256, device=device, dtype=torch.bfloat16)
    qw, ws = fp8_per_block_quant(w, block_size=block_size)
    recorded_a_scale_shapes = []

    def _fake_fp8_gemm_nt(a_fp8, b_fp8, out):
        a, a_s = a_fp8
        weight, weight_s = b_fp8
        aligned_m = (a.shape[0] + 3) // 4 * 4
        assert a_s.stride(0) == 1
        assert a_s.stride(1) == aligned_m
        recorded_a_scale_shapes.append(tuple(a_s.shape))
        a_dq = (a.float().view(a.shape[0], -1, block_size) * a_s.unsqueeze(-1)).reshape_as(a)
        b_dq = weight.float() * weight_s.repeat_interleave(block_size, dim=0).repeat_interleave(
            block_size, dim=1
        )
        out.copy_(torch.matmul(a_dq, b_dq.t()).to(out.dtype))

    monkeypatch.setattr(
        quant_func,
        "_ensure_deep_gemm",
        lambda: SimpleNamespace(fp8_gemm_nt=_fake_fp8_gemm_nt),
    )

    layer = FP8DynamicLinear(
        weight=qw,
        weight_scale=ws,
        bias=nn.Parameter(b, requires_grad=False),
        native_fp8_support=True,
        quant_type="fp8-per-block",
        block_size=block_size,
    )

    with torch.no_grad():
        for shape in [(256,), (32, 256), (2, 20, 256), (2, 4, 5, 256)]:
            x = torch.randn(*shape, device=device, dtype=torch.bfloat16)
            ref = nn.functional.linear(x, w, b)
            out = layer(x)
            assert out.shape == ref.shape
            assert _rel_error(out, ref) < 0.08
            expected_m = x.numel() // 256
            assert recorded_a_scale_shapes[-1] == (expected_m, 256 // block_size)


def test_fp8_per_token_cpu_quantization_dispatch():
    """Verify CPU tensors dispatch to the PyTorch fallback even when CUDA/Triton is active."""
    torch.manual_seed(7)
    x_cpu = torch.randn(32, 256, dtype=torch.bfloat16)
    qx, sx = fp8_per_token_group_quant(x_cpu, group_size=128)
    assert qx.device.type == "cpu"
    assert qx.dtype == torch.float8_e4m3fn
    assert sx.shape == (32, 2)
    deq = (qx.float().view(32, 2, 128) * sx.unsqueeze(-1)).view_as(x_cpu)
    assert _rel_error(deq, x_cpu) < 0.05

    cpu_model = _TinyDiTBlock(256, 256, bias=True).eval()
    DynamicDiTQuantizer(quant_type="fp8-per-token", native_fp8_support=True).convert_linear(
        cpu_model
    )
    assert isinstance(cpu_model.block_proj, FP8DynamicLinear)
    assert cpu_model.block_proj.weight.device.type == "cpu"
    assert cpu_model.block_proj.weight_scale.shape == (1, 256)

    if HAS_NATIVE_FP8_CUDA:
        cpu_model.to("cuda")
        x_cuda = torch.randn(2, 16, 256, device="cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            out = cpu_model(x_cuda)
        assert out.shape == (2, 16, 256)
        assert torch.isfinite(out).all()


@pytest.mark.skipif(
    not HAS_NATIVE_FP8_CUDA, reason="SM89+ CUDA GPU required for native FP8 scaled_mm"
)
def test_fp8_per_token_batched_shapes_and_accuracy_cuda():
    torch.manual_seed(4)
    device = "cuda"
    ref_model = _TinyDiTBlock(256, 256, bias=True).to(device).eval()
    q_model = copy.deepcopy(ref_model)
    DynamicDiTQuantizer(quant_type="fp8-per-token", native_fp8_support=True).convert_linear(
        q_model
    )

    assert isinstance(q_model.block_proj, FP8DynamicLinear)

    shapes = [
        (32, 256),
        (1, 16, 256),
        (2, 64, 256),
        (4, 16, 256),
        (2, 4, 8, 256),
    ]
    with torch.no_grad():
        for shape in shapes:
            x = torch.randn(*shape, device=device, dtype=torch.bfloat16)
            ref = ref_model(x)
            out = q_model(x)
            assert out.shape == ref.shape
            assert torch.isfinite(out).all()
            assert _rel_error(out, ref) < 0.08

        # Non-contiguous batched 3D input
        x_nc = torch.randn(32, 2, 256, device=device, dtype=torch.bfloat16).transpose(0, 1)
        assert not x_nc.is_contiguous()
        ref_nc = ref_model(x_nc)
        out_nc = q_model(x_nc)
        assert out_nc.shape == ref_nc.shape
        assert _rel_error(out_nc, ref_nc) < 0.08

        # Empty 3D input
        x_empty = torch.empty(2, 0, 256, device=device, dtype=torch.bfloat16)
        assert q_model(x_empty).shape == (2, 0, 256)


@pytest.mark.parametrize("device", DEVICES)
def test_fp8_per_token_sgl_batched_shapes(monkeypatch, device):
    torch.manual_seed(5)
    w = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    b = torch.randn(256, device=device, dtype=torch.bfloat16)
    qw, ws = fp8_per_channel_quant(w)

    def _fake_sgl_quant(x, q_out, s_out):
        qx, sx = fp8_per_token_group_quant(x, x.shape[-1])
        q_out.copy_(qx)
        s_out.copy_(sx)

    def _fake_sgl_scaled_mm(a, b_t, a_scale, b_scale, out_dtype, bias=None):
        res = torch.matmul(
            a.float() * a_scale.float(),
            (b_t.float() * b_scale.t().float()),
        ).to(out_dtype)
        if bias is not None:
            res = res + bias
        return res

    monkeypatch.setattr(
        quant_func,
        "_ensure_sgl_kernel",
        lambda: SimpleNamespace(
            sgl_per_token_quant_fp8=_fake_sgl_quant,
            fp8_scaled_mm=_fake_sgl_scaled_mm,
        ),
    )
    if device == "cpu":
        # fp8_per_token_quant_sgl allocates on CUDA; use device-matching helper on CPU.
        monkeypatch.setattr(
            linear_mod,
            "fp8_per_token_quant_sgl",
            lambda x: fp8_per_token_group_quant(x, x.shape[-1]),
        )

    layer = FP8DynamicLinear(
        weight=qw,
        weight_scale=ws,
        bias=nn.Parameter(b, requires_grad=False),
        native_fp8_support=True,
        quant_type="fp8-per-token-sgl",
    )

    shapes = [
        (32, 256),
        (1, 16, 256),
        (2, 16, 256),
        (4, 16, 256),
        (2, 4, 8, 256),
    ]
    with torch.no_grad():
        for shape in shapes:
            x = torch.randn(*shape, device=device, dtype=torch.bfloat16)
            ref = nn.functional.linear(x, w, b)
            out = layer(x)
            assert out.shape == ref.shape
            assert _rel_error(out, ref) < 0.08

        x_nc = torch.randn(16, 2, 256, device=device, dtype=torch.bfloat16).transpose(0, 1)
        assert not x_nc.is_contiguous()
        ref_nc = nn.functional.linear(x_nc, w, b)
        out_nc = layer(x_nc)
        assert out_nc.shape == ref_nc.shape
        assert _rel_error(out_nc, ref_nc) < 0.08


@pytest.mark.parametrize("device", DEVICES)
def test_fp8_per_tensor_shapes_and_accuracy(device):
    torch.manual_seed(6)
    native_modes = [False]
    if device == "cuda" and HAS_NATIVE_FP8_CUDA:
        native_modes.append(True)

    for native in native_modes:
        ref_model = _TinyDiTBlock(256, 256, bias=True).to(device).eval()
        q_model = copy.deepcopy(ref_model)
        DynamicDiTQuantizer(quant_type="fp8-per-tensor", native_fp8_support=native).convert_linear(
            q_model
        )

        with torch.no_grad():
            for shape in [(32, 256), (2, 16, 256), (2, 4, 8, 256)]:
                x = torch.randn(*shape, device=device, dtype=torch.bfloat16)
                ref = ref_model(x)
                out = q_model(x)
                assert out.shape == ref.shape
                assert torch.isfinite(out).all()
                assert _rel_error(out, ref) < 0.12
