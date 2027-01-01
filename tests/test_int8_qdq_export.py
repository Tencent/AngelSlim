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

"""CPU regression tests for INT8 QDQ/QLinear activation quant and QAT export."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from angelslim.compressor.qat import qat as qat_module
from angelslim.compressor.qat.modules.quantizer import QuantLinear
from angelslim.compressor.qat.qat import _qdq_input_scale, _qdq_weight_scale
from angelslim.compressor.quant.core.quant_func import (
    quantize_weight_int,
    tensor_quant_dequant_int,
)
from angelslim.compressor.quant.modules.helper_layer import QDQModule, QLinear


def test_quantize_weight_int_preserves_per_channel_scale_shape_and_does_not_mutate_inputs():
    weight = torch.linspace(-1.0, 1.0, 32).reshape(4, 8)
    absmax = weight.abs().amax(dim=-1, keepdim=True)
    orig_weight = weight.clone()
    orig_absmax = absmax.clone()

    q, step = quantize_weight_int(weight, absmax, bits=8)

    # Per-channel (out, 1) must stay (4, 1) rather than expanding to (4, 8).
    assert step.shape == (4, 1)
    torch.testing.assert_close(step, orig_absmax / 127.0)
    torch.testing.assert_close(q * step, orig_weight, atol=1.0 / 127.0, rtol=0.0)
    # Caller tensors must not be mutated in place.
    torch.testing.assert_close(weight, orig_weight)
    torch.testing.assert_close(absmax, orig_absmax)

    # True group-wise (out, n_groups > 1) still expands across group columns.
    group_absmax = weight.reshape(4, 2, 4).abs().amax(dim=-1)
    qg, step_g = quantize_weight_int(weight, group_absmax, bits=8)
    assert step_g.shape == (4, 8)
    torch.testing.assert_close(qg * step_g, orig_weight, atol=1.0 / 127.0, rtol=0.0)


def test_int8_qat_real_export_matches_fake_quant():
    torch.manual_seed(0)
    quant_info = SimpleNamespace(
        quant_algo="int8_dynamic",
        quant_algo_info={"w": "int8_per-channel", "a": "int8_per-token-dynamic"},
    )
    linear = nn.Linear(16, 4, bias=False)
    qlinear = QuantLinear(linear, {}, quant_info, True, False)
    wq = qlinear.weight_quantizer
    with torch.no_grad():
        # Simulate a learned scale shifted away from initial absmax / 127.
        wq.scale.mul_(0.85)
        fake_w = wq.fake_quant(linear.weight.detach())

    export_scale = _qdq_weight_scale(wq, wq.scale)
    qdq = QDQModule(
        quant_algo="int8_dynamic",
        weight=linear.weight.detach().clone(),
        weight_scale=export_scale,
        bias=None,
    )

    assert qdq.weight_scale.shape == (4, 1)
    deq_w = qdq.weight.float() * qdq.weight_scale.float()
    torch.testing.assert_close(deq_w, fake_w, atol=1e-5, rtol=1e-5)


def test_int8_qdq_and_qlinear_forward_apply_input_scale():
    torch.manual_seed(0)
    weight = torch.randn(4, 8)
    absmax = weight.abs().amax(dim=-1, keepdim=True)
    input_scale = torch.tensor(0.05)
    x = torch.full((2, 8), 10.0)

    qdq = QDQModule(
        quant_algo="int8_static",
        weight=weight.clone(),
        weight_scale=absmax.clone(),
        bias=None,
        input_scale=input_scale.clone(),
    )
    qlinear = QLinear(
        quant_algo="int8_static",
        weight=qdq.weight,
        weight_scale=qdq.weight_scale,
        bias=None,
        input_scale=qdq.input_scale,
    )

    deq_w = qdq.weight.float() * qdq.weight_scale.float()
    expected_qinput = tensor_quant_dequant_int(x, qdq.input_scale, bits=8)
    expected = torch.nn.functional.linear(expected_qinput, deq_w)
    unquantized = torch.nn.functional.linear(x, deq_w)

    out_qdq = qdq(x)
    out_qlinear = qlinear(x)

    torch.testing.assert_close(out_qdq, expected)
    torch.testing.assert_close(out_qlinear, expected)
    # Confirm quantized activations actually differed from raw unquantized x.
    assert (out_qdq - unquantized).abs().max().item() > 1.0


def test_int8_qat_static_activation_scale_export_matches_fake_quant():
    torch.manual_seed(0)
    quant_info = SimpleNamespace(
        quant_algo="int8_static",
        quant_algo_info={"w": "int8_per-channel", "a": "int8_per-tensor"},
    )
    linear = nn.Linear(8, 4, bias=False)
    qlinear = QuantLinear(linear, {}, quant_info, True, True)
    x = torch.randn(2, 8) * 3.0
    with torch.no_grad():
        aq = qlinear.act_quantizer
        aq._set_quant_parameters(aq._compute_scales(x, "per-tensor") * 0.5)
        aq.init = True
        assert aq.scale is not None
        fake_out = qlinear(x)
        qdq = QDQModule(
            quant_algo="int8_static",
            weight=linear.weight.detach().clone(),
            weight_scale=_qdq_weight_scale(
                qlinear.weight_quantizer, qlinear.weight_quantizer.scale
            ),
            bias=None,
            input_scale=_qdq_input_scale(aq, aq.scale),
        )
        assert qdq.input_scale is not None
        qdq_out = qdq(x)

    torch.testing.assert_close(qdq_out, fake_out, atol=1e-4, rtol=1e-4)


def test_int8_qat_convert_end_to_end_zero3_and_non_zero3(monkeypatch):
    torch.manual_seed(0)
    quant_info = SimpleNamespace(
        quant_algo="int8_static",
        quant_algo_info={"w": "int8_per-channel", "a": "int8_per-tensor"},
    )
    x = torch.randn(2, 8) * 2.5

    def _build_model():
        torch.manual_seed(42)
        model = nn.Module()
        model.proj = QuantLinear(
            nn.Linear(8, 4, bias=False), {}, quant_info, True, True
        )
        with torch.no_grad():
            aq = model.proj.act_quantizer
            aq._set_quant_parameters(aq._compute_scales(x, "per-tensor") * 0.5)
            aq.init = True
        return model

    def _make_qat(model):
        qat = qat_module.QAT.__new__(qat_module.QAT)
        qat.quant_model = SimpleNamespace(model=model)
        qat.config = {}
        qat.save_fmt = "real"
        qat.plugin_config = {"quant_config": {"weight": {"qtype": "int8"}}}
        qat.quant_info = quant_info
        qat._rank0_state_dict = None
        qat._rank0_kv_scales = None
        return qat

    non_z3_model = _build_model()
    with torch.no_grad():
        fake_out = non_z3_model.proj(x)
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: False)
    _make_qat(non_z3_model).convert()
    assert isinstance(non_z3_model.proj, QDQModule)
    assert non_z3_model.proj.weight_scale.shape == (4, 1)
    with torch.no_grad():
        torch.testing.assert_close(non_z3_model.proj(x), fake_out, atol=1e-4, rtol=1e-4)

    torch.manual_seed(0)
    z3_model = _build_model()
    z3_qat = _make_qat(z3_model)
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: True)
    z3_qat.convert()
    assert z3_qat._rank0_state_dict["proj.weight_scale"].shape == (4, 1)
    torch.testing.assert_close(
        z3_qat._rank0_state_dict["proj.weight_scale"],
        non_z3_model.proj.weight_scale.detach().cpu(),
    )
    torch.testing.assert_close(
        z3_qat._rank0_state_dict["proj.input_scale"],
        non_z3_model.proj.input_scale.detach().cpu(),
    )
