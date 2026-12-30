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

import csv
import datetime
import importlib.util
import json
import math
import multiprocessing as mp
import os
import socket
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

# DAQ's core/kernels.py imports triton at module load time; on CPU-only Windows/macOS
# hosts without triton installed, pre-import transformers (so torch._dynamo sees the
# true absence of triton) and scope a minimal decorator stub strictly to quant import.
_TRITON_STUBBED = importlib.util.find_spec("triton") is None and "triton" not in sys.modules
if _TRITON_STUBBED:
    import transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe  # noqa: F401

    _triton_stub = types.ModuleType("triton")
    _triton_stub.jit = lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)
    _triton_lang = types.ModuleType("triton.language")
    _triton_lang.constexpr = int
    _triton_stub.language = _triton_lang
    sys.modules["triton"] = _triton_stub
    sys.modules["triton.language"] = _triton_lang

try:
    from angelslim.compressor.quant.core.config import QuantConfig  # noqa: E402
    from angelslim.compressor.quant.core.diagnostics import (  # noqa: E402
        QuantDiagnosticReporter,
        StreamingErrorAccumulator,
        compute_scale_stats,
    )
    from angelslim.compressor.quant.core.metrics import mse_loss, snr_loss  # noqa: E402
    from angelslim.compressor.quant.core.quant_func import (  # noqa: E402
        pseudo_quantize_tensor,
        weight_dequant,
    )
    from angelslim.compressor.quant.modules.awq.awq import AWQ  # noqa: E402
    from angelslim.compressor.quant.modules.fp8.lepto_fp8 import LeptoFP8  # noqa: E402
    from angelslim.compressor.quant.modules.gptq.gptaq_module import (  # noqa: E402
        GPTAQModule,
    )
    from angelslim.compressor.quant.modules.gptq.gptq import GPTQ  # noqa: E402
    from angelslim.compressor.quant.modules.gptq.gptq_module import (  # noqa: E402
        GPTQModule,
    )
    from angelslim.compressor.quant.modules.helper_layer import (  # noqa: E402
        NVFP4QDQModule,
        QDQModule,
    )
    from angelslim.compressor.quant.modules.nvfp4.nvfp4 import NVFP4  # noqa: E402
    from angelslim.compressor.quant.ptq import PTQ  # noqa: E402
    from angelslim.engine import Engine  # noqa: E402
    from angelslim.utils.config_parser import QuantizationConfig  # noqa: E402
finally:
    if _TRITON_STUBBED:
        sys.modules.pop("triton", None)
        sys.modules.pop("triton.language", None)

# ---------------------------------------------------------------------------
# 1. BF16/FP8 precision & dtype contract for core/metrics.py
# ---------------------------------------------------------------------------


def test_metrics_bf16_and_fp8_precision():
    """Verify BF16/FP8 upcast prevents mantissa absorption while keeping FP32/FP64."""
    torch.manual_seed(42)
    y_real = torch.randn((1, 2048, 4096), dtype=torch.bfloat16) * 3.0
    y_pred = (y_real.float() + 0.013 * torch.randn((1, 2048, 4096))).to(torch.bfloat16)

    oracle_mse = ((y_pred.double() - y_real.double()) ** 2).mean().item()
    oracle_snr = (
        ((y_pred.double() - y_real.double()) ** 2).sum() / ((y_real.double() ** 2).sum() + 1e-7)
    ).item()

    # Naive BF16 reduction suffers severe mantissa absorption compared to FP64 oracle.
    naive_bf16_mse = ((y_pred - y_real) ** 2).mean()
    assert naive_bf16_mse.dtype == torch.bfloat16
    assert abs(naive_bf16_mse.item() - oracle_mse) / oracle_mse > 5e-4

    # Fixed metrics upcast BF16/FP16/FP8 to FP32 and match FP64 oracle tightly.
    fixed_mse = mse_loss(y_pred, y_real)
    fixed_snr = snr_loss(y_pred, y_real)
    assert fixed_mse.dtype == torch.float32
    assert fixed_snr.dtype == torch.float32
    assert abs(fixed_mse.item() - oracle_mse) / oracle_mse < 1e-5
    assert abs(fixed_snr.item() - oracle_snr) / oracle_snr < 1e-5

    fp8_real = torch.tensor([1.0, -2.0, 0.5, 4.0], dtype=torch.float8_e4m3fn)
    fp8_pred = torch.tensor([1.125, -2.0, 0.5, 3.5], dtype=torch.float8_e4m3fn)
    fp8_mse = mse_loss(fp8_pred, fp8_real)
    fp8_snr = snr_loss(fp8_pred, fp8_real)
    assert fp8_mse.dtype == torch.float32 and math.isfinite(fp8_mse.item())
    assert fp8_snr.dtype == torch.float32 and math.isfinite(fp8_snr.item())

    # Exact FP32 and FP64 dtypes are preserved untouched.
    x32 = torch.randn((4, 16), dtype=torch.float32)
    y32 = x32 + 0.1
    assert mse_loss(y32, x32).dtype == torch.float32
    assert snr_loss(y32, x32).dtype == torch.float32

    x64 = x32.double()
    y64 = y32.double()
    assert mse_loss(y64, x64).dtype == torch.float64
    assert snr_loss(y64, x64).dtype == torch.float64


# ---------------------------------------------------------------------------
# 2. StreamingErrorAccumulator oracle accuracy & edge-case tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_streaming_accumulator_matches_fp64_oracle(dtype):
    torch.manual_seed(7)
    shape = (1, 2048, 4096) if dtype == torch.bfloat16 else (4, 128, 256)
    ref = (torch.randn(shape) * 2.5).to(dtype)
    quant = (ref.float() + 0.02 * torch.randn(shape)).to(dtype)

    acc = StreamingErrorAccumulator()
    half = shape[-2] // 2
    acc.update(ref[:, :half, :], quant[:, :half, :])
    acc.update(ref[:, half:, :], quant[:, half:, :])
    got = acc.compute()

    r64 = ref.double().reshape(-1)
    q64 = quant.double().reshape(-1)
    diff64 = r64 - q64
    sum_sq_err = (diff64 * diff64).sum().item()
    sum_sq_ref = (r64 * r64).sum().item()
    sum_sq_q = (q64 * q64).sum().item()
    dot = (r64 * q64).sum().item()
    exp_mse = sum_sq_err / r64.numel()
    exp_nsr = sum_sq_err / sum_sq_ref
    exp_sqnr = 10.0 * math.log10(sum_sq_ref / sum_sq_err)
    exp_cos = dot / (math.sqrt(sum_sq_ref) * math.sqrt(sum_sq_q))
    exp_max = diff64.abs().max().item()

    assert abs(got["mse"] - exp_mse) / exp_mse < 1e-6
    assert abs(got["rmse"] - math.sqrt(exp_mse)) / math.sqrt(exp_mse) < 1e-6
    assert abs(got["nsr"] - exp_nsr) / exp_nsr < 1e-6
    assert abs(got["sqnr_db"] - exp_sqnr) < 1e-6
    assert abs(got["cosine_sim"] - exp_cos) < 1e-6
    assert abs(got["max_abs_err"] - exp_max) / exp_max < 1e-6
    assert got["numel"] == r64.numel()
    assert got["samples"] == 2


def test_streaming_accumulator_dead_channels_extreme_bf16_and_nan_sanitization():
    acc_zero = StreamingErrorAccumulator()
    zeros = torch.zeros((8, 16), dtype=torch.bfloat16)
    acc_zero.update(zeros, zeros)
    m0 = acc_zero.compute()
    assert all(
        math.isfinite(m0[k])
        for k in ("mse", "rmse", "nsr", "sqnr_db", "cosine_sim", "max_abs_err")
    )
    assert m0["mse"] == 0.0 and m0["nsr"] == 0.0 and m0["cosine_sim"] == 1.0

    acc_dead_noisy = StreamingErrorAccumulator()
    acc_dead_noisy.update(zeros, torch.full_like(zeros, 0.25))
    m1 = acc_dead_noisy.compute()
    assert all(
        math.isfinite(m1[k])
        for k in ("mse", "rmse", "nsr", "sqnr_db", "cosine_sim", "max_abs_err")
    )
    assert m1["mse"] > 0.0 and m1["cosine_sim"] == 0.0 and m1["sqnr_db"] == -120.0

    ref_ext = torch.full((4, 16), 1.0e25, dtype=torch.bfloat16)
    q_ext = torch.full((4, 16), 1.015625e25, dtype=torch.bfloat16)
    acc_ext = StreamingErrorAccumulator()
    acc_ext.update(ref_ext, q_ext)
    m_ext = acc_ext.compute()
    oracle_ext = ((ref_ext.double() - q_ext.double()) ** 2).mean().item()
    assert math.isfinite(m_ext["mse"])
    assert abs(m_ext["mse"] - oracle_ext) / oracle_ext < 1e-6

    ref_bad = torch.tensor([1.0, float("nan"), 2.0, float("inf")], dtype=torch.float32)
    q_bad = torch.tensor([1.1, 0.0, 1.9, 2.0], dtype=torch.float32)
    acc_bad = StreamingErrorAccumulator()
    acc_bad.update(ref_bad, q_bad)
    m_bad = acc_bad.compute()
    assert m_bad["non_finite_count"] == 2
    assert m_bad["numel"] == 2
    encoded = json.dumps(m_bad, allow_nan=False)
    assert "NaN" not in encoded and "Infinity" not in encoded


def test_all_nan_ranking_meta_and_mps_safety():
    # All-NaN tensor must NOT report fake mse=0.0/sqnr=120.0; must rank FIRST.
    acc = StreamingErrorAccumulator()
    nans = torch.full((4, 8), float("nan"), dtype=torch.float32)
    acc.update(torch.ones((4, 8)), nans)
    metrics = acc.compute()
    assert metrics["numel"] == 0
    assert metrics["non_finite_count"] == 32
    assert metrics["mse"] is None
    assert metrics["nsr"] is None
    assert metrics["sqnr_db"] == -120.0
    assert metrics["cosine_sim"] == 0.0

    reporter = QuantDiagnosticReporter(quant_algo="fp8_static", top_k_ignore=3)
    w = torch.randn((8, 16))
    reporter.record_weight_error("model.layers.0.self_attn.q_proj", w, w + 0.01)
    reporter.record_weight_error("model.layers.0.mlp.down_proj", w, w * 0.1 + 2.0)
    reporter.record_weight_error(
        "model.layers.1.mlp.corrupt_proj",
        w,
        torch.full_like(w, float("nan")),
    )
    ranked = reporter.recommend_ignore_layers(top_k=3)
    assert ranked[0]["module"] == "model.layers.1.mlp.corrupt_proj"
    assert "non_finite_values" in ranked[0]["warnings"]
    assert ranked[1]["module"] == "model.layers.0.mlp.down_proj"

    # Meta tensors must be silently skipped without RuntimeError.
    meta_a = torch.empty((4, 4), device="meta")
    meta_b = torch.empty((4, 4), device="meta")
    acc_meta = StreamingErrorAccumulator()
    acc_meta.update(meta_a, meta_b)
    assert acc_meta.compute()["numel"] == 0
    assert compute_scale_stats(meta_a) is None

    # MPS tensors (if available on Apple Silicon) must not crash on float64 conversion.
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        mps_ref = torch.randn((8, 16), device="mps", dtype=torch.float16)
        mps_q = mps_ref + 0.05
        acc_mps = StreamingErrorAccumulator()
        acc_mps.update(mps_ref, mps_q)
        mps_m = acc_mps.compute()
        assert mps_m["mse"] > 0.0 and math.isfinite(mps_m["sqnr_db"])
        mps_scale_stats = compute_scale_stats(torch.tensor([0.2, 0.5], device="mps"))
        assert mps_scale_stats is not None and mps_scale_stats["scale_outlier"] is False


# ---------------------------------------------------------------------------
# 3. QuantDiagnosticReporter, Cross-Rank TP Merge & Config Normalization
# ---------------------------------------------------------------------------


def test_reporter_outliers_ranking_atomic_json_lf_csv_and_disabled_noop(tmp_path):
    reporter = QuantDiagnosticReporter(quant_algo="fp8_static", top_k_ignore=2)
    w_good = torch.randn((16, 32))
    reporter.record_weight_error(
        "model.layers.0.self_attn.q_proj",
        w_good,
        w_good + 0.001,
        weight_scale=torch.tensor([0.2, 0.4]),
    )
    reporter.record_weight_error(
        "model.layers.0.mlp.down_proj",
        w_good,
        w_good * 0.2 + 1.5,
        weight_scale=torch.tensor([0.1, 2.3]),
        hessian_loss=float("nan"),
    )
    reporter.record_weight_error(
        "model.layers.1.mlp.gate_proj",
        w_good,
        w_good + 0.25,
        weight_scale=torch.tensor([1e-6, 0.5]),
    )

    rec_down = reporter.weight_records["model.layers.0.mlp.down_proj"]
    assert rec_down["scale_outlier"] is True
    assert "weight_scale_outlier" in rec_down["warnings"]
    assert "low_cosine_sim" in rec_down["warnings"]
    assert rec_down["hessian_loss"] is None

    rec_gate = reporter.weight_records["model.layers.1.mlp.gate_proj"]
    assert rec_gate["scale_outlier"] is True

    top2 = reporter.recommend_ignore_layers(top_k=2)
    assert len(top2) == 2
    assert top2[0]["module"] == "model.layers.0.mlp.down_proj"
    assert top2[1]["module"] == "model.layers.1.mlp.gate_proj"

    out_json = reporter.export(str(tmp_path), write_csv=True)
    assert out_json == str(tmp_path / "quant_error_report.json")
    assert list(tmp_path.glob("*.tmp")) == []

    parsed = json.loads(Path(out_json).read_text(encoding="utf-8"))
    assert parsed["schema_version"] == 1
    assert parsed["summary"]["num_modules"] == 3
    assert parsed["summary"]["scale_outlier_modules"] == 2
    assert parsed["recommended_ignore_layers"][0]["module"] == "model.layers.0.mlp.down_proj"

    csv_path = tmp_path / "quant_error_report.csv"
    assert csv_path.exists()
    raw_csv_bytes = csv_path.read_bytes()
    assert b"\r\r\n" not in raw_csv_bytes
    assert b"\r\n" not in raw_csv_bytes
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3

    # Uppercase .JSON/.CSV extensions and trailing slash/backslash resolution.
    upper_rep = QuantDiagnosticReporter(quant_algo="fp8_static", report_path="CUSTOM.CSV")
    upper_rep.record_weight_error("m", w_good, w_good + 0.01)
    upper_json = upper_rep.export(str(tmp_path / "upper"))
    assert upper_json.endswith("CUSTOM.json")
    assert (tmp_path / "upper" / "CUSTOM.CSV").exists()

    # Disabled reporter is a strict no-op and writes nothing.
    disabled = QuantDiagnosticReporter(quant_algo="fp8_static", enabled=False)
    assert disabled.record_weight_error("m", w_good, w_good + 1.0) is None
    disabled.update_layer_output("l", w_good, w_good + 1.0)
    assert disabled.finalize_layer_output("l") is None
    assert disabled.export(str(tmp_path / "should_not_exist")) is None
    assert not (tmp_path / "should_not_exist").exists()


def test_merge_rank_payloads_worst_case_tp_sharding():
    r0 = QuantDiagnosticReporter(quant_algo="fp8_static")
    r1 = QuantDiagnosticReporter(quant_algo="fp8_static")
    w = torch.randn((8, 16))
    r0.record_weight_error(
        "model.layers.0.self_attn.o_proj",
        w,
        w + 0.001,
        weight_scale=torch.tensor([0.2]),
    )
    r1.record_weight_error(
        "model.layers.0.self_attn.o_proj",
        w,
        w * 0.2 + 1.5,
        weight_scale=torch.tensor([2.5]),
    )
    r0.update_layer_output("model.layers.0", w, w + 0.01)
    r1.update_layer_output("model.layers.0", w, w + 0.5)

    p0 = r0.to_rank_payload()
    p0["rank"] = 0
    p1 = r1.to_rank_payload()
    p1["rank"] = 1

    r0.merge_rank_payloads([p1, p0])
    merged_w = r0.weight_records["model.layers.0.self_attn.o_proj"]
    assert merged_w["scale_outlier"] is True
    assert "weight_scale_outlier" in merged_w["warnings"]
    assert "low_cosine_sim" in merged_w["warnings"]
    assert merged_w["nsr"] == p1["weight_records"]["model.layers.0.self_attn.o_proj"]["nsr"]
    assert (
        merged_w["cosine_sim"]
        == p1["weight_records"]["model.layers.0.self_attn.o_proj"]["cosine_sim"]
    )
    assert (
        r0.layer_records["model.layers.0"]["mse"] == p1["layer_records"]["model.layers.0"]["mse"]
    )


@pytest.mark.parametrize(
    "algo,qm",
    [
        ("fp8_static", {"weight": "per-tensor", "activation": "per-tensor", "group_size": -1}),
        ("int8_dynamic", {"weight": "per-channel", "activation": "per-token", "group_size": -1}),
        ("int4_gptq", {"weight": "per-group", "group_size": 128}),
        ("int4_gptaq", {"weight": "per-group", "group_size": 128}),
        ("nvfp4_gptq", {"weight": "per-group", "group_size": 16}),
        ("w4a8i8", {"weight": "per-group", "group_size": 128}),
        (
            "int4_awq",
            {"weight": "per-group", "group_size": 128, "zero_point": True, "mse_range": False},
        ),
        ("nvfp4_weight_only", {"weight": "per-group", "group_size": 16}),
        ("daq", {"weight": "per-tensor", "group_size": -1}),
    ],
)
def test_quant_config_normalizes_diagnostics_across_all_algos(algo, qm):
    q_default = QuantizationConfig(
        name=algo,
        bits=4 if "4" in algo else 8,
        quant_method=qm,
        error_report_path="   ",
    )
    cfg_default = QuantConfig(SimpleNamespace(quantization=q_default))
    assert cfg_default.quant_analyse is False
    assert cfg_default.error_report_path is None

    q_on = QuantizationConfig(
        name=algo,
        bits=4 if "4" in algo else 8,
        quant_method=qm,
        quant_analyse=True,
        error_report_path=" /tmp/custom_report.json ",
    )
    cfg_on = QuantConfig(SimpleNamespace(quantization=q_on))
    assert cfg_on.quant_analyse is True
    assert cfg_on.error_report_path == "/tmp/custom_report.json"


# ---------------------------------------------------------------------------
# 4. Real Integration Tests: PTQ._convert(), NVFP4, DeepSeek FP8, LeptoFP8
# ---------------------------------------------------------------------------


class _TinyDecoderLayer(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, hidden_states, **kwargs):
        h = self.self_attn.q_proj(hidden_states)
        h = h + self.mlp.down_proj(self.mlp.gate_proj(h) * self.mlp.up_proj(h))
        return (h,)


class _TinyLLM(nn.Module):
    def __init__(self, num_layers=1, hidden=32):
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3")
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(64, hidden)
        self.model.layers = nn.ModuleList([_TinyDecoderLayer(hidden) for _ in range(num_layers)])

    def forward(self, input_ids):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)[0]
        return h


def _make_ptq_for_convert_test(quant_algo: str, quant_analyse: bool):
    torch.manual_seed(11)
    model = _TinyLLM(num_layers=1, hidden=32)
    linear_layers = {
        "model.layers.0.self_attn.q_proj": model.model.layers[0].self_attn.q_proj,
        "model.layers.0.mlp.down_proj": model.model.layers[0].mlp.down_proj,
    }
    orig_weights = {k: v.weight.detach().clone() for k, v in linear_layers.items()}

    class _WeightObs:
        def __init__(self, w):
            self._w = w

        def scales(self):
            if "int8" in quant_algo:
                return self._w.detach().abs().amax(dim=-1)
            return self._w.detach().abs().amax() / 448.0

    observer_dict = {
        layer: SimpleNamespace(
            act_observer=None,
            kv_cache_observer=None,
            weight_observer=_WeightObs(layer.weight),
        )
        for layer in linear_layers.values()
    }

    quant_config = SimpleNamespace(
        quant_algo=quant_algo,
        quant_algo_info={"w_group_size": 32},
        cpu_convert=True,
        quant_analyse=quant_analyse,
        error_report_path=None,
        quant_helpers=[],
    )

    class _FakeQuantModel:
        def __init__(self):
            self.model = model
            self.quant_config = quant_config
            self.act_scales_dict = {}
            self.weight_scales_dict = {}
            self.weight_scales_dict_2 = {}
            self.kv_cache_scales_dict = {}
            self.observer_layer_classes = [nn.Linear]
            self.quantized = False

        def get_weight_scales(self, sub_layer, obs):
            return obs.scales()

        def get_quant_convert_module(self):
            return self.model

        def get_qdq_module(self, sub_layer, name):
            return QDQModule(
                quant_algo=quant_algo,
                weight=sub_layer.weight,
                weight_scale=self.weight_scales_dict[name],
                bias=sub_layer.bias,
                input_scale=self.act_scales_dict.get(name),
            )

    ptq = PTQ.__new__(PTQ)
    ptq.quant_model = _FakeQuantModel()
    ptq.quant_algo = quant_algo
    ptq.absolute_model_path = None
    ptq.ptq_hook = SimpleNamespace(
        quant_layers_dict=linear_layers,
        observer_dict=observer_dict,
        remove_hook=lambda: None,
        post_process=lambda: None,
    )
    ptq.diagnostic_reporter = (
        QuantDiagnosticReporter(quant_algo=quant_algo) if quant_analyse else None
    )
    return ptq, orig_weights


@pytest.mark.parametrize("quant_algo", ["int8_dynamic", "fp8_static"])
def test_ptq_convert_captures_pre_mutation_weight_qdq_error(quant_algo):
    ptq, orig_weights = _make_ptq_for_convert_test(quant_algo, quant_analyse=True)
    ptq._convert()

    assert ptq.quant_model.quantized is True
    for name, ref_w in orig_weights.items():
        rec = ptq.diagnostic_reporter.weight_records[name]
        assert rec["mse"] > 0.0
        assert 0.9 < rec["cosine_sim"] < 1.0

        parts = name.split(".")
        mod = ptq.quant_model.model
        for p in parts:
            mod = getattr(mod, p)
        ws = mod.weight_scale.detach().float()
        while ws.ndim < mod.weight.ndim:
            ws = ws.unsqueeze(-1)
        deq_w = mod.weight.detach().float() * ws
        expected_mse = ((ref_w.double() - deq_w.double()) ** 2).mean().item()
        assert abs(rec["mse"] - expected_mse) / expected_mse < 1e-6


def test_ptq_convert_disabled_adds_zero_overhead_and_no_records():
    ptq, _ = _make_ptq_for_convert_test("int8_dynamic", quant_analyse=False)
    assert ptq.diagnostic_reporter is None
    ptq._convert()
    assert ptq.quant_model.quantized is True


def test_ptq_nvfp4_weight_only_convert_and_save_effective_scales(tmp_path):
    """NVFP4 CPU float8_e4m3fn scales must NOT crash PTQ.save() or flag 448.0 outliers."""
    torch.manual_seed(31)
    model = _TinyLLM(num_layers=1, hidden=32)
    linear_layers = {
        "model.layers.0.self_attn.q_proj": model.model.layers[0].self_attn.q_proj,
        "model.layers.0.mlp.down_proj": model.model.layers[0].mlp.down_proj,
    }
    orig_weights = {k: v.weight.detach().clone() for k, v in linear_layers.items()}
    quant_config = SimpleNamespace(
        quant_algo="nvfp4_weight_only",
        quant_algo_info={"block_size": 16, "weight_only": True},
        cpu_convert=True,
        quant_analyse=True,
        error_report_path=None,
        quant_helpers=[],
    )

    class _NoopSave:
        def __init__(self, _qm):
            pass

        def save(self, _out_dir):
            pass

    class _FakeNVFP4Model:
        def __init__(self):
            self.model = model
            self.quant_config = quant_config
            self.act_scales_dict = {}
            self.weight_scales_dict = {}
            self.weight_scales_dict_2 = {}
            self.kv_cache_scales_dict = {}
            self.weight_observer_amax_dict = {}
            self.observer_layer_classes = [nn.Linear]
            self.quantized = False

        def get_quant_convert_module(self):
            return self.model

        def fuse_observer_amax_weight_only(self, name):
            return self.weight_observer_amax_dict[name]

        def get_nvfp4_qdq_module(self, sub_layer, name):
            return NVFP4QDQModule(
                weight=sub_layer.weight,
                weight_scale=self.weight_scales_dict[name],
                weight_scale_2=self.weight_scales_dict_2[name],
                bias=sub_layer.bias,
                block_size=16,
            )

        def get_save_func(self):
            return _NoopSave

    qm = _FakeNVFP4Model()
    ptq = PTQ.__new__(PTQ)
    ptq.quant_model = qm
    ptq.quant_algo = "nvfp4_weight_only"
    ptq.absolute_model_path = None
    ptq.transform_runner = SimpleNamespace(save=lambda: None)
    ptq.nvfp4 = NVFP4(qm)
    ptq.ptq_hook = SimpleNamespace(
        quant_layers_dict=linear_layers,
        observer_dict={},
        remove_hook=lambda: None,
        post_process=lambda: None,
    )
    ptq.diagnostic_reporter = QuantDiagnosticReporter(quant_algo="nvfp4_weight_only")

    ptq._convert()
    # weight_scales_dict holds float8_e4m3fn on CPU with max==448.0.
    for name in linear_layers:
        assert qm.weight_scales_dict[name].dtype == torch.float8_e4m3fn

    # PTQ.save() must NOT raise NotImplementedError('gt_cpu') and must use effective scales!
    ptq.save(str(tmp_path))
    report = json.loads((tmp_path / "quant_error_report.json").read_text(encoding="utf-8"))
    for name, ref_w in orig_weights.items():
        rec = report["modules"][name]
        assert rec["mse"] > 0.0
        assert rec["scale_outlier"] is False
        assert rec["weight_scale"]["scale_max"] < 1.5
        parts = name.split(".")
        mod = qm.model
        for p in parts:
            mod = getattr(mod, p)
        deq_w = mod.dequantize(mod.weight, mod.block_size, mod.weight_scale, mod.weight_scale_2)
        expected_mse = ((ref_w.double() - deq_w.double()) ** 2).mean().item()
        assert abs(rec["mse"] - expected_mse) / expected_mse < 1e-5


def test_ptq_convert_deepseek_fp8_source_and_multinode_deferred_save():
    """Verify FP8-native weight_scale_inv dequantization and no fake 0.0 on multi-node."""
    torch.manual_seed(37)
    model = _TinyLLM(num_layers=1, hidden=32)
    q_proj = model.model.layers[0].self_attn.q_proj

    # Give q_proj an FP8-native weight + weight_scale_inv (DeepSeek/KimiK2 layout).
    fp32_true = torch.randn((32, 32)) * 0.25
    scale_inv = torch.tensor([[fp32_true.abs().amax().item() / 448.0]], dtype=torch.float32)
    q_proj.weight = nn.Parameter(
        (fp32_true / scale_inv[0, 0]).to(torch.float8_e4m3fn), requires_grad=False
    )
    q_proj.weight_scale_inv = nn.Parameter(scale_inv, requires_grad=False)
    ref_deq_q = weight_dequant(q_proj.weight.detach().contiguous(), scale_inv.contiguous())

    # 1. Single-node: get_qdq_module dequantizes & quantizes q_proj into QDQModule.
    linear_layers = {"model.layers.0.self_attn.q_proj": q_proj}
    observer_dict = {
        q_proj: SimpleNamespace(
            act_observer=None,
            kv_cache_observer=None,
            weight_observer=SimpleNamespace(scales=lambda: ref_deq_q.abs().amax() / 448.0),
        )
    }

    class _FakeDeepSeekSingle:
        def __init__(self):
            self.model = model
            self.quant_config = SimpleNamespace(
                quant_algo="fp8_static",
                quant_algo_info={},
                cpu_convert=True,
                quant_analyse=True,
                error_report_path=None,
                quant_helpers=[],
            )
            self.act_scales_dict = {}
            self.weight_scales_dict = {}
            self.weight_scales_dict_2 = {}
            self.kv_cache_scales_dict = {}
            self.observer_layer_classes = [nn.Linear]
            self.quantized = False

        def get_weight_scales(self, sub_layer, obs):
            return obs.scales()

        def get_quant_convert_module(self):
            return self.model

        def get_qdq_module(self, sub_layer, name):
            deq = weight_dequant(
                sub_layer.weight.detach().contiguous(),
                sub_layer.weight_scale_inv.detach().contiguous(),
            )
            return QDQModule(
                quant_algo="fp8_static",
                weight=nn.Parameter(deq, requires_grad=False),
                weight_scale=self.weight_scales_dict[name],
                bias=sub_layer.bias,
            )

    ptq_single = PTQ.__new__(PTQ)
    ptq_single.quant_model = _FakeDeepSeekSingle()
    ptq_single.quant_algo = "fp8_static"
    ptq_single.absolute_model_path = None
    ptq_single.ptq_hook = SimpleNamespace(
        quant_layers_dict=linear_layers,
        observer_dict=observer_dict,
        remove_hook=lambda: None,
        post_process=lambda: None,
    )
    ptq_single.diagnostic_reporter = QuantDiagnosticReporter(quant_algo="fp8_static")
    ptq_single._convert()
    rec_single = ptq_single.diagnostic_reporter.weight_records["model.layers.0.self_attn.q_proj"]
    # Realistic FP8 error on [-0.5, 0.5] weights (NOT ~1e5x from unscaled [-448, 448]).
    assert rec_single["mse"] < 1e-3
    assert rec_single["cosine_sim"] > 0.99

    # 2. Multi-node: get_qdq_module returns sub_layer unchanged.
    model_multi = _TinyLLM(num_layers=1, hidden=32)
    m_q = model_multi.model.layers[0].self_attn.q_proj
    m_down = model_multi.model.layers[0].mlp.down_proj

    class _FakeDeepSeekMulti:
        def __init__(self):
            self.model = model_multi
            self.quant_config = SimpleNamespace(
                quant_algo="fp8_static",
                quant_algo_info={},
                cpu_convert=True,
                quant_analyse=True,
                error_report_path=None,
                quant_helpers=[],
            )
            self.act_scales_dict = {}
            self.weight_scales_dict = {
                "model.layers.0.self_attn.q_proj": m_q.weight.detach().abs().amax() / 448.0
            }
            self.weight_scales_dict_2 = {}
            self.kv_cache_scales_dict = {}
            self.observer_layer_classes = [nn.Linear]
            self.quantized = False

        def get_quant_convert_module(self):
            return self.model

        def get_qdq_module(self, sub_layer, name):
            return sub_layer

    ptq_multi = PTQ.__new__(PTQ)
    ptq_multi.quant_model = _FakeDeepSeekMulti()
    ptq_multi.quant_algo = "fp8_static"
    ptq_multi.absolute_model_path = None
    ptq_multi.ptq_hook = SimpleNamespace(
        quant_layers_dict={
            "model.layers.0.self_attn.q_proj": m_q,
            "model.layers.0.mlp.down_proj": m_down,
        },
        observer_dict={
            m_q: SimpleNamespace(act_observer=None, kv_cache_observer=None, weight_observer=None),
            m_down: SimpleNamespace(
                act_observer=None, kv_cache_observer=None, weight_observer=None
            ),
        },
        remove_hook=lambda: None,
        post_process=lambda: None,
    )
    ptq_multi.diagnostic_reporter = QuantDiagnosticReporter(quant_algo="fp8_static")
    ptq_multi._convert()
    # Deferred fp8 layer with scale gets simulated QDQ error (> 0.0, NOT fake 0.0).
    rec_m_q = ptq_multi.diagnostic_reporter.weight_records["model.layers.0.self_attn.q_proj"]
    assert rec_m_q["mse"] > 0.0
    # Unconverted layer without scale is skipped cleanly (NO fake mse=0.0 record).
    assert "model.layers.0.mlp.down_proj" not in ptq_multi.diagnostic_reporter.weight_records


def test_lepto_fp8_convert_captures_weight_qdq_error():
    torch.manual_seed(41)
    model = _TinyLLM(num_layers=1, hidden=32)
    q_proj = model.model.layers[0].self_attn.q_proj
    orig_w = q_proj.weight.detach().clone()

    class _FakeLeptoModel:
        def __init__(self):
            self.model = model
            self.modal_type = "LLM"
            self.act_scales_dict = {}
            self.weight_scales_dict = {}
            self.weight_scales_dict_2 = {}
            self.quant_config = SimpleNamespace(quant_bit=8, quant_algo="fp8_lepto")
            self.quantized = False

        def get_quant_module(self):
            return self.model.model.layers

        def get_weight_scales(self, sub_layer, obs):
            return obs.scales()

        def get_quant_convert_module(self):
            return self.model

        def get_qdq_module(self, sub_layer, name):
            return QDQModule(
                quant_algo="fp8_lepto",
                weight=sub_layer.weight,
                weight_scale=self.weight_scales_dict[name],
                bias=sub_layer.bias,
                input_scale=self.act_scales_dict.get(name),
            )

    ptq_hook = SimpleNamespace(
        quant_layers_dict={"model.layers.0.self_attn.q_proj": q_proj},
        observer_dict={
            q_proj: SimpleNamespace(
                weight_observer=SimpleNamespace(scales=lambda: orig_w.abs().amax()),
                act_observer=SimpleNamespace(scales=lambda: torch.tensor(2.0)),
            )
        },
        remove_hook=lambda: None,
    )
    reporter = QuantDiagnosticReporter(quant_algo="fp8_lepto")
    lepto = LeptoFP8(
        ptq_hook,
        _FakeLeptoModel(),
        seq_length=8,
        hidden_size=32,
        diagnostic_reporter=reporter,
    )
    lepto.scales_dict["model.layers.0.self_attn.q_proj"] = torch.tensor(0.25)
    lepto.convert()

    rec = reporter.weight_records["model.layers.0.self_attn.q_proj"]
    assert rec["mse"] > 0.0
    assert 0.99 < rec["cosine_sim"] < 1.0


@pytest.mark.parametrize("actorder", [False, True])
def test_gptq_module_fasterquant_pre_mutation_weight_error(actorder):
    torch.manual_seed(13)
    linear = nn.Linear(32, 32, bias=False)
    orig_w = linear.weight.data.clone()
    gptq_mod = GPTQModule(linear, quant_bits=4)
    for _ in range(4):
        x = torch.randn((1, 8, 32))
        gptq_mod.add_batch(x, linear(x))

    reporter = QuantDiagnosticReporter(quant_algo="int4_gptq")
    scale, _zero, input_perm = gptq_mod.fasterquant(
        group_size=16,
        actorder=actorder,
        sym=True,
        diagnostic_reporter=reporter,
        layer_name="model.layers.0.mlp.down_proj",
    )

    rec = reporter.weight_records["model.layers.0.mlp.down_proj"]
    ref_aligned = orig_w[:, input_perm] if input_perm is not None else orig_w
    q_written = linear.weight.data
    expected_mse = ((ref_aligned.double() - q_written.double()) ** 2).mean().item()

    assert rec["mse"] > 0.0
    assert abs(rec["mse"] - expected_mse) / expected_mse < 1e-6
    assert rec["hessian_loss"] is not None and math.isfinite(rec["hessian_loss"])
    assert scale.numel() > 0


def test_gptq_run_records_both_weight_and_block_output_error():
    torch.manual_seed(21)
    model = _TinyLLM(num_layers=1, hidden=32)
    samples = [torch.randint(0, 64, (1, 8)) for _ in range(2)]

    class _FakeGPTQModel:
        def __init__(self):
            self.model = model
            self.modal_type = "LLM"
            self.block_name = "model.layers"
            self.observer_layer_classes = [nn.Linear]
            self.using_multi_nodes = False
            self.quant_config = SimpleNamespace(
                quant_algo="int4_gptq",
                quant_bit=4,
                quant_algo_info={
                    "group_size": 16,
                    "ignore_layers": [],
                    "actorder": True,
                },
            )

        def get_quant_module(self):
            return self.model.model.layers

        def get_pre_transformer_modules(self):
            return {"model.embed_tokens": self.model.model.embed_tokens}

        def model_forward(self, dataloader):
            for batch in dataloader:
                try:
                    self.model(batch)
                except ValueError:
                    pass

    reporter = QuantDiagnosticReporter(quant_algo="int4_gptq")
    runner = GPTQ(
        _FakeGPTQModel(),
        seq_length=8,
        hidden_size=32,
        actorder=True,
        diagnostic_reporter=reporter,
    )
    runner.run(samples)

    assert "model.layers.0" in reporter.layer_records
    layer_rec = reporter.layer_records["model.layers.0"]
    assert layer_rec["mse"] > 0.0
    assert layer_rec["samples"] == 2
    assert math.isfinite(layer_rec["sqnr_db"])
    assert len(reporter.weight_records) == 4
    for mod_rec in reporter.weight_records.values():
        assert mod_rec["mse"] > 0.0


def test_gptaq_module_fasterquant_pre_mutation_weight_error():
    torch.manual_seed(17)
    linear = nn.Linear(32, 32, bias=False)
    orig_w = linear.weight.data.clone()
    mod = GPTAQModule(linear, quant_bits=4)
    for _ in range(3):
        x = torch.randn((1, 8, 32))
        mod.add_batch(x, linear(x), x + 0.05 * torch.randn_like(x))

    reporter = QuantDiagnosticReporter(quant_algo="int4_gptaq")
    mod.fasterquant(
        group_size=16,
        actorder=True,
        sym=True,
        diagnostic_reporter=reporter,
        layer_name="model.layers.0.self_attn.q_proj",
    )
    rec = reporter.weight_records["model.layers.0.self_attn.q_proj"]
    expected_mse = ((orig_w.double() - linear.weight.data.double()) ** 2).mean().item()
    assert rec["mse"] > 0.0
    assert abs(rec["mse"] - expected_mse) / expected_mse < 1e-6


def test_awq_apply_quant_and_run_mse_range_block_output_error(monkeypatch):
    import angelslim.compressor.quant.modules.awq.awq as awq_mod
    import angelslim.compressor.quant.modules.helper_layer as hl_mod

    monkeypatch.setattr(awq_mod, "get_best_device", lambda: "cpu")
    monkeypatch.setattr(hl_mod, "get_best_device", lambda: "cpu")

    torch.manual_seed(29)
    layer = _TinyDecoderLayer(hidden=32)
    orig_q_half = layer.self_attn.q_proj.weight.data.clone().half()
    expected_q, _, _ = pseudo_quantize_tensor(
        orig_q_half.clone(),
        w_bit=4,
        zero_point=True,
        q_group_size=16,
        get_scale_zp=True,
    )
    expected_mse = ((orig_q_half.double() - expected_q.double()) ** 2).mean().item()

    fake_model = SimpleNamespace(
        modal_type="LLM",
        block_name="model.layers",
        get_quant_module=lambda: nn.ModuleList([layer]),
        quant_config=SimpleNamespace(
            quant_bit=4,
            quant_algo_info={"group_size": 16, "zero_point": True, "mse_range": False},
        ),
    )

    reporter = QuantDiagnosticReporter(quant_algo="int4_awq")
    awq = AWQ(
        fake_model,
        seq_length=8,
        hidden_size=32,
        observer_layer_classes=[nn.Linear],
        diagnostic_reporter=reporter,
    )
    awq._apply_quant(
        layer,
        {"self_attn.q_proj": layer.self_attn.q_proj},
        layer_prefix="model.layers.0",
    )
    rec = reporter.weight_records["model.layers.0.self_attn.q_proj"]
    assert rec["mse"] > 0.0
    assert abs(rec["mse"] - expected_mse) / expected_mse < 1e-6

    # AWQ.run(mse_range=True) captures per-layer block-output reconstruction error.
    torch.manual_seed(33)
    model_run = _TinyLLM(num_layers=1, hidden=32)
    model_run.to(torch.float16)

    class _FakeLoader(list):
        batch_size = 1

    samples = _FakeLoader([torch.randint(0, 64, (1, 8)) for _ in range(2)])

    class _FakeAWQRunModel:
        def __init__(self):
            self.model = model_run
            self.modal_type = "LLM"
            self.block_name = "model.layers"
            self.quant_config = SimpleNamespace(
                quant_bit=4,
                quant_algo_info={"group_size": 16, "zero_point": True, "mse_range": True},
            )

        def get_quant_module(self):
            return self.model.model.layers

        def get_pre_transformer_modules(self):
            return {"model.embed_tokens": self.model.model.embed_tokens}

        def model_forward(self, dataloader):
            for batch in dataloader:
                try:
                    self.model(batch)
                except ValueError:
                    pass

    rep_run = QuantDiagnosticReporter(quant_algo="int4_awq")
    awq_run = AWQ(
        _FakeAWQRunModel(),
        seq_length=8,
        hidden_size=32,
        mse_range=True,
        observer_layer_classes=[nn.Linear],
        diagnostic_reporter=rep_run,
    )
    awq_run.dtype = torch.float16
    awq_run.scale_function = SimpleNamespace(
        auto_scale=lambda lyr, feat, kw: [],
        apply_scale=lambda lyr, sl, feat: None,
    )

    def _apply_clip_perturb(lyr, _clips):
        with torch.no_grad():
            lyr.mlp.down_proj.weight.data.clamp_(-0.05, 0.05)

    awq_run.clip_function = SimpleNamespace(
        auto_clip=lambda lyr, feat: [("mlp.down_proj", torch.tensor(0.05))],
        apply_clip=_apply_clip_perturb,
    )
    awq_run.run(samples)
    assert "model.layers.0" in rep_run.layer_records
    assert rep_run.layer_records["model.layers.0"]["samples"] == 2
    assert rep_run.layer_records["model.layers.0"]["mse"] > 0.0

    # Disabled AWQ run completes with zero reporter overhead.
    layer2 = _TinyDecoderLayer(hidden=32)
    awq_off = AWQ(
        fake_model,
        seq_length=8,
        hidden_size=32,
        observer_layer_classes=[nn.Linear],
        diagnostic_reporter=None,
    )
    awq_off._apply_quant(layer2, {"self_attn.q_proj": layer2.self_attn.q_proj})
    assert awq_off.diagnostic_reporter is None


@dataclass
class _DummyConfig:
    model_config: dict
    global_config: dict
    dataset_config: dict


def test_engine_save_empty_rank_env_and_auto_makedirs(tmp_path, monkeypatch):
    monkeypatch.setenv("RANK", "")
    save_dir = str(tmp_path / "nested_save_dir")
    engine = Engine()
    engine.compressor = [SimpleNamespace(save=lambda _p: None)]
    engine.compress_type = ["PTQ"]
    engine.only_inference = [False]
    cfg = _DummyConfig(
        model_config={"model_path": "/base"},
        global_config={"save_path": save_dir},
        dataset_config={"data_path": "/data"},
    )
    engine.save(save_path=save_dir, config=cfg)
    assert (Path(save_dir) / "angelslim_config.json").exists()


# ---------------------------------------------------------------------------
# 5. Real 2-Rank CPU Gloo Tests: Pre-Destroy Save & Symmetric Error Unwind
# ---------------------------------------------------------------------------


def _can_bind_loopback() -> bool:
    """Return True if the OS/sandbox permits binding a local TCP socket for Gloo."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return True
    except OSError:
        return False
    finally:
        sock.close()


class _FileStoreCPUProcessGroup(dist.ProcessGroup):
    """Real c10d ProcessGroup over FileStore used only when sandbox blocks TCP bind."""

    def __init__(self, store, rank: int, size: int):
        super().__init__(rank, size)
        self._store = store
        self._rank = rank
        self._size = size
        self._seq = 0

    def getBackendName(self):
        return "filestore_cpu"

    def _next_tag(self, op: str) -> str:
        self._seq += 1
        return f"{op}:{self._seq}"

    def barrier(self, opts=None):
        tag = self._next_tag("barrier")
        self._store.set(f"{tag}:{self._rank}", b"1")
        for r in range(self._size):
            self._store.get(f"{tag}:{r}")
        fut = torch.futures.Future()
        fut.set_result([])
        return torch._C._distributed_c10d._create_work_from_future(fut)

    def broadcast(self, tensors, opts=None):
        tag = self._next_tag("broadcast")
        src = opts.rootRank if opts is not None else 0
        t = tensors[0]
        if self._rank == src:
            raw = bytes(t.detach().cpu().contiguous().view(torch.uint8).tolist())
            self._store.set(tag, raw)
        else:
            data = self._store.get(tag)
            loaded = torch.tensor(list(data), dtype=torch.uint8).view(t.dtype).reshape(t.shape)
            t.copy_(loaded)
        fut = torch.futures.Future()
        fut.set_result(tensors)
        return torch._C._distributed_c10d._create_work_from_future(fut)

    def allgather(self, output_tensors_list, input_tensors, opts=None):
        tag = self._next_tag("allgather")
        inp = input_tensors[0].detach().cpu().contiguous()
        raw = bytes(inp.view(torch.uint8).tolist())
        self._store.set(f"{tag}:{self._rank}", raw)
        for r in range(self._size):
            data = self._store.get(f"{tag}:{r}")
            t = torch.tensor(list(data), dtype=torch.uint8).view(inp.dtype).reshape(inp.shape)
            output_tensors_list[0][r].copy_(t)
        fut = torch.futures.Future()
        fut.set_result(output_tensors_list[0])
        return torch._C._distributed_c10d._create_work_from_future(fut)

    def gather(self, output_tensors_list, input_tensors, opts=None):
        tag = self._next_tag("gather")
        dst = opts.rootRank if opts is not None else 0
        inp = input_tensors[0].detach().cpu().contiguous()
        raw = bytes(inp.view(torch.uint8).tolist())
        self._store.set(f"{tag}:{self._rank}", raw)
        if self._rank == dst:
            for r in range(self._size):
                data = self._store.get(f"{tag}:{r}")
                t = torch.tensor(list(data), dtype=torch.uint8).view(inp.dtype).reshape(inp.shape)
                output_tensors_list[0][r].copy_(t)
        fut = torch.futures.Future()
        fut.set_result([])
        return torch._C._distributed_c10d._create_work_from_future(fut)


def _init_worker_pg(rank: int, world_size: int, store_path: str, use_gloo: bool) -> None:
    store = dist.FileStore(store_path, world_size)
    store.set_timeout(datetime.timedelta(seconds=15))
    if use_gloo:
        if sys.platform == "darwin":
            os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
        backend = "gloo"
    else:
        backend = "filestore_cpu"
        if "filestore_cpu" not in dist.Backend.backend_list:
            dist.Backend.register_backend(
                "filestore_cpu",
                lambda st, r, sz, timeout: _FileStoreCPUProcessGroup(st, r, sz),
                devices=["cpu"],
            )
    dist.init_process_group(backend=backend, store=store, rank=rank, world_size=world_size)


def _gloo_worker_pre_destroy_save(
    rank: int,
    world_size: int,
    store_path: str,
    save_dir: str,
    use_gloo: bool,
):
    _init_worker_pg(rank, world_size, store_path, use_gloo)
    try:
        reporter = QuantDiagnosticReporter(quant_algo="fp8_static")
        torch.manual_seed(100 + rank)
        w_shared = torch.randn((16, 16))
        reporter.record_weight_error(
            "model.layers.0.self_attn.q_proj",
            w_shared,
            w_shared + (0.01 if rank == 0 else 0.08),
            weight_scale=torch.tensor([0.3]),
        )
        if rank == 0:
            reporter.record_weight_error(
                "model.layers.0.mlp.experts.0.gate_proj",
                w_shared,
                w_shared + 0.02,
                weight_scale=torch.tensor([0.25]),
            )
            reporter.record_weight_error(
                "model.layers.0.mlp.experts.1.gate_proj",
                w_shared,
                w_shared + 0.03,
                weight_scale=torch.tensor([0.35]),
            )
            reporter.update_layer_output("model.layers.0", w_shared, w_shared + 0.015)
            reporter.finalize_layer_output("model.layers.0")
        else:
            reporter.record_weight_error(
                "model.layers.0.mlp.experts.2.gate_proj",
                w_shared,
                w_shared + 0.05,
                weight_scale=torch.tensor([0.4]),
            )
            reporter.record_weight_error(
                "model.layers.0.mlp.experts.3.gate_proj",
                w_shared,
                w_shared * 0.1 + 1.0,
                weight_scale=torch.tensor([2.4]),
            )

        class _DestroyingSaveFunc:
            def __init__(self, _qm):
                pass

            def save(self, out_dir):
                dist.barrier()
                dist.destroy_process_group()
                if rank == 0:
                    os.makedirs(out_dir, exist_ok=True)
                    Path(out_dir, "ckpt_marker.txt").write_text("ok", encoding="utf-8")

        ptq = PTQ.__new__(PTQ)
        ptq.quant_algo = "fp8_static"
        ptq.transform_runner = SimpleNamespace(save=lambda: None)
        ptq.diagnostic_reporter = reporter
        ptq.quant_model = SimpleNamespace(
            quant_config=SimpleNamespace(quant_analyse=True, error_report_path=None),
            act_scales_dict={},
            weight_scales_dict={},
            weight_scales_dict_2={},
            get_save_func=lambda: _DestroyingSaveFunc,
        )

        engine = Engine()
        engine.compressor = [ptq]
        engine.compress_type = ["PTQ"]
        engine.only_inference = [False]
        cfg = _DummyConfig(
            model_config={"model_path": "/base"},
            global_config={"save_path": save_dir},
            dataset_config={"data_path": "/data"},
        )
        engine.save(save_path=save_dir, config=cfg)
        assert not dist.is_initialized()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn_two_ranks(target, store_path: str, arg_path: str, timeout: int = 60) -> None:
    use_gloo = _can_bind_loopback()
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=target, args=(rank, 2, store_path, arg_path, use_gloo))
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=timeout)
        assert p.exitcode == 0, f"Worker exited with code {p.exitcode}"


def test_two_rank_gloo_ptq_save_merges_experts_before_destroy_process_group(tmp_path):
    store_path = str(tmp_path / "gloo_store")
    save_dir = str(tmp_path / "saved_ckpt")
    _spawn_two_ranks(_gloo_worker_pre_destroy_save, store_path, save_dir, timeout=60)

    report_path = Path(save_dir) / "quant_error_report.json"
    assert report_path.exists()
    assert list(Path(save_dir).glob("*.tmp")) == []

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["world_size"] == 2
    assert report["summary"]["num_modules"] == 5
    for expert_idx in range(4):
        key = f"model.layers.0.mlp.experts.{expert_idx}.gate_proj"
        assert key in report["modules"]
    assert "model.layers.0.self_attn.q_proj" in report["modules"]
    # Worst-case TP shard merge keeps Rank 1's higher residual (0.08^2 = 0.0064 vs 0.01^2).
    assert report["modules"]["model.layers.0.self_attn.q_proj"]["mse"] > 0.005
    assert "model.layers.0" in report["layers"]
    assert (
        report["recommended_ignore_layers"][0]["module"]
        == "model.layers.0.mlp.experts.3.gate_proj"
    )
    assert report["modules"]["model.layers.0.mlp.experts.3.gate_proj"]["scale_outlier"] is True

    cfg_path = Path(save_dir) / "angelslim_config.json"
    assert cfg_path.exists()
    cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg_json["global_config"]["save_path"] == "Save Model Path"


def _gloo_worker_export_failure(
    rank: int,
    world_size: int,
    store_path: str,
    bad_save_path: str,
    use_gloo: bool,
):
    _init_worker_pg(rank, world_size, store_path, use_gloo)
    try:
        reporter = QuantDiagnosticReporter(quant_algo="fp8_static")
        w = torch.ones((8, 8))
        reporter.record_weight_error(f"rank{rank}.proj", w, w + 0.05)

        class _CollectiveSaveFunc:
            def __init__(self, _qm):
                pass

            def save(self, _out_dir):
                # Would deadlock if Rank 0 aborted while Rank 1 entered here!
                dist.barrier()

        ptq = PTQ.__new__(PTQ)
        ptq.quant_algo = "fp8_static"
        ptq.transform_runner = SimpleNamespace(save=lambda: None)
        ptq.diagnostic_reporter = reporter
        ptq.quant_model = SimpleNamespace(
            quant_config=SimpleNamespace(quant_analyse=True, error_report_path=None),
            act_scales_dict={},
            weight_scales_dict={},
            weight_scales_dict_2={},
            get_save_func=lambda: _CollectiveSaveFunc,
        )

        raised = False
        try:
            ptq.save(bad_save_path)
        except OSError:
            raised = True
        assert raised, f"Rank {rank} did not raise symmetric OSError on export failure"
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_two_rank_gloo_ptq_export_failure_unwinds_symmetrically(tmp_path):
    store_path = str(tmp_path / "gloo_err_store")
    # Point save_path at an existing regular file so Rank-0 export raises OSError.
    blocking_file = tmp_path / "not_a_directory"
    blocking_file.write_text("blocker", encoding="utf-8")
    _spawn_two_ranks(_gloo_worker_export_failure, store_path, str(blocking_file), timeout=30)
