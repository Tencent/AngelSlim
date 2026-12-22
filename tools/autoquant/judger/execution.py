# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Describe *loaded* vLLM kernels, not the backend requested on the command line.

The rank probe deliberately uses only Python attributes on an already loaded model.
Readers and the CPU test suite do not need to import vLLM or torch.
"""

from __future__ import annotations

import os
import re
from collections import Counter

if __package__:
    from .artifacts import digest
else:
    from artifacts import digest

UNQUANTIZED = {"BF16", "FP16", "FP32"}


def determinism():
    settings = {
        "bitwise": os.environ.get("VLLM_BITWISE"),
        "batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT"),
        "precision_mode": os.environ.get("VLLM_PRECISION_MODE"),
        "tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    # Runner selection can change prefill numerics even with identical seeds
    # and attention backends. Keep default-runner cache keys backward compatible.
    if "VLLM_USE_V2_MODEL_RUNNER" in os.environ:
        settings["v2_model_runner"] = os.environ["VLLM_USE_V2_MODEL_RUNNER"]
    if "VLLM_ENABLE_V1_MULTIPROCESSING" in os.environ:
        settings["engine_multiprocessing"] = os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"]
    return settings


def _class(obj):
    return obj.__name__ if isinstance(obj, type) else type(obj).__name__


def _backend(method):
    for attr in ("nvfp4_backend", "fp8_backend", "wna16_backend", "unquantized_backend"):
        value = getattr(method, attr, None)
        if value is not None:
            return str(getattr(value, "name", value)).upper()
    return ""


def describe(layer, *, linear_qdq=False):
    """Return (kind, format, implementation, backend, kernel, precision, scale) or None."""
    method = getattr(layer, "quant_method", None)
    scheme = getattr(layer, "scheme", None) or method
    if scheme is None:
        return None
    impl = _class(scheme)
    moe = hasattr(method, "moe_kernel") or hasattr(method, "experts_cls")
    if moe:
        kernel = getattr(getattr(method, "moe_kernel", None), "fused_experts", None)
        if kernel is None:
            kernel = getattr(method, "experts_cls", None)
    else:
        kernel = next(
            (
                getattr(scheme, a)
                for a in ("kernel", "linear_kernel", "fp8_linear", "mp_linear_kernel")
                if getattr(scheme, a, None) is not None
            ),
            None,
        )
        if kernel is None and "Linear" not in impl and impl != "CompressedTensorsWNA16":
            return None  # embeddings, attention caches, etc.
    name = _class(kernel) if kernel is not None else impl
    if impl == "CompressedTensorsWNA16" and kernel is None:
        if not getattr(scheme, "use_batch_invariant", False):
            raise ValueError("no WNA16 linear kernel on loaded layer")
        # Newer vLLM unpacks weights and uses a high-precision matmul here.
        name = "DequantizeBatchInvariantMatmul"
    backend = _backend(method) or name
    desc = (impl + " " + name).lower()
    scale = "none"
    if "unquantized" in impl.lower() or any(
        cls.__name__ == "UnquantizedLinearMethod" for cls in type(scheme).__mro__
    ):
        # A model-specific GEMM or FP32 accumulator can subclass the unquantized
        # method. Retain its concrete implementation in the layout fingerprint.
        dtype = str(getattr(getattr(layer, "weight", None), "dtype", "torch.bfloat16"))
        fmt, precision = {
            "torch.bfloat16": ("BF16", "W16A16"),
            "torch.float16": ("FP16", "W16A16"),
            "torch.float32": ("FP32", "W32A32"),
        }.get(dtype, ("unknown", "unknown"))
    elif "nvfp4" in desc or impl == "CompressedTensorsW4A4Fp4" or hasattr(method, "nvfp4_backend"):
        fmt = "NVFP4"
        if (
            getattr(scheme, "use_a16", False)
            or "marlin" in desc
            or "MARLIN" in backend
            or "W4A16" in backend
            or "w4a16" in desc
        ):
            precision = "W4A16"
        elif "EMULATION" in backend or "emulation" in desc:
            if getattr(kernel, "autoquant_ran", True) is False:
                raise ValueError("NVFP4 emulation was configured but never executed")
            scale = getattr(kernel, "autoquant_scale", "static")
            precision = "W4A16" if scale == "none" else "W4A4"
        elif "w4a4" in desc or "nvfp4" in name.lower():
            precision = "W4A4"
            scale = "per_token" if getattr(scheme, "per_token_activation", False) else "static"
        else:
            precision = "unknown"
    elif "mxfp8" in desc:
        fmt = "MXFP8"
        weight_only = "emulation" in desc or "marlin" in desc or "w8a16" in desc
        if moe and hasattr(kernel, "autoquant_scale"):
            if not getattr(kernel, "autoquant_ran", False):
                raise ValueError("MXFP8 expert emulation did not execute both GEMMs")
            weight_only = kernel.autoquant_scale == "none"
        precision = "W8A16" if weight_only and not linear_qdq else "W8A8"
        scale = "block" if precision == "W8A8" else "none"
    elif "w4a8fp8" in desc:
        fmt, precision, scale = "INT4", "W4A8", "per_token_fp8"
    elif "fp8" in desc:
        fmt = "FP8"
        precision = "W8A16" if "marlin" in desc or "w8a16" in desc else "W8A8"
        if precision == "W8A8":
            scale = "static" if getattr(scheme, "is_static_input_scheme", False) else "dynamic"
    elif "gptq" in desc or "awq" in desc or "wna16" in desc:
        cfg = getattr(scheme, "quant_config", None)
        bits = getattr(scheme, "num_bits", None) or getattr(cfg, "weight_bits", None)
        if impl == "CompressedTensorsWNA16":
            # Some upstream releases keep a ScalarType instead of num_bits.
            # WNA16 may be 4 or 8 bits. Never infer INT4 from the class name.
            scalar = getattr(scheme, "quant_type", None)
            actual = getattr(scalar, "size_bits", None)
            if actual is not None:
                if actual not in range(2, 9) or (bits is not None and bits != actual):
                    raise ValueError("inconsistent WNA16 weight precision")
                bits = actual
            pack = getattr(scheme, "pack_factor", None)
            if bits and pack is not None and pack * bits != 32:
                raise ValueError("WNA16 precision disagrees with the packed int32 layout")
        fmt = f"INT{bits}" if bits else "unknown"
        precision = f"W{bits}A16" if bits else "unknown"
        # Marlin can override an ostensibly WNA16 scheme with an 8-bit input.
        dtype = str(getattr(getattr(kernel, "config", None), "act_type", ""))
        if bits and dtype in ("torch.int8", "torch.float8_e4m3fn"):
            precision = f"W{bits}A8"
            scale = "per_token_int8" if dtype == "torch.int8" else "per_token_fp8"
    elif match := re.search(r"w(\d+)a(\d+)", desc):
        fmt = f"INT{match[1]}" if "int" in desc else impl
        precision = match[0].upper()
    else:
        fmt, precision = impl, "unknown"
    return ("moe" if moe else "linear", fmt, impl, backend, name, precision, scale)


FIELDS = ("kind", "format", "method", "backend", "kernel", "precision", "activation_scale")


def rank_profile(model, qdq_layers):
    bound = {}
    clamps = {}
    for name, layer in model.named_modules():
        row = describe(layer, linear_qdq=id(layer) in qdq_layers)
        if row is not None:
            bound[name] = row
            if row[0] == "moe":
                kernel = getattr(layer.quant_method, "moe_kernel", None)
                experts = getattr(kernel, "fused_experts", None)
                limit = getattr(experts, "autoquant_swiglu_limit", None)
                if limit is not None:
                    clamps[name] = limit
    counts = Counter(bound.values())
    return {
        "layout": digest(bound),
        "layers": [dict(zip(FIELDS, key), count=counts[key]) for key in sorted(counts)],
        "determinism": determinism(),
        **({"swiglu_limits": clamps} if clamps else {}),
    }


def capture(llm, tp, *, quantized):
    workers = llm.collective_rpc("autoquant_execution_profile")
    if not workers or len(workers) != tp:
        raise ValueError(f"missing worker kernel evidence (expected {tp} TP ranks)")
    for rank, worker in enumerate(workers):
        if not worker["layers"]:
            raise ValueError(f"could not identify any linear or MoE kernel on rank {rank}")
        if quantized and not any(row["format"] not in UNQUANTIZED for row in worker["layers"]):
            raise ValueError(
                f"quantized checkpoint loaded without quantized kernels on rank {rank}"
            )
    actual = {"engine": "vllm", "workers": workers}
    validate(actual)
    return actual


def validate(execution):
    """Old, empty and unresolved evidence must not silently qualify a candidate."""
    if (
        not isinstance(execution, dict)
        or execution.get("engine") != "vllm"
        or not isinstance(execution.get("workers"), list)
        or not execution["workers"]
    ):
        raise ValueError("missing actual vLLM kernel evidence; recompute KL and benchmark")
    for worker in execution["workers"]:
        if (
            not isinstance(worker, dict)
            or not worker.get("layout")
            or not isinstance(worker.get("layers"), list)
            or not worker["layers"]
            or not isinstance(worker.get("determinism"), dict)
            or not determinism().keys() <= worker["determinism"].keys()
        ):
            raise ValueError("incomplete worker kernel evidence")
        for row in worker["layers"]:
            if not isinstance(row, dict) or type(row.get("count")) is not int or row["count"] <= 0:
                raise ValueError("missing or invalid layer count")
            if any(row.get(field) in (None, "", "unknown") for field in FIELDS):
                raise ValueError(f"unresolved kernel or precision: {row.get('method')}")


def require_same(left, right, label):
    validate(left)
    validate(right)
    if left != right:
        raise ValueError(f"{label}: different actual kernels, activation precision or determinism")


def check_control(control, *, reference_id, model_id, protocol, actual):
    """Apply the same BF16 prerequisites when scoring and when promoting."""
    if not control or not reference_id or control.get("reference_id") != reference_id:
        raise ValueError("missing or stale BF16 self-check; run score --bf16 on the reference")
    if control.get("model_id") != model_id or not protocol or control.get("protocol") != protocol:
        raise ValueError("missing or stale BF16 protocol; rebuild reference and control")
    mean = control.get("mean") or {}
    if mean.get("fkl") != 0 or mean.get("top1_flip") != 0:
        raise ValueError("missing or nonzero BF16 control")
    require_same(control.get("execution"), actual, "BF16 control")


def describe_run(execution):
    try:
        validate(execution)
    except (ValueError, KeyError, TypeError):
        return "unverified"
    return (
        ", ".join(
            sorted(
                {
                    f"{row['kind']} {row['format']} {row['backend']} {row['precision']} "
                    f"({row['activation_scale']})"
                    for rank in execution["workers"]
                    for row in rank["layers"]
                    if row["format"] not in UNQUANTIZED
                }
            )
        )
        or "unquantized"
    )


def check_candidates(results, *, ablation=False):
    """Compare like schemes across candidates, allowing intentional layer/format changes."""
    seen = {}
    for item in results:
        if item.get("bf16_control") and not ablation:
            continue
        actual = item.get("execution")
        validate(actual)
        if seen.setdefault("tp", len(actual["workers"])) != len(actual["workers"]):
            raise ValueError("incomparable KL runs: different numbers of TP workers")
        signatures = {}
        for rank, worker in enumerate(actual["workers"]):
            if seen.setdefault(rank, worker["determinism"]) != worker["determinism"]:
                raise ValueError("incomparable KL runs: worker determinism changed")
            if ablation:
                # Only simulated rounding may differ. A different actual backend
                # (including the BF16 portions of a mixed model) is not a control.
                physical = Counter()
                for row in worker["layers"]:
                    kernel = row["kernel"]
                    if row["kind"] == "moe" and row["backend"] == "EMULATION":
                        kernel = "emulation"
                    physical[row["kind"], row["format"], row["backend"], kernel] += row["count"]
                key = ("ablation", rank)
                metadata = {
                    k: v for k, v in worker.items() if k not in ("layout", "layers", "ablation")
                }
                layout = (physical, metadata)
                if seen.setdefault(key, layout) != layout:
                    raise ValueError("incomparable ablation: different actual kernels or clamps")
                continue
            for row in worker["layers"]:
                if row["format"] in UNQUANTIZED:
                    continue
                key = (rank, row["kind"], row["format"])
                identity = (
                    row["backend"],
                    row["kernel"],
                    row["precision"],
                    row["activation_scale"],
                )
                signatures.setdefault(key, set()).add(identity)
        for key, identity in signatures.items():
            if seen.setdefault(key, identity) != identity:
                raise ValueError(f"incomparable KL runs: effective kernels differ for {key}")
