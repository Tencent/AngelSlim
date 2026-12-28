# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect loaded kernels and compare observed execution across candidates or ablations."""

import re
from collections import Counter

from evaluation.data_utils import digest
from evaluation.vllm_options import determinism

from .emulation import MXFP4_A8, expert_scales

UNQUANTIZED = {"BF16", "FP16", "FP32"}
PROJECTION_PROBES = {"routed_expert_mxfp8", "moe_ablate_proj", "moe_mxfp4_proj"}


def _class(obj):
    return obj.__name__ if isinstance(obj, type) else type(obj).__name__


def _backend(method):
    for attr in ("nvfp4_backend", "fp8_backend", "wna16_backend", "unquantized_backend"):
        value = getattr(method, attr, None)
        if value is not None:
            return str(getattr(value, "name", value)).upper()
    return ""


def _mx_linear_precision(kernel, bits):
    """Use the selected kernel's activation key, including device-dependent fallback."""
    resolve = getattr(kernel, "executed_activation_key", None)
    config = getattr(kernel, "config", None)
    if not callable(resolve) or not hasattr(config, "activation_quant_key"):
        return "unknown", "unknown"
    key = resolve(config.activation_quant_key)
    if key is None:
        return f"W{bits}A16", "none"
    if not key.scale.static and key.scale2 is None:
        shape, dtype = key.scale.group_shape, str(key.scale.dtype)
        if shape == (1, 32) and dtype == "torch.uint8" and str(key.dtype) == "torch.uint8":
            return f"W{bits}A4", "block"
        if str(key.dtype).startswith("torch.float8_e4m3"):
            scale = {
                ((1, 32), "torch.uint8"): "block",
                ((1, 32), "torch.float32"): "block_fp32",
                ((1, -1), "torch.float32"): "per_token_fp8",
            }.get((shape, dtype), "unknown")
            return f"W{bits}A8", scale
    return "unknown", "unknown"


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
    elif not moe and ("mxfp4" in desc or "mxfp8" in desc):
        bits = 4 if "mxfp4" in desc else 8
        fmt = f"MXFP{bits}"
        if linear_qdq and (bits == 8 or impl == MXFP4_A8):
            precision, scale = f"W{bits}A8", "block"
        else:
            precision, scale = _mx_linear_precision(kernel, bits)
    elif "mxfp8" in desc:
        fmt = "MXFP8"
        weight_only = "emulation" in desc or "marlin" in desc or "w8a16" in desc
        if hasattr(kernel, "autoquant_scale"):
            if not getattr(kernel, "autoquant_ran", False):
                raise ValueError("MXFP8 expert emulation did not execute both GEMMs")
            weight_only = kernel.autoquant_scale == "none"
        precision = "W8A16" if weight_only else "W8A8"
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
    workers = llm.collective_rpc("evaluation_kernel_profile")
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


def is_diagnostic(result):
    """A worker probe must not become eligible if a summary flag was dropped."""
    kernels = result.get("kernels")
    actual = result.get("execution")
    workers = actual.get("workers") if isinstance(actual, dict) else None
    return bool(
        result.get("diagnostic_only")
        or result.get("ablation")
        or (isinstance(kernels, dict) and kernels.get("moe_weight_only"))
        or (
            isinstance(workers, list)
            and any(isinstance(w, dict) and w.get("ablation") for w in workers)
        )
    )


def _contrast_axis(results):
    axes = set()
    requested = [r.get("kernels") or {} for r in results]
    for item in results:
        modes = item.get("ablation") or {}
        if not isinstance(modes, dict) or len(modes) > 1:
            raise ValueError("expected one runtime ablation per result")
        axes.update(modes)
    if len({r.get("mxfp8_linear_qdq", False) for r in requested}) > 1:
        axes.add("linear_act")
    if len({r.get("moe_weight_only") for r in requested}) > 1:
        axes.add("moe_weight_only")
    backends = {r.get("moe_backend", "auto") for r in requested}
    if len(backends) > 1:
        if backends != {"emulation", "emulation_pertoken"}:
            raise ValueError("incomparable ablation: different requested MoE backends")
        axes.add("moe_scale")
    if len({r.get("linear_backend", "auto") for r in requested}) != 1:
        raise ValueError("incomparable ablation: different requested Linear backends")
    if len(axes) != 1 or not axes <= PROJECTION_PROBES | {
        "linear_act",
        "moe_weight_only",
        "moe_scale",
    }:
        raise ValueError("compare exactly one runtime QDQ axis at a time")
    return axes.pop()


def _mx_linear_input(row):
    return row["kind"] == "linear" and (row["format"] == "MXFP8" or row["method"] == MXFP4_A8)


def _ablation_signature(worker, axis):
    """Only the selected emulated rounding operation may change."""
    physical = Counter()
    for row in worker["layers"]:
        kernel, precision, scale = row["kernel"], row["precision"], row["activation_scale"]
        if (
            axis in ("moe_weight_only", "moe_scale")
            and row["kind"] == "moe"
            and row["backend"] == "EMULATION"
        ):
            kernel = "emulation"
            scale = None
            if axis == "moe_weight_only":
                precision = None
        elif axis == "linear_act" and _mx_linear_input(row) and "emulation" in kernel.lower():
            precision = scale = None
        key = row["kind"], row["format"], row["method"], row["backend"], kernel, precision, scale
        physical[key] += row["count"]
    metadata = {k: v for k, v in worker.items() if k not in ("layout", "layers", "ablation")}
    if axis in PROJECTION_PROBES:
        metadata["layout"] = worker["layout"]
    return physical, metadata


def check_expert_scales(worker, expected):
    """Verify all requested formats on this rank, including mixed and weight-only controls."""
    for fmt, scale in expected.items():
        bits = {"NVFP4": 4, "MXFP8": 8}[fmt]
        precision = f"W{bits}A{16 if scale == 'none' else bits}"
        layers = [r for r in worker["layers"] if r["kind"] == "moe" and r["format"] == fmt]
        if not layers or any(
            (r["backend"], r["precision"], r["activation_scale"])
            != ("EMULATION", precision, scale)
            for r in layers
        ):
            raise ValueError(f"{fmt} {scale} emulation was not active on every rank")


def _check_rounding(item, worker, axis):
    kernels = item.get("kernels") or {}
    if axis == "linear_act":
        enabled = kernels.get("mxfp8_linear_qdq", False)
        precision = (
            {"MXFP4": "W4A8", "MXFP8": "W8A8"} if enabled else {"MXFP4": "W4A16", "MXFP8": "W8A16"}
        )
        linears = [row for row in worker["layers"] if _mx_linear_input(row)]
        if not linears or any(
            "emulation" not in row["kernel"].lower()
            or row["precision"] != precision.get(row["format"])
            or row["activation_scale"] != ("block" if enabled else "none")
            for row in linears
        ):
            raise ValueError("Linear ablation did not execute the requested rounding")
    if axis in ("moe_weight_only", "moe_scale"):
        formats = {
            row["format"]
            for row in worker["layers"]
            if row["kind"] == "moe" and row["backend"] == "EMULATION"
        }
        if not formats:
            raise ValueError("no matching emulated experts for this control")
        expected = expert_scales(
            formats, kernels.get("moe_backend"), kernels.get("moe_weight_only")
        )
        check_expert_scales(worker, expected)


def check_candidates(results, *, ablation=False):
    """Compare like schemes across candidates, allowing intentional layer/format changes."""
    seen = {}
    axis = _contrast_axis(results) if ablation else None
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
                _check_rounding(item, worker, axis)
                key = ("ablation", rank)
                layout = _ablation_signature(worker, axis)
                if seen.setdefault(key, layout) != layout:
                    raise ValueError("incomparable ablation: different actual kernels or clamps")
                probe = worker.get("ablation")
                modes = item.get("ablation") or {}
                if probe or (modes and axis in PROJECTION_PROBES):
                    if not probe or not modes or probe.get("modes") != modes:
                        raise ValueError("missing or mismatched worker ablation evidence")
                    target = (probe.get("modules"), probe.get("layout"), probe.get("algorithm"))
                    if not all(target) or seen.setdefault(("probe", rank), target) != target:
                        raise ValueError("different or incomplete ablation targets or algorithm")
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
    return axis
