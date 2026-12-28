# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select model-local emulation without importing a CUDA runtime."""

import math
import re
from pathlib import Path

from evaluation.data_utils import read_json

from .worker import LinearQDQWorker

__all__ = ["LinearQDQWorker", "is_quantized", "probe_expert_worker"]

MXFP4_A8 = "CompressedTensorsW4A8Mxfp4"


def probe_expert_worker():
    from .experts import NVFP4_EXPERTS

    return NVFP4_EXPERTS["per_token"].__name__


def round_e2m1(x):
    """Shared FP4 grid, with exact midpoints rounded to the even code."""
    import torch

    y = x.clamp(-6, 6)
    spacing = torch.where(y.abs() < 2, 0.5, torch.where(y.abs() < 4, 1.0, 2.0))
    return (y / spacing).round() * spacing


def clamped_swiglu(gate_up, limit):
    """SwiGLU clips only the upper gate tail, but both tails of the up projection."""
    import torch.nn.functional as F

    if not math.isfinite(limit) or limit <= 0 or gate_up.shape[-1] % 2:
        raise ValueError("expected a positive SwiGLU limit and paired gate/up projections")
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate.clamp_max(limit)) * up.clamp(-limit, limit)


def quantization_config(model):
    config = read_json(Path(model) / "config.json")
    text = config.get("text_config") or config
    return config.get("quantization_config") or text.get("quantization_config") or {}


def is_quantized(model):
    return bool(quantization_config(model))


def expert_formats(model):
    q = quantization_config(model)
    if q.get("quant_method") != "compressed-tensors":
        return set()
    names = {"nvfp4-pack-quantized": "NVFP4", "mxfp8-quantized": "MXFP8"}
    formats = set()
    for group in q.get("config_groups", {}).values():
        fmt = group.get("format", q.get("format"))
        if not any(re.search(r"\bexperts\b", t.lower()) for t in group["targets"]):
            continue
        if fmt == "float-quantized" and group["weights"].get("strategy") == "block":
            formats.add("FP8")
        elif fmt in names:
            formats.add(names[fmt])
    return formats


def expert_scales(formats, backend, weight_only=None):
    """Resolve the same activation policy for worker startup and offline evidence checks."""
    if not formats:
        if backend == "emulation_pertoken" or weight_only:
            raise ValueError("requested emulation requires compatible routed experts")
        return {}
    if weight_only and weight_only != "all" and weight_only.upper() not in formats:
        raise ValueError("requested weight-only expert format not present in this checkpoint")
    scales = {
        "NVFP4": "per_token" if backend == "emulation_pertoken" else "static",
        "MXFP8": "block",
    }
    if not formats <= scales.keys():
        raise ValueError(f"unsupported emulated expert formats: {formats - scales.keys()}")
    return {
        fmt: "none" if weight_only in ("all", fmt.lower()) else scales[fmt]
        for fmt in sorted(formats)
    }


def mxfp4_linears(q):
    """Yield packed linear targets and whether they request MXFP8 input rounding."""
    for group in q.get("config_groups", {}).values():
        if group.get("format", q.get("format")) != "mxfp4-pack-quantized":
            continue
        act = group.get("input_activations")
        for target in group["targets"]:
            if re.search(r"\bexperts\b", target.lower()):
                continue
            if act is not None and not (
                act.get("type") == "float"
                and act.get("num_bits") == 8
                and act.get("group_size") == 32
                and act.get("scale_dtype") == "torch.uint8"
                and act.get("dynamic") is True
            ):
                raise ValueError("MXFP4 linear emulation requires weight-only or MXFP8 inputs")
            yield target, act is not None


def has_mxfp8_linear(model):
    q = quantization_config(model)
    if any(enabled for _, enabled in mxfp4_linears(q)):
        return True
    for group in q.get("config_groups", {}).values():
        if group.get("format", q.get("format")) == "mxfp8-quantized":
            for target in group["targets"]:
                target = target.replace("\\", "")
                if not any(
                    tag in target for tag in (".experts.", ".mtp_layers.", ".dfly_layers.")
                ):
                    return True
    return False


def install_linear_qdq(llm, model):
    counts = llm.collective_rpc("autoquant_install_linear_qdq")
    # A MoE-only ablation legitimately has no MXFP8 linears. An MXFP8
    # checkpoint that matches zero kernels must not get a W8A8 label.
    if not counts or (has_mxfp8_linear(model) and min(counts) == 0):
        raise ValueError("no MXFP8 emulation linear layers found; verify vLLM kernel support")
    print(f"MXFP8 linear activation QDQ: installed per rank {counts}")
