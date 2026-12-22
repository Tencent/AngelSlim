# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared worker instrumentation and independently testable activation math."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

# Preserve the worker_extension_cls import path recorded in existing protocols.
if __package__:
    from .worker import LinearQDQWorker  # noqa: F401
else:
    from worker import LinearQDQWorker  # noqa: F401


def add_expert_probe(parser):
    parser.add_argument("--expert-emulation", action="store_true", help="check worker imports")
    parser.add_argument(
        "--nvfp4-emulation", dest="expert_emulation", action="store_true", help=argparse.SUPPRESS
    )


def probe_expert_worker():
    from .nvfp4 import PerTokenWorker

    return PerTokenWorker.autoquant_experts.__name__


def clamped_swiglu(gate_up, limit):
    """SwiGLU clips only the upper gate tail, but both tails of the up projection."""
    import torch.nn.functional as F

    if not math.isfinite(limit) or limit <= 0 or gate_up.shape[-1] % 2:
        raise ValueError("expected a positive SwiGLU limit and paired gate/up projections")
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate.clamp_max(limit)) * up.clamp(-limit, limit)


def per_token_nvfp4(x):
    """Activation QDQ with one global scale per row and E4M3 scales per 16 values.

    No statistics are shared across tokens (or token/expert pairs for down_proj).
    Chunk only the row axis to bound scratch space for long prompts.
    """
    import torch

    if x.ndim != 2 or x.shape[-1] % 16:
        raise ValueError("NVFP4 requires a matrix with width divisible by 16")
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    if not x.numel():
        return output
    step = max(1, 2**21 // x.shape[-1])
    if x.is_cuda:
        from .nvfp4_qdq import quantize_rows

        for start in range(0, len(x), step):
            quantize_rows(x[start : start + step], output[start : start + step])
        return output
    # Portable CPU reference. GPU execution delegates rounding to vLLM.
    for start in range(0, len(x), step):
        rows = x[start : start + step]
        blocks = rows.float().reshape(len(rows), -1, 16)
        peak = blocks.abs().amax(-1, keepdim=True)
        global_scale = (448 * 6) / peak.amax(1, keepdim=True).clamp_min(1e-30)
        scale = (global_scale * (peak * (1 / 6))).clamp_max(448).to(torch.float8_e4m3fn).float()
        y = blocks * torch.where(scale != 0, global_scale / scale, 0.0)
        # E2M1 spacings are 0.5, 1 and 2. torch.round breaks midpoint ties to even.
        y = y.clamp(-6, 6)
        spacing = torch.where(y.abs() < 2, 0.5, torch.where(y.abs() < 4, 1.0, 2.0))
        q = (y / spacing).round() * spacing
        output[start : start + step].copy_((q * (scale / global_scale)).reshape_as(rows))
    return output


def _quantization(model):
    config = json.loads((Path(model) / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config") or config
    return config.get("quantization_config") or text.get("quantization_config") or {}


def is_quantized(model):
    return bool(_quantization(model))


def expert_formats(model):
    q = _quantization(model)
    if q.get("quant_method") != "compressed-tensors":
        return set()
    names = {"nvfp4-pack-quantized": "NVFP4", "mxfp8-quantized": "MXFP8"}
    formats = set()
    for group in q.get("config_groups", {}).values():
        fmt = group.get("format", q.get("format"))
        if fmt in names and any(re.search(r"\bexperts\b", t.lower()) for t in group["targets"]):
            formats.add(names[fmt])
    return formats


# Explicit worker classes keep TP subprocesses independent of import and environment order.
WORKERS = {
    "StaticWorker": ("static", "block"),
    "PerTokenWorker": ("per_token", "block"),
    "PackedWeightWorker": ("none", "block"),
    "StaticMXWeightWorker": ("static", "none"),
    "PerTokenMXWeightWorker": ("per_token", "none"),
    "WeightOnlyWorker": ("none", "none"),
}


def expert_worker(model, backend, weight_only=None):
    """Use a model-local worker only for matching compressed-tensors expert weights."""
    formats = expert_formats(model)
    if not formats:
        if backend == "emulation_pertoken" or weight_only:
            raise ValueError("requested emulation requires compatible routed experts")
        return None
    if weight_only and weight_only != "all" and weight_only.upper() not in formats:
        raise ValueError("requested weight-only expert format not present in this checkpoint")
    nv = "per_token" if backend == "emulation_pertoken" else "static"
    if weight_only in ("nvfp4", "all"):
        nv = "none"
    mx = "none" if weight_only in ("mxfp8", "all") else "block"
    name = next(cls for cls, modes in WORKERS.items() if modes == (nv, mx))
    return f"tools.autoquant.judger.nvfp4.{name}"


def verify_expert_worker(actual, worker, model=None):
    nv, mx = WORKERS[worker.rsplit(".", 1)[-1]]
    expected = {"NVFP4": (nv, 4), "MXFP8": (mx, 8)}
    required = expert_formats(model) if model is not None else {"NVFP4"}
    for rank in actual["workers"]:
        for fmt in required:
            scale, bits = expected[fmt]
            layers = [r for r in rank["layers"] if r["kind"] == "moe" and r["format"] == fmt]
            if not layers or any(
                r["precision"] != f"W{bits}A{16 if scale == 'none' else bits}"
                or r["activation_scale"] != scale
                or r["backend"] != "EMULATION"
                for r in layers
            ):
                raise ValueError(f"{fmt} {scale} emulation was not active on every rank")


def has_mxfp8_linear(model):
    q = _quantization(model)
    for group in q.get("config_groups", {}).values():
        if group.get("format", q.get("format")) == "mxfp8-quantized":
            for target in group["targets"]:
                target = target.replace("\\", "")
                if not any(
                    tag in target for tag in (".experts.", ".mtp_layers.", ".dfly_layers.")
                ):
                    return True
    return False


def install(llm, model):
    counts = llm.collective_rpc("autoquant_install_linear_qdq")
    # A MoE-only ablation legitimately has no MXFP8 linears. An MXFP8
    # checkpoint that matches zero kernels must not get a W8A8 label.
    if not counts or (has_mxfp8_linear(model) and min(counts) == 0):
        raise ValueError("no MXFP8 emulation linear layers found; verify vLLM kernel support")
    print(f"MXFP8 linear activation QDQ: installed per rank {counts}")
    return counts


def verify(llm, counts):
    hits = llm.collective_rpc("autoquant_linear_qdq_hits")
    if hits != counts:
        raise ValueError(f"MXFP8 activation QDQ coverage mismatch: {hits} of {counts}")
