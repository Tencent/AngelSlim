# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""MXFP4 weight-only RTN for in-memory expert projection diagnostics."""

from . import round_e2m1


def round_experts(weights):
    """Round [experts, rows, width] in place with independent 32-value E8M0 scales."""
    import torch

    if weights.shape[-1] % 32:
        raise ValueError("MXFP4 requires input width divisible by 32")
    # Bound temporary FP32 storage even for gate/up views of a fused expert matrix.
    rows = max(1, 2**21 // (weights.shape[0] * weights.shape[-1]))
    for part in weights.split(rows, dim=1):
        blocks = part.float().reshape(-1, 32)
        peak = blocks.abs().amax(dim=-1, keepdim=True)
        scale = torch.exp2(torch.ceil(torch.log2((peak / 6).clamp_min(1e-30))))
        part.copy_((round_e2m1(blocks / scale) * scale).reshape_as(part))
