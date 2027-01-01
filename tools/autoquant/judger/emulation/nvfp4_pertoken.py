# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 activation QDQ with a separate outer scale for each input row."""

from functools import cache

from . import round_e2m1


@cache
def _row_kernel():
    """Load Triton only for CUDA tensors and reuse vLLM's exact rounding instructions."""
    from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
        _nvfp4_quant_dequant_kernel,
    )
    from vllm.triton_utils import tl, triton

    @triton.jit
    def _qdq_rows(x, out, scales, width: tl.constexpr, tile: tl.constexpr):
        _nvfp4_quant_dequant_kernel(
            x, out, scales + tl.program_id(0), width, width // 16, 16, 1.0 / 6.0, tile
        )

    return _qdq_rows


def per_token_nvfp4(x):
    """One global scale per token (or routed token/expert pair), E4M3 scales per 16 values."""
    import torch

    if x.ndim != 2 or x.shape[-1] % 16:
        raise ValueError("NVFP4 requires a matrix with width divisible by 16")
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    if not x.numel():
        return output
    width = x.shape[-1]
    step = max(1, 2**21 // width)
    if x.is_cuda:
        from vllm.triton_utils import triton

        kernel = _row_kernel()
        tile = min(64, triton.next_power_of_2(width // 16))
        for start in range(0, len(x), step):
            rows = x[start : start + step]
            scales = 2688.0 / rows.abs().amax(dim=1).float().clamp_min(1e-30)
            kernel[(len(rows), triton.cdiv(width // 16, tile))](
                rows.contiguous(), output[start : start + step], scales, width, tile
            )
        return output

    # Portable CPU reference. GPU execution delegates rounding to vLLM.
    for start in range(0, len(x), step):
        rows = x[start : start + step]
        blocks = rows.float().reshape(len(rows), -1, 16)
        peak = blocks.abs().amax(-1, keepdim=True)
        global_scale = (448 * 6) / peak.amax(1, keepdim=True).clamp_min(1e-30)
        scale = (global_scale * (peak * (1 / 6))).clamp_max(448).to(torch.float8_e4m3fn).float()
        y = blocks * torch.where(scale != 0, global_scale / scale, 0.0)
        q = round_e2m1(y)
        output[start : start + step].copy_((q * (scale / global_scale)).reshape_as(rows))
    return output
