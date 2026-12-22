# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional GPU path: use the installed vLLM scalar-scale QDQ on each row."""

from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    _nvfp4_quant_dequant_kernel,
)
from vllm.triton_utils import tl, triton


@triton.jit
def _qdq_rows(x, out, scales, width: tl.constexpr, tile: tl.constexpr):
    # Reuse the native rounding/division instructions as well as the E4M3 and
    # E2M1 casts. An eager torch divide can change the bin near an FP4 midpoint.
    _nvfp4_quant_dequant_kernel(
        x, out, scales + tl.program_id(0), width, width // 16, 16, 1.0 / 6.0, tile
    )


def quantize_rows(x, out):
    rows, width = x.shape
    scales = 2688.0 / x.abs().amax(dim=1).float().clamp_min(1e-30)
    tile = min(64, triton.next_power_of_2(width // 16))
    _qdq_rows[(rows, triton.cdiv(width // 16, tile))](x.contiguous(), out, scales, width, tile)
