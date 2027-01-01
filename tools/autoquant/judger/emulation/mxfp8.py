# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""MXFP8 block rounding for linears and both inputs of a gated MoE."""

from functools import cache

from . import MXFP4_A8, clamped_swiglu


def mxfp8_qdq(x):
    """Round 32-wide E4M3 blocks with E8M0 scales. Keep the downstream GEMM dtype."""
    import torch

    if x.ndim < 1 or x.shape[-1] % 32 or not x.is_floating_point():
        raise ValueError("MXFP8 requires floating inputs with width divisible by 32")
    if not x.numel():
        return x
    flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
    if flat.is_cuda:
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
            mxfp8_e4m3_quantize,
        )

        values, scales = mxfp8_e4m3_quantize(flat)
        out = dequant_mxfp8_to_bf16(values, scales)
    else:
        blocks = flat.float().reshape(-1, 32)
        amax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
        scale = torch.exp2(torch.ceil(torch.log2(amax / 448)).clamp(-127, 127))
        out = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).bfloat16()
    return out.reshape_as(x).to(x.dtype)


def install_linear_hooks(model, seen):
    """Round inputs only on vLLM's weight-emulating linear kernels."""
    from vllm.model_executor.kernels.linear.mxfp8.emulation import (
        EmulationMxfp8LinearKernel,
    )

    def pre_hook(layer, inputs):
        x = inputs[0]
        if not x.numel():
            return
        out = mxfp8_qdq(x)
        seen.add(id(layer))
        return (out, *inputs[1:])

    count = 0
    for layer in model.modules():
        scheme = getattr(layer, "scheme", None)
        kernel = getattr(scheme, "kernel", None)
        if type(scheme).__name__ == MXFP4_A8:
            if (
                type(kernel).__name__ != "EmulationMxfp4LinearKernel"
                or kernel.config.activation_quant_key is not None
            ):
                raise ValueError("MXFP8 input QDQ requires weight-only MXFP4 emulation")
        elif not isinstance(kernel, EmulationMxfp8LinearKernel):
            continue
        layer.register_forward_pre_hook(pre_hook)
        count += 1
    return count


@cache
def expert_method_cls():
    """Load the optional vLLM expert API only when a packed MXFP8 group needs it."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts.mxfp8_emulation_moe import (
        Mxfp8EmulationTritonExperts,
    )
    from vllm.model_executor.layers.fused_moe.oracle.fp8 import Fp8MoeBackend
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe import (  # noqa: E501
        CompressedTensorsMoEMethod,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_mxfp8 import (  # noqa: E501
        CompressedTensorsW8A8Mxfp8MoEMethod,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        MXFP8_BLOCK_SIZE,
    )

    class BlockExperts(Mxfp8EmulationTritonExperts):
        """Retain vLLM weight handling, routing, activation and reduction."""

        autoquant_scale = "block"
        autoquant_ran = False

        def apply(self, output, hidden_states, *args, **kwargs):
            if self.autoquant_scale == "block":
                hidden_states = mxfp8_qdq(hidden_states)
            return super().apply(output, hidden_states, *args, **kwargs)

        def activation(self, activation, output, input, **kwargs):
            limit = self.moe_config.swiglu_limit
            if limit is not None and activation == MoEActivation.SILU:
                output.copy_(clamped_swiglu(input, limit))
                self.autoquant_swiglu_limit = limit
            else:
                super().activation(activation, output, input, **kwargs)
            if self.autoquant_scale == "block":
                if compensate := getattr(self, "_angelslim_down_input", None):
                    compensate(output)
                output.copy_(mxfp8_qdq(output))
            self.autoquant_ran = True

    class WeightOnlyExperts(BlockExperts):
        autoquant_scale = "none"

    class Mxfp8EmulatedMethod(CompressedTensorsW8A8Mxfp8MoEMethod):
        def __init__(self, moe, weight_only):
            # The immediate parent selects a native backend before any weights
            # exist. Use its base initialization with an explicit backend.
            CompressedTensorsMoEMethod.__init__(self, moe)
            self.weight_block_size = [1, MXFP8_BLOCK_SIZE]
            self.fp8_backend = Fp8MoeBackend.EMULATION
            self.experts_cls = WeightOnlyExperts if weight_only else BlockExperts

    return Mxfp8EmulatedMethod
