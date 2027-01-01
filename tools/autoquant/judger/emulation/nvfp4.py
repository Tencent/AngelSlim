# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""NVFP4 matrix RTN probes and vLLM expert implementations."""

from dataclasses import replace

from . import clamped_swiglu, round_e2m1
from .nvfp4_pertoken import per_token_nvfp4


def round_experts(weights):
    """One global scale per selected expert matrix, NOT one per output channel."""
    import torch

    # Keep the matrix RTN operation order. Reusing the activation kernel
    # (multiply by reciprocal) moves some values across E2M1 midpoints.
    limit = 2**21
    for batch in weights.split(max(1, limit // weights[0].numel())):
        peak = batch.abs().amax(dim=(1, 2), keepdim=True).float()
        multiplier = 2688.0 / peak.clamp_min(1e-30)
        # Only tile after the global maximum has been computed.
        rows = max(1, limit // (len(batch) * batch.shape[-1]))
        for part in batch.split(rows, dim=1):
            blocks = part.float().reshape(len(batch), -1, 16)
            maximum = blocks.abs().amax(dim=-1, keepdim=True)
            packed = (multiplier * maximum * (1.0 / 6)).clamp_max(448).to(torch.float8_e4m3fn)
            scale = packed.float() / multiplier
            # An empty or underflowed block has zero reconstruction, not NaN.
            codes = round_e2m1(blocks / torch.where(scale == 0, 1.0, scale))
            part.copy_((codes * scale).reshape_as(part))


def expert_classes():
    """Bind vLLM base classes only in a worker, keeping the numerical helpers portable."""
    import torch
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.experts import nvfp4_emulation_moe

    packed_kernel = getattr(nvfp4_emulation_moe, "invoke_fused_moe_nvfp4_emulation_kernel", None)

    class StaticExperts(nvfp4_emulation_moe.Nvfp4QuantizationEmulationTritonExperts):
        """Keep vLLM's own weight handling, GEMMs and checkpoint activation scales."""

        autoquant_scale = "static"
        autoquant_ran = False

        def round_input(self, x):
            return x if self.autoquant_scale == "none" else per_token_nvfp4(x)

        def activation(self, activation, output, input, **kwargs):
            limit = self.moe_config.swiglu_limit
            if limit is None:
                super().activation(activation, output, input, **kwargs)
            else:
                if activation != MoEActivation.SILU:
                    raise ValueError("NVFP4 clamp requires gated SiLU")
                output.copy_(clamped_swiglu(input, limit))
                self.autoquant_swiglu_limit = limit
            self.autoquant_ran = True

    class DecomposedPerTokenExperts(StaticExperts):
        """vLLM 0.24 unpacks the weights, then calls the regular BF16 Triton experts."""

        autoquant_scale = "per_token"

        def __init__(self, moe_config, quant_config):
            if not hasattr(nvfp4_emulation_moe, "dequantize_to_dtype"):
                raise ValueError("unsupported vLLM NVFP4 emulation API")
            super().__init__(moe_config, quant_config)
            if not self.expects_unquantized_inputs or not self.quantization_emulation:
                raise ValueError("NVFP4 emulation did not defer activation quantization")
            # Remove the two static scales on a private copy so neither GEMM applies
            # a second QDQ. Preserve the upstream unpacker's weight alphas and scales.
            cfg = self.quant_config
            self.quant_config = replace(
                cfg,
                _a1=replace(cfg._a1, scale=None, alpha_or_gscale=None),
                _a2=replace(cfg._a2, scale=None, alpha_or_gscale=None),
            )

        @property
        def quant_dtype(self):
            return None

        def apply(self, output, hidden_states, *args, **kwargs):
            return super().apply(output, self.round_input(hidden_states), *args, **kwargs)

        def activation(self, activation, output, input, **kwargs):
            super().activation(activation, output, input, **kwargs)
            if self.autoquant_scale != "none":
                output.copy_(self.round_input(output))

    class PerTokenTritonExperts(StaticExperts):
        """Same GEMMs, routing and reduction, dynamic global scale at both inputs."""

        autoquant_scale = "per_token"

        def apply(
            self,
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        ):
            from vllm.model_executor.layers.fused_moe.fused_moe import (
                try_get_optimal_moe_config,
            )
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
                moe_align_block_size,
            )
            from vllm.model_executor.layers.fused_moe.utils import _resize_cache
            from vllm.triton_utils import tl

            if w1.dtype != torch.uint8 or w2.dtype != torch.uint8 or hidden_states.ndim != 2:
                raise ValueError("expected packed NVFP4 expert matrices and flat token inputs")
            experts, tokens, width, _, topk = self.moe_problem_size(
                hidden_states, w1, w2, topk_ids
            )
            cfg = try_get_optimal_moe_config(
                w1.size(),
                w2.size(),
                topk,
                self.quant_config.config_name(hidden_states.dtype),
                tokens,
                block_shape=None,
            )
            routing = moe_align_block_size(
                topk_ids,
                cfg["BLOCK_SIZE_M"],
                experts if global_num_experts == -1 else global_num_experts,
                expert_map,
            )
            compute = {
                torch.bfloat16: tl.bfloat16,
                torch.float16: tl.float16,
                torch.float32: tl.float32,
            }[hidden_states.dtype]
            gate_up = _resize_cache(workspace2, (tokens, topk, width))
            intermediate = _resize_cache(
                workspace13, (tokens * topk, self.adjust_N_for_activation(width, activation))
            )
            # A13 rows are tokens. Each routed (token, expert) has its own A2 scale.
            packed_kernel(
                self.round_input(hidden_states),
                w1,
                gate_up,
                self.w1_scale_val,
                self.quant_config.a1_gscale,
                self.quant_config.g1_alphas,
                None,
                *routing,
                False,
                topk,
                cfg,
                compute_type=compute,
            )
            self.activation(activation, intermediate, gate_up.view(-1, width))
            # Reuse workspace2 only after the gate/up result has been consumed.
            down = _resize_cache(workspace2, (tokens, topk, hidden_states.size(-1)))
            packed_kernel(
                self.round_input(intermediate),
                w2,
                down,
                self.w2_scale_val,
                self.quant_config.a2_gscale,
                self.quant_config.g2_alphas,
                topk_weights,
                *routing,
                not apply_router_weight_on_input,
                1,
                cfg,
                compute_type=compute,
            )
            self.moe_sum(down, output)

    PerTokenExperts = PerTokenTritonExperts if packed_kernel else DecomposedPerTokenExperts

    class WeightOnlyExperts(PerTokenExperts):
        """Same weight unpack and GEMMs as per-token emulation, no activation rounding."""

        autoquant_scale = "none"

    return StaticExperts, PerTokenExperts, WeightOnlyExperts
