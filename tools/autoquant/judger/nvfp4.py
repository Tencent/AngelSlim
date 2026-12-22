# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in CUDA worker for compressed-tensors expert emulation.

Loaded via worker_cls only. The model-local quantization config delegates BF16,
other MoE schemes and all linear layers to vLLM. No global registry changes,
import hooks, checkpoint edits or source rewriting are needed.
"""

from copy import copy, deepcopy
from dataclasses import replace

import torch
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import nvfp4_emulation_moe
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
    CompressedTensorsW4A4Nvfp4MoEMethod,
)
from vllm.v1.worker.gpu_worker import Worker

from .emulation import clamped_swiglu, per_token_nvfp4

Nvfp4QuantizationEmulationTritonExperts = (
    nvfp4_emulation_moe.Nvfp4QuantizationEmulationTritonExperts
)
_packed_kernel = getattr(nvfp4_emulation_moe, "invoke_fused_moe_nvfp4_emulation_kernel", None)


class StaticExperts(Nvfp4QuantizationEmulationTritonExperts):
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
        # Triton takes already rounded BF16 activations here. Remove both static
        # scales on a private copy so neither GEMM applies a second QDQ. Keep the
        # weight alphas and block scales used by the upstream unpacker untouched.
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
        experts, tokens, width, _, topk = self.moe_problem_size(hidden_states, w1, w2, topk_ids)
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
        # A13 rows are tokens. After routing, every (token, expert) has its own A2 scale.
        _packed_kernel(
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
        _packed_kernel(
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


PerTokenExperts = PerTokenTritonExperts if _packed_kernel else DecomposedPerTokenExperts


class WeightOnlyExperts(PerTokenExperts):
    """Same weight unpack and GEMMs as per-token emulation, no activation rounding."""

    autoquant_scale = "none"


class EmulationConfig(CompressedTensorsConfig):
    experts_cls = StaticExperts
    mx_weight_only = False

    def get_quant_method(self, layer, prefix):
        if not isinstance(layer, RoutedExperts):
            return super().get_quant_method(layer, prefix)
        self._add_fused_moe_to_target_scheme_map()
        schemes = [
            self.get_scheme_dict(layer, f"{prefix}.0.{proj}_proj")
            for proj in ("gate", "up", "down")
        ]
        scheme = schemes[0]
        if not scheme:
            return super().get_quant_method(layer, prefix)
        mx = self._is_mxfp8(scheme.get("weights"))
        if not mx and not self._is_nvfp4_format(scheme.get("weights")):
            return super().get_quant_method(layer, prefix)
        if not all(item == scheme for item in schemes):
            raise ValueError(f"{prefix}: incomplete or mixed expert group")
        moe = layer.moe_config
        if moe.moe_parallel_config.use_ep:
            raise ValueError(f"{prefix}: emulation worker does not support expert parallelism")
        if moe.swiglu_limit is not None and (
            moe.activation != MoEActivation.SILU
            or moe.swiglu_alpha not in (None, 1.0)
            or moe.swiglu_beta not in (None, 0.0)
        ):
            raise ValueError(f"{prefix}: unsupported clamped activation")
        if mx:
            from .mxfp8_moe import Mxfp8EmulatedMethod

            if not self.mx_weight_only and not self._is_mxfp8(scheme.get("input_activations")):
                raise ValueError(f"{prefix}: MXFP8 emulation requires MXFP8 activation metadata")
            return Mxfp8EmulatedMethod(moe, self.mx_weight_only)
        if not self._is_nvfp4_format(scheme.get("input_activations")):
            raise ValueError(f"{prefix}: W4A4 emulation needs NVFP4 input scales")
        # Ask the installed selector to validate the underlying *unclamped* GEMMs.
        # The custom activation above owns the clamp. The layer, weight loader
        # and running experts must all retain the original limit.
        gemm = copy(moe)
        gemm.moe_backend = "emulation"
        gemm.swiglu_limit = None
        method = CompressedTensorsW4A4Nvfp4MoEMethod(gemm, prefix)
        if method.experts_cls is not Nvfp4QuantizationEmulationTritonExperts:
            raise ValueError("vLLM returned an incompatible NVFP4 emulation implementation")
        method.moe = moe
        method.experts_cls = self.experts_cls
        return method


class StaticWorker(Worker):
    autoquant_experts = StaticExperts
    mx_weight_only = False

    def load_model(self, *args, **kwargs):
        original = self.vllm_config.quant_config
        if not isinstance(original, CompressedTensorsConfig) or not original.config:
            raise ValueError("expert emulation requires the compressed-tensors vLLM loader")
        config = EmulationConfig.from_config(deepcopy(original.config))
        config.experts_cls = self.autoquant_experts
        config.mx_weight_only = self.mx_weight_only
        self.vllm_config.quant_config = config
        return super().load_model(*args, **kwargs)


class PerTokenWorker(StaticWorker):
    autoquant_experts = PerTokenExperts


class PackedWeightWorker(StaticWorker):
    autoquant_experts = WeightOnlyExperts


class StaticMXWeightWorker(StaticWorker):
    mx_weight_only = True


class PerTokenMXWeightWorker(PerTokenWorker):
    mx_weight_only = True


class WeightOnlyWorker(PackedWeightWorker):
    mx_weight_only = True
