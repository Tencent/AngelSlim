# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in vLLM worker for compressed-tensors expert emulation.

Only the selected worker imports this CUDA integration. Its model-local config
delegates other MoE schemes and all linear layers to the original vLLM loader.
"""

from copy import copy, deepcopy

from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
    Nvfp4QuantizationEmulationTritonExperts,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a4_nvfp4 import (  # noqa: E501
    CompressedTensorsW4A4Nvfp4MoEMethod,
)
from vllm.v1.worker.gpu_worker import Worker

from . import mxfp8, nvfp4

NVFP4_EXPERTS = {cls.autoquant_scale: cls for cls in nvfp4.expert_classes()}


class EmulationConfig(CompressedTensorsConfig):
    expert_scales: dict[str, str]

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
            scale = self.expert_scales.get("MXFP8")
            if scale not in ("none", "block"):
                raise ValueError(f"{prefix}: missing or invalid MXFP8 activation policy")
            if scale == "block" and not self._is_mxfp8(scheme.get("input_activations")):
                raise ValueError(f"{prefix}: MXFP8 emulation requires MXFP8 activation metadata")
            method_cls = mxfp8.expert_method_cls()
            return method_cls(moe, scale == "none")
        scale = self.expert_scales.get("NVFP4")
        if scale not in NVFP4_EXPERTS:
            raise ValueError(f"{prefix}: missing or invalid NVFP4 activation policy")
        if not self._is_nvfp4_format(scheme.get("input_activations")):
            raise ValueError(f"{prefix}: W4A4 emulation needs NVFP4 input scales")
        # Validate the underlying unclamped GEMMs with the installed selector.
        # The layer, weight loader and running experts retain the original limit.
        gemm = copy(moe)
        gemm.moe_backend = "emulation"
        gemm.swiglu_limit = None
        method = CompressedTensorsW4A4Nvfp4MoEMethod(gemm, prefix)
        if method.experts_cls is not Nvfp4QuantizationEmulationTritonExperts:
            raise ValueError("vLLM returned an incompatible NVFP4 emulation implementation")
        method.moe = moe
        method.experts_cls = NVFP4_EXPERTS[scale]
        return method


class EmulationWorker(Worker):
    """Pass per-format policies through vLLM's serialized config, including spawned TP ranks."""

    def load_model(self, *args, **kwargs):
        original = self.vllm_config.quant_config
        if not isinstance(original, CompressedTensorsConfig) or not original.config:
            raise ValueError("expert emulation requires the compressed-tensors vLLM loader")
        scales = self.vllm_config.additional_config.get("autoquant_experts")
        if not isinstance(scales, dict) or not scales:
            raise ValueError("missing expert emulation policy")
        config = EmulationConfig.from_config(deepcopy(original.config))
        config.expert_scales = scales
        self.vllm_config.quant_config = config
        return super().load_model(*args, **kwargs)
