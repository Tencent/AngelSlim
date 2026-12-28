# SPDX-License-Identifier: Apache-2.0
"""Sample or compensate routed GEMM inputs without changing the router or shared branch."""

import re
from collections import defaultdict
from contextvars import ContextVar
from dataclasses import replace

import torch

from .linear_transforms import (
    partition_blocks,
    transform_input,
    validate_blocks,
    validate_clipping,
)
from .smooth.struct import trunk_modules


def is_moe_target(name):
    return bool(re.fullmatch(r"model\.layers\.\d+\.mlp\.experts\.(gate_up_proj|down_proj)", name))


class _RoutedInputs:
    """Wrap one layer's post-routing call and its pre-quantization activation workspace."""

    def __init__(self, name, layer, targets, sampling):
        from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
            TritonExperts,
        )

        self.name = name
        self.method = getattr(layer, "quant_method", None)
        kernel = getattr(self.method, "moe_kernel", None)
        self.experts = getattr(kernel, "fused_experts", None)
        model_config = getattr(getattr(layer, "vllm_config", None), "model_config", None)
        if not getattr(model_config, "enforce_eager", True):
            raise RuntimeError(f"{name}: routed transforms require enforce_eager=True")
        config = getattr(layer, "moe_config", layer)
        if (
            getattr(layer, "use_ep", False)
            or getattr(config, "ep_size", 1) > 1
            or getattr(config, "dp_size", 1) > 1
            or getattr(config, "is_sequence_parallel", False)
            or getattr(config, "tp_shard_with_padding", False)
        ):
            raise RuntimeError(f"{name}: routed transforms require unpadded pure TP, not EP or DP")
        triton = type(self.experts) is TritonExperts
        mxfp8 = False
        if not sampling and not triton and isinstance(self.experts, TritonExperts):
            from vllm.model_executor.layers.fused_moe.experts.mxfp8_emulation_moe import (
                Mxfp8EmulationTritonExperts,
                Mxfp8TritonExpertsBase,
            )

            mxfp8 = isinstance(self.experts, Mxfp8TritonExpertsBase)
            if (
                mxfp8
                and "down_proj" in targets
                and not isinstance(self.experts, Mxfp8EmulationTritonExperts)
            ):
                raise RuntimeError(
                    f"{name}: native MXFP8 fuses activation and down_proj quantization"
                )
        if (
            not (triton or mxfp8)
            or getattr(self.method, "is_monolithic", False)
            or getattr(layer, "apply_router_weight_on_input", False)
            or getattr(config, "is_lora_enabled", False)
            or not callable(getattr(self.method, "apply", None))
            or not callable(getattr(self.experts, "activation", None))
        ):
            raise RuntimeError(
                f"{name}: unsupported routed MoE kernel {type(self.experts).__name__}; "
                "requires eager Triton with a separate activation, output routing and no LoRA"
            )
        if "apply" in vars(self.method) or "activation" in vars(self.experts):
            raise RuntimeError(f"{name}: routed MoE inputs already wrapped")
        self.orig_apply = self.method.apply
        self.orig_activation = self.experts.activation
        self.before_qdq = mxfp8 and getattr(self.experts, "autoquant_scale", None) == "block"
        self.activation_config = None
        if triton and (
            getattr(self.experts, "quant_dtype", None) is not None
            or getattr(self.experts, "weight_quant_dtype", None) is not None
        ):
            if (
                sampling
                or not self.experts.quant_config.use_fp8_w8a8
                or self.experts.block_shape != [128, 128]
            ):
                raise ValueError(f"{name}: expected BF16 sampling or block FP8 Triton experts")
            activation = self.experts.activation_config
            if "down_proj" in targets and activation.clamp_limit is None:
                self.activation_config = activation
        self.call = ContextVar(name)
        self.sampling = sampling
        self.targets = {}
        tp = getattr(config, "tp_size", getattr(layer, "tp_size", None))
        rank = getattr(config, "tp_rank", getattr(layer, "tp_rank", None))
        if tp is None or rank is None or not 0 <= rank < tp:
            raise ValueError(f"{name}: invalid TP rank {rank}/{tp}")
        w1, w2 = layer.w13_weight, layer.w2_weight
        if w1.ndim != 3 or w2.ndim != 3 or w1.shape != (w2.size(0), 2 * w2.size(2), w2.size(1)):
            raise ValueError(f"{name}: expected batched gate/up and down expert weights")
        self.widths = {"gate_up_proj": w1.size(-1), "down_proj": w2.size(-1)}
        for stage, value in targets.items():
            if sampling:
                self.targets[stage] = value
                continue
            blocks, clipping = value
            local = self.widths[stage]
            sharded = stage == "down_proj"
            validate_blocks(blocks, local * tp if sharded else local)
            if sharded:
                blocks = partition_blocks(f"{name}.{stage}", blocks, local, rank, clipping)
            self.targets[stage] = blocks.to(device=w1.device, dtype=torch.float32), clipping

    def install(self):
        self.method.apply = self.apply
        if "down_proj" in self.targets:
            if self.before_qdq:
                self.experts._angelslim_down_input = self.down_input
            else:
                if self.activation_config is not None:
                    # A no-op clamp keeps the activation separate from FP8 quantization.
                    self.experts.activation_config = replace(
                        self.activation_config, clamp_limit=float("inf")
                    )
                self.experts.activation = self.activation

    def remove(self):
        del self.method.apply
        if "down_proj" in self.targets:
            if self.before_qdq:
                del self.experts._angelslim_down_input
            else:
                if self.activation_config is not None:
                    self.experts.activation_config = self.activation_config
                del self.experts.activation

    def _input(self, stage, x, ids, weights=None):
        if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise RuntimeError(f"{self.name}.{stage}: expected unquantized inputs, got {x.dtype}")
        down = stage == "down_proj"
        rows = ids.numel() if down else ids.size(0)
        if x.shape != (rows, self.widths[stage]):
            raise RuntimeError(f"{self.name}.{stage}: unexpected routed input shape {x.shape}")
        target = self.targets[stage]
        if not self.sampling:
            return transform_input(x, *target).contiguous()
        if down:
            target.collect(x[ids.reshape(-1) >= 0])
        else:
            valid = (ids >= 0).any(dim=1)
            if getattr(target, "collect_routes", False):
                if weights is None or weights.shape != ids.shape:
                    raise RuntimeError(f"{self.name}: expected matching [tokens, top_k] routes")
                # Keep slot order, negative sentinels and the router's scaled weights.
                target.collect(x[valid], topk_ids=ids[valid], topk_weights=weights[valid])
            else:
                target.collect(x[valid])
        return x

    def apply(self, layer, x, topk_weights, topk_ids, *args, **kwargs):
        if topk_ids.ndim != 2 or topk_ids.size(0) != x.size(0):
            raise RuntimeError(f"{self.name}: expected [tokens, top_k] expert indices")
        if "gate_up_proj" in self.targets:
            x = self._input("gate_up_proj", x, topk_ids, topk_weights)
        if "down_proj" not in self.targets or not x.numel():
            return self.orig_apply(layer, x, topk_weights, topk_ids, *args, **kwargs)
        token = self.call.set(topk_ids)
        try:
            result = self.orig_apply(layer, x, topk_weights, topk_ids, *args, **kwargs)
            if self.call.get() is not None:
                raise RuntimeError(f"{self.name}: MoE kernel bypassed the down_proj input")
            return result
        finally:
            self.call.reset(token)

    def activation(self, activation, output, *args, **kwargs):
        self.orig_activation(activation, output, *args, **kwargs)
        self.down_input(output)

    def down_input(self, output):
        ids = self.call.get(None)
        if ids is None:
            raise RuntimeError(f"{self.name}: unexpected MoE activation dispatch")
        self.call.set(None)
        transformed = self._input("down_proj", output, ids)
        if not self.sampling:
            # Triton quantizes this exact workspace after activation returns.
            output.copy_(transformed)


def _install(model, targets, *, sampling, num_hidden_layers=None):
    model_config = getattr(getattr(model, "vllm_config", model), "model_config", None)
    if not getattr(model_config, "enforce_eager", True):
        raise RuntimeError("routed transforms require enforce_eager=True")
    grouped = defaultdict(dict)
    for name, value in targets.items():
        if not is_moe_target(name):
            raise ValueError(f"invalid routed MoE target: {name}")
        owner, stage = name.rsplit(".", 1)
        grouped[owner][stage] = value
    layers = {}
    for name, module in trunk_modules(model, num_hidden_layers):
        if name not in grouped:
            continue
        if name in layers:
            raise ValueError(f"duplicate routed MoE layer: {name}")
        layers[name] = getattr(module, "routed_experts", module)
    if missing := grouped.keys() - layers.keys():
        raise ValueError(f"missing routed MoE layers: {sorted(missing)}")
    # Validate every layer before mutating any instance.
    handles = [
        _RoutedInputs(name, layers[name], entries, sampling) for name, entries in grouped.items()
    ]
    for attr in ("method", "experts"):
        if len({id(getattr(h, attr)) for h in handles}) != len(handles):
            raise RuntimeError("routed MoE layers must not share method or kernel instances")
    for handle in handles:
        handle.install()
    return handles


def install_moe(model, matrices, *, clipping=None):
    """Install one replicated or TP-partitioned basis per logical projection."""
    clipping = {} if clipping is None else validate_clipping(matrices, clipping)
    targets = {name: (blocks, clipping.get(name)) for name, blocks in matrices.items()}
    _install(model, targets, sampling=False)
    return len(targets)


def sample_moe(model, hooks, num_hidden_layers):
    """Return removable collectors at the same input boundaries as online inference."""
    return _install(model, hooks, sampling=True, num_hidden_layers=num_hidden_layers)
