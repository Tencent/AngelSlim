# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in HY V4 text execution on upstream vLLM. Never change checkpoint files."""

import json
import math
import os
from pathlib import Path

ARCH = "HYV4VLForConditionalGeneration"
MODEL_TYPE = "hy_v4_vl"


def text_options(model):
    """Select the built-in VL config for a matching checkpoint, not an arbitrary class."""
    config = json.loads((Path(model) / "config.json").read_text(encoding="utf-8"))
    source = config.get("model_type")
    text = config.get("text_config")
    if (
        config.get("architectures") != [ARCH]
        or not isinstance(text, dict)
        or not isinstance(config.get("vision_config"), dict)
        or not isinstance(source, str)
        or not (source == MODEL_TYPE or source.startswith(MODEL_TYPE + "_"))
    ):
        raise ValueError(f"HY4 text mode requires a matching {ARCH} checkpoint")
    # A version suffix must describe the same VL/text pair. Never route Flash
    # or an unrelated architecture through the regular HY V4 implementation.
    suffix = source.removeprefix(MODEL_TYPE)
    if (
        suffix == "_"
        or "flash" in suffix.lower()
        or text.get("model_type", "hy_v4") != "hy_v4" + suffix
    ):
        raise ValueError("inconsistent HY4 outer and text model types")
    for key in ("num_hidden_layers", "hidden_size", "n_routed_experts", "num_experts_per_tok"):
        value = text.get(key)
        if type(value) is not int or value < 1 or config.get(key, value) != value:
            raise ValueError(f"missing or conflicting HY4 {key}")
    if text["num_experts_per_tok"] > text["n_routed_experts"]:
        raise ValueError("invalid HY4 top-k routing")
    for key in ("layer_types", "indexer_types", "mlp_layer_types"):
        layers = text.get(key)
        if layers is not None and (
            not isinstance(layers, list) or len(layers) != text["num_hidden_layers"]
        ):
            raise ValueError(f"invalid HY4 {key} length")
    if os.getenv("VLLM_BATCH_INVARIANT") == "1" and text.get("index_topk"):
        raise ValueError("unset VLLM_BATCH_INVARIANT for HY4 sparse MLA on upstream vLLM")
    return {
        "hf_overrides": {"model_type": MODEL_TYPE},
        "language_model_only": True,
        "async_scheduling": False,
        # Explicitly avoid the automatic NUMA wrapper on concurrent mp starts.
        "numa_bind": False,
    }


def expert_offload(gib):
    """Only move the BF16 expert matrices, using the actual runtime parameter names."""
    if type(gib) not in (float, int) or not math.isfinite(gib) or gib < 0:
        raise ValueError("BF16 expert offload must be a nonnegative number of GiB per GPU")
    if not gib:
        return {}
    return {
        "cpu_offload_gb": gib,
        "cpu_offload_params": ["routed_experts.w13_weight", "routed_experts.w2_weight"],
    }


def collector_options(args):
    """Use the same explicit config override in preprocessing and engine construction."""
    if not getattr(args, "hy4_text_only", False):
        if getattr(args, "bf16_expert_offload_gb", 0):
            raise ValueError("BF16 expert offload requires HY4 text mode")
        return {}
    if getattr(args, "hf_overrides", None):
        raise ValueError("do not combine HY4 text mode with arbitrary HF overrides")
    if getattr(args, "enable_mtp", False):
        raise ValueError("HY4 text-only calibration does not support MTP; use a trunk recipe")
    options = text_options(args.model_path)
    options.update(dtype="bfloat16", enable_prefix_caching=False)
    gib = getattr(args, "bf16_expert_offload_gb", None)
    options.update(expert_offload(0 if gib is None else gib))
    return options


def verify_text_model(model):
    """Check live attention, not just config: an unsupported backend can disable sinks."""
    if type(model).__name__ != ARCH or getattr(model, "visual", None) is not None:
        raise ValueError("unexpected HY4 text worker or vision tower loaded")
    text = model.config.text_config
    sinks = []
    experts = []
    for name, layer in model.named_modules():
        if name.endswith(".self_attn") and getattr(text, "learnable_sink", False):
            impl = layer.mla_attn.impl
            if str(getattr(getattr(impl, "sinks", None), "dtype", None)) != "torch.float32":
                raise ValueError(f"{name}: HY4 FP32 attention sink is disabled or downcast")
            sinks.append(type(impl).__name__)
        if name.endswith(".mlp.experts.routed_experts"):
            expected = getattr(text, "swiglu_limit", None)
            if expected and expected > 0 and layer.moe_config.swiglu_limit != expected:
                raise ValueError(f"{name}: lost the configured HY4 SwiGLU clamp")
            experts.append(name)
    if getattr(text, "learnable_sink", False) and len(sinks) != text.num_hidden_layers:
        raise ValueError("incomplete HY4 attention sink coverage")
    if not experts or len(experts) != text.mlp_layer_types.count("sparse"):
        raise ValueError("incomplete HY4 routed expert coverage")
    return {
        "text_layers": text.num_hidden_layers,
        "moe_layers": len(experts),
        "swiglu_limit": getattr(text, "swiglu_limit", None),
        "sink_layers": len(sinks),
        "sink_backends": sorted(set(sinks)),
    }
