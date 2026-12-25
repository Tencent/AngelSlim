# SPDX-License-Identifier: Apache-2.0
"""HY4 checkpoint policy shared by AutoQuant, the runtime probe and the judge."""

import json
import math
import os
from pathlib import Path

from .base import Adapter

ARCH = "HYV4VLForConditionalGeneration"
MODEL_TYPE = "hy_v4_vl"
TEXT_ENGINE = {
    "dtype": "bfloat16",
    "trust_remote_code": False,
    "enable_prefix_caching": False,
    "async_scheduling": False,
    "numa_bind": False,
}


def text_options(model):
    """Select the built-in text implementation without rewriting the checkpoint."""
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
        **TEXT_ENGINE,
    }


def expert_offload(gib):
    """Offload only routed BF16 expert matrices, never the packed candidate."""
    if type(gib) not in (float, int) or not math.isfinite(gib) or gib < 0:
        raise ValueError("BF16 expert offload must be a nonnegative number of GiB per GPU")
    if not gib:
        return {}
    return {
        "cpu_offload_gb": gib,
        "cpu_offload_params": ["routed_experts.w13_weight", "routed_experts.w2_weight"],
    }


def verify_text_model(model):
    """Check the live HY4 implementation on calibration and scoring workers alike."""
    if type(model).__name__ != ARCH or getattr(model, "visual", None) is not None:
        raise ValueError("unexpected HY4 text worker or vision tower loaded")
    text = model.config.text_config
    check_sinks = getattr(text, "learnable_sink", False)
    clamp = getattr(text, "swiglu_limit", None)
    sinks, experts = [], 0
    for name, layer in model.named_modules():
        if check_sinks and name.endswith(".self_attn"):
            impl = getattr(getattr(layer, "mla_attn", layer), "impl", None)
            if str(getattr(getattr(impl, "sinks", None), "dtype", None)) != "torch.float32":
                raise ValueError(f"{name}: HY4 FP32 attention sink is disabled or downcast")
            sinks.append(type(impl).__name__)
        if name.endswith(".routed_experts") and hasattr(layer, "moe_config"):
            if clamp and clamp > 0 and getattr(layer.moe_config, "swiglu_limit", None) != clamp:
                raise ValueError(f"{name}: lost the configured HY4 SwiGLU clamp")
            experts += 1
    if check_sinks and len(sinks) != text.num_hidden_layers:
        raise ValueError("incomplete HY4 attention sink coverage")
    layer_types = getattr(text, "mlp_layer_types", None)
    if not experts or (layer_types is not None and experts != layer_types.count("sparse")):
        raise ValueError("incomplete HY4 routed expert coverage")
    return {
        "text_layers": text.num_hidden_layers,
        "moe_layers": experts,
        "swiglu_limit": clamp,
        "sink_layers": len(sinks),
        "sink_backends": sorted(set(sinks)),
    }


class HY4(Adapter):
    family = "hy4"
    prefixes = ("hy4", "hyv4", "hunyuanv4")
    protect_first = True
    require_experts = True
    allowed_formats = ("fp8_block", "mxfp8")
    fallback_format = "mxfp8"
    fallback_cap = 0.10
    supports_images = True
    text_model_check = f"{__name__}:verify_text_model"
    calibration_keys = {
        *TEXT_ENGINE,
        "language_model_only",
        "hf_overrides",
        "cpu_offload_gb",
        "cpu_offload_params",
        # Older run specs are translated here, never in the shared collectors.
        "hy4_text_only",
        "bf16_expert_offload_gb",
    }

    def default_template(self):
        return "configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml"

    def prepare(self, cfg, index):
        super().prepare(cfg, index)
        comp = cfg["compression"]
        if comp["name"] != "PTQWeightOnly" or comp["quantization"]["name"] != "mixed":
            raise ValueError("HY4 search requires a PTQWeightOnly mixed template")
        groups = comp["quantization"]["config_groups"]
        for kind in ("mtp", "dfly"):
            if not any(k.startswith(f"model.{kind}_layers.") for k in index):
                args = (comp.get("calibrate") or {}).get("args") or {}
                if kind == "mtp" and args.get("enable_mtp"):
                    raise ValueError("MTP calibration requested without MTP weights")
                for name in list(groups):
                    if name.startswith(kind + "_"):
                        del groups[name]

    @staticmethod
    def calibration_args(cfg, args):
        """Resolve a checked text recipe to ordinary vLLM options for both collectors."""
        args = dict(args)
        for old, new in (
            ("hy4_text_only", "language_model_only"),
            ("bf16_expert_offload_gb", "cpu_offload_gb"),
        ):
            if old in args:
                if new in args:
                    raise ValueError(f"specify only one of {old} and {new}")
                args[new] = args.pop(old)
        if type(args.get("language_model_only", False)) is not bool:
            raise ValueError("language_model_only must be a boolean")
        if not args.get("language_model_only"):
            if {
                *TEXT_ENGINE,
                "hf_overrides",
                "cpu_offload_gb",
                "cpu_offload_params",
            } & args.keys():
                raise ValueError("HY4 text overrides and offload require language_model_only")
            return args
        groups = cfg["compression"]["quantization"]["config_groups"]
        if args.get("enable_mtp") or any(k.startswith(("mtp_", "dfly_")) for k in groups):
            raise ValueError(
                "HY4 text-only calibration requires a trunk recipe without MTP or DFly"
            )
        required = text_options(cfg["model"]["model_path"])
        required.update(expert_offload(args.get("cpu_offload_gb", 0)))
        if "cpu_offload_params" in args and "cpu_offload_params" not in required:
            raise ValueError("expert offload requires a positive CPU budget")
        for key, expected in required.items():
            if key in args and (type(args[key]) is not type(expected) or args[key] != expected):
                raise ValueError(f"unexpected {key} for HY4 text mode")
        return {**args, **required}

    @staticmethod
    def prepare_text_only(cfg):
        """Specialize only the bundled template; never drop an explicit draft request."""
        comp = cfg["compression"]
        quant = comp["quantization"]
        groups = quant["config_groups"]
        for name in list(groups):
            if name.startswith(("mtp_", "dfly_")):
                del groups[name]
        quant["ignore_layers"].extend([r"re:^model\.mtp_layers\.", r"re:^model\.dfly_layers\."])
        comp["calibrate"]["args"]["enable_mtp"] = False
