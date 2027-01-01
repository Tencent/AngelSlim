# SPDX-License-Identifier: Apache-2.0
"""HY4 checkpoint policy shared by AutoQuant, the runtime probe and the judge."""

import json
import math
import os
from pathlib import Path

from .base import Adapter

ARCH = "HYV4VLForConditionalGeneration"
MODEL_TYPE = "hy_v4_vl"
FLASH_ARCH = "HYV4FlashVLForConditionalGeneration"
FLASH_MODEL_TYPE = "hy_v4_flash_vl"
FLASH_TEXT_TYPE = "hy_v4_flash"
TEXT_DIMS = ("num_hidden_layers", "hidden_size", "n_routed_experts", "num_experts_per_tok")
TEXT_ENGINE = {
    "dtype": "bfloat16",
    "trust_remote_code": False,
    "enable_prefix_caching": False,
    "async_scheduling": False,
    "numa_bind": False,
}


def _is_flash(config):
    text = config.get("text_config")
    return (
        (config.get("model_type"), config.get("architectures"))
        in (
            (FLASH_TEXT_TYPE, ["HYV4FlashForConditionalGeneration"]),
            (FLASH_MODEL_TYPE, [FLASH_ARCH]),
        )
        and isinstance(config.get("vision_config"), dict)
        and isinstance(text, dict)
        and text.get("model_type") == FLASH_TEXT_TYPE
        and text.get("architectures", ["HYV4FlashForCausalLM"]) == ["HYV4FlashForCausalLM"]
    )


def runtime_architectures(config):
    """Mirror vLLM's native Flash VL alias only for matching checkpoints."""
    return [FLASH_ARCH] if _is_flash(config) else config.get("architectures") or []


def check_flash_weights(model, config, vllm_version):
    """Known target loaders validate draft keys even with speculation disabled."""
    if vllm_version not in ("0.35.0", "0.36.0") or not _is_flash(config):
        return
    index = Path(model) / "model.safetensors.index.json"
    if not index.is_file():
        return
    keys = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    if any(key.startswith("model.dfly_layers.logit_correction.") for key in keys):
        raise ValueError(
            f"vLLM {vllm_version} rejects DFly logit_correction weights even in text mode; "
            "use a build with vllm-project/vllm#77374 or a verified trunk-only checkpoint"
        )


def text_options(model, *, config=None):
    """Select the built-in text implementation without rewriting the checkpoint."""
    if config is None:
        config = json.loads((Path(model) / "config.json").read_text(encoding="utf-8"))
    source = config.get("model_type")
    text = config.get("text_config")
    if _is_flash(config):
        model_type = FLASH_MODEL_TYPE
    elif (
        config.get("architectures") == [ARCH]
        and isinstance(text, dict)
        and isinstance(config.get("vision_config"), dict)
        and isinstance(source, str)
        and (source == MODEL_TYPE or source.startswith(MODEL_TYPE + "_"))
    ):
        suffix = source.removeprefix(MODEL_TYPE)
        if (
            suffix == "_"
            or "flash" in suffix.lower()
            or text.get("model_type", "hy_v4") != "hy_v4" + suffix
        ):
            raise ValueError("inconsistent HY4 outer and text model types")
        model_type = MODEL_TYPE
    else:
        raise ValueError("HY4 text mode requires a matching HY4 VL or Flash VL checkpoint")
    for key in TEXT_DIMS:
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
        "hf_overrides": {"model_type": model_type},
        "language_model_only": True,
        **TEXT_ENGINE,
    }


def verify_text_config(config, parsed):
    """Confirm the native VL parser preserved the checkpoint's text stack."""
    text = config["text_config"]
    resolved = getattr(parsed, "text_config", None)
    fields = (
        *TEXT_DIMS,
        "index_topk",
        "mlp_layer_types",
        "indexer_types",
        "learnable_sink",
        "swiglu_limit",
        "enable_ihc",
        "enable_lm_head_fp32",
    )
    flash = _is_flash(config)
    if flash:
        fields += ("model_type", "sliding_window", "routed_expert_hidden_size", "engram_layer_ids")
    if (
        getattr(parsed, "architectures", None) != runtime_architectures(config)
        or getattr(parsed, "model_type", None) != (FLASH_MODEL_TYPE if flash else MODEL_TYPE)
        or any(getattr(resolved, k, None) != text[k] for k in fields if text.get(k) is not None)
    ):
        raise ValueError("HY4 text config changed during resolution")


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
    text = getattr(getattr(model, "config", None), "text_config", None)
    expected = FLASH_ARCH if getattr(text, "model_type", None) == FLASH_TEXT_TYPE else ARCH
    if (
        text is None
        or type(model).__name__ != expected
        or getattr(model, "visual", None) is not None
    ):
        raise ValueError("unexpected HY4 text worker or vision tower loaded")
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
