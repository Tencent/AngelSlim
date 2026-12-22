# SPDX-License-Identifier: Apache-2.0
"""Resolve calibration requirements and audit routing before launching any worker."""

import math
import re
from collections import defaultdict
from pathlib import Path

from tools.autoquant.judger.artifacts import read_json
from tools.autoquant.quant.adapters import detect
from tools.autoquant.quant.adapters.base import EXPERT, TRUNK, VISION
from tools.autoquant.quant.formats import PTQ_METHODS

CALIB_ARGS = {
    "hy4_text_only",
    "bf16_expert_offload_gb",
    "attention_backend",
    "gpu_memory_utilization",
    "max_num_batched_tokens",
    "vision_budget",
    "max_images_per_prompt",
    "max_tokens_per_module",
    "rows_per_expert",
    "expert_quota",
    "row_stride",
}


def allowed(obj, keys, label):
    if not isinstance(obj, dict):
        raise ValueError(f"{label}: expected a mapping")
    extra = obj.keys() - set(keys)
    if extra:
        raise ValueError(f"{label}: unsupported keys {sorted(extra)}")


def profile(model, index):
    return detect(read_json(model / "config.json"), index)


def calibration(comp):
    """Return the collector and required outputs for a parsed CompressionConfig."""
    from angelslim.compressor.quant.ckpt_convert import needs_hessian, needs_moe_stats

    if comp.name == ["PTQ"]:
        return ("hf" if comp.need_dataset else "none"), False, False
    q = comp.quantization
    hessian = needs_hessian(q)
    stats = q.name == "mixed" and needs_moe_stats(q.config_groups)
    return ("vllm" if hessian or stats else "none"), hessian, stats


def ptq_targets(config, index, adapter):
    """HF PTQ selects modules at model load, not via the checkpoint router."""
    q = config.compression_config.quantization
    if q.name not in PTQ_METHODS or q.config_groups or config.compression_config.calibrate:
        raise ValueError("use a single native HF PTQ recipe without config_groups or vLLM")
    if adapter.vision or adapter.family not in {"qwen", "glm"}:
        raise ValueError("native PTQ search supports Qwen and GLM text models")
    if config.model_config.enable_expert_parallel:
        raise ValueError("distributed HF PTQ must be launched separately")
    if q.quant_method.get("dequant_to_bf16"):
        raise ValueError("a BF16 re-export is not a quantized candidate")
    if config.compression_config.need_dataset and config.dataset_config.name != "TextDataset":
        raise ValueError("native PTQ calibration requires a TextDataset template")
    # A conservative preflight inventory; the saved quantized weights are checked separately.
    targets = {
        key.removesuffix(".weight")
        for key in index
        if adapter.trunk_layer(key) is not None
        and re.search(r"\.(?:q|k|v|o|gate|up|down|gate_up)_proj(?:\.weight)?$", key)
        and not any(ignore in key for ignore in q.ignore_layers)
    }
    if not targets:
        raise ValueError(f"zero matched tensors for native PTQ {q.name}")
    experts = {int(m[1]) for name in targets if (m := EXPERT.fullmatch(name))}
    return {q.name: targets}, experts, set()


def validate_experts(groups, routed, adapter, budget):
    """Require one scheme per whole routed layer; draft layers are not in the budget."""
    experts = defaultdict(set)
    fallback = set()
    for (layer, expert), modules in routed.items():
        expected = (
            {"gate_up_proj", "down_proj"}
            if expert is None
            else {"gate_proj", "up_proj", "down_proj"}
        )
        if modules.keys() != expected:
            raise ValueError(f"partial expert layer {layer}: {sorted(modules)}")
        experts[layer].update(modules.values())
    if not experts and adapter.require_experts:
        raise ValueError("no routed expert layers found")
    if any(None in names for names in experts.values()):
        if adapter.require_experts or any(names != {None} for names in experts.values()):
            raise ValueError("uncovered or partially quantized routed expert layers")
        return set(), set()  # explicit Linear-only template
    for layer, names in experts.items():
        if len(names) != 1:
            raise ValueError(f"partial or mixed expert layer {layer}: {sorted(names)}")
        name = next(iter(names))
        fmt = groups[name].fmt.name
        if name == f"moe_{fmt}_fallback" or fmt == adapter.fallback_format:
            fallback.add(layer)
    limit = adapter.budget(len(experts), **budget)
    if len(fallback) > limit:
        raise ValueError(f"{len(fallback)} fallback layers exceed {limit}/{len(experts)} budget")
    return set(experts), fallback


def verify(config, index, max_fallback=None):
    """Use the actual exporter's name normalization, ignore priority and group order."""
    from angelslim.compressor.quant.ckpt_convert import spec_from_config
    from angelslim.compressor.quant.ckpt_convert.convert import (
        Layout,
        Router,
        build_groups,
        compile_pattern,
        module_name,
    )
    from angelslim.compressor.quant.modules.gptq.hessian_store import _FUSED
    from angelslim.utils.config_parser import SlimConfigParser

    comp = config["compression"]
    quant = comp["quantization"]
    parsed = SlimConfigParser()._get_configs(config)
    adapter = profile(Path(parsed.model_config.model_path), index)
    if not adapter.matches(parsed.model_config.name):
        raise ValueError(f"template model.name does not match {adapter.model_type}")
    if comp["name"] == "PTQ":
        return ptq_targets(parsed, index, adapter)
    if comp["name"] != "PTQWeightOnly" or quant["name"] not in ("mixed", "fp8_blockwise"):
        raise ValueError("expected PTQ or PTQWeightOnly (mixed or fp8_blockwise)")
    if quant["name"] == "mixed":
        allowed(
            quant,
            {
                "name",
                "save_name",
                "algorithm",
                "gptq",
                "num_workers",
                "config_groups",
                "ignore_layers",
                "skip_unquantized_source",
            },
            "quantization",
        )
        if quant.get("save_name", "compressed-tensors") != "compressed-tensors":
            raise ValueError("mixed search requires compressed-tensors")
    spec = spec_from_config(parsed)
    layout = Layout(spec.model_path)
    built = build_groups(spec.config_groups, spec.algorithm, spec.gptq, spec.legacy)
    groups = {g.name: g for g in built}
    router = Router(built, spec.ignore)
    ignored = [compile_pattern(p) for p in spec.ignore]
    args = (comp.get("calibrate") or {}).get("args", {})
    if "hy4_text_only" in args and type(args["hy4_text_only"]) is not bool:
        raise ValueError("hy4_text_only must be a boolean")
    if args.get("hy4_text_only"):
        from angelslim.compressor.quant.vllm_calib.hy4_text import (
            expert_offload,
            text_options,
        )

        text_options(spec.model_path)
        expert_offload(args.get("bf16_expert_offload_gb", 0))
        if args.get("enable_mtp") or any(k.startswith(("mtp_", "dfly_")) for k in groups):
            raise ValueError(
                "HY4 text-only calibration requires a trunk recipe without MTP or DFly"
            )
    elif "bf16_expert_offload_gb" in args:
        raise ValueError("bf16_expert_offload_gb requires hy4_text_only")
    collect_h = any(g.algorithm == "gptq" for g in built)
    if collect_h and not args.get("modules"):
        raise ValueError("GPTQ needs a collection filter; generate the candidate first")
    hooks = re.compile(args["modules"]) if collect_h else None
    hits = {g.name: set() for g in built}
    routed = defaultdict(dict)
    eligible = set()
    for group in built:
        adapter.check_format(group.fmt.name)
        if group.smooth:
            raise ValueError("offline Smooth plans cannot be shared by the search cache")
        if group.fmt.group <= 0 and group.algorithm == "gptq":
            raise ValueError(f"{group.name}: GPTQ group size must be positive")
        if group.alphas and group.fmt.name.startswith("mx"):
            raise ValueError(f"{group.name}: avoid alpha_list for MX formats")
        if group.alphas and group.fmt.name == "int8_channel":
            raise ValueError("int8_channel does not support alpha_list")
        if any(not math.isfinite(a) or a <= 0 for a in group.alphas or ()):
            raise ValueError(f"{group.name}: invalid scale multiplier")

    for key in index:
        name = module_name(key)
        group = router.route(name)
        layer = adapter.trunk_layer(name)
        if group:
            if args.get("hy4_text_only") and layer is None:
                raise ValueError(f"HY4 text-only mode cannot quantize non-trunk module: {name}")
            if re.match(VISION, name) or (TRUNK.match(name) and layer is None):
                raise ValueError(f"protected module routed to {group.name}: {name}")
            if group.fmt.needs_act_stats and ".mlp.experts." not in name:
                raise ValueError(f"{name}: input scales are supported only for routed experts")
            if hooks and (group.algorithm == "gptq" or group.fmt.needs_act_stats):
                runtime = layout.runtime_name(name)
                runtime = re.sub(r"\.experts\.\d+\.", ".experts.", runtime)
                parent, _, leaf = runtime.rpartition(".")
                fused = parent + "." + _FUSED.get(leaf, leaf)
                if not any(
                    hooks.search(prefix + candidate)
                    for prefix in ("", "language_model.")
                    for candidate in (runtime, fused)
                ):
                    raise ValueError(f"collection filter misses GPTQ or input statistics: {name}")
            hits[group.name].add(name)
        if layer is not None and ".mlp.experts." in name:
            match = EXPERT.fullmatch(name)
            if not match:
                raise ValueError(f"unsupported expert layout: {name}")
            routed[layer, match[2]][match[3]] = group.name if group else None
            # An explicit whole-layer exclusion is different from a missing target.
            # Never drop only some projections/experts from the coverage audit.
            if adapter.require_experts or group or not any(skip(name) for skip in ignored):
                eligible.add(layer)

    empty = [name for name, tensors in hits.items() if not tensors]
    if empty:
        raise ValueError(f"zero matched tensors: {empty}")
    policy = config.get("autoquant", {})
    allowed(policy, {"max_fallback_layers", "max_fallback_ratio"}, "autoquant")
    budget = dict(
        maximum=policy.get("max_fallback_layers", max_fallback),
        ratio=policy.get("max_fallback_ratio"),
    )
    routed = {key: projections for key, projections in routed.items() if key[0] in eligible}
    experts, fallback = validate_experts(groups, routed, adapter, budget)
    return hits, experts, fallback
