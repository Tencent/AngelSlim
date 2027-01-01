# SPDX-License-Identifier: Apache-2.0
"""Resolve calibration requirements and audit routing before launching any worker."""

import math
import re
from collections import defaultdict
from pathlib import Path

from evaluation.data_utils import read_json
from tools.autoquant.quant.adapters import detect
from tools.autoquant.quant.adapters.base import EXPERT, TRUNK, VISION

# Whole-recipe methods supported by the native HF pipeline.
PTQ_METHODS = {
    "fp8_static",
    "fp8_dynamic",
    "int8_dynamic",
    "int4_gptq",
    "int4_gptaq",
    "int4_awq",
    "nvfp4",
    "nvfp4_weight_only",
    "nvfp4_gptq",
    "nvfp4_gptaq",
}

# Four-bit source formats supported by mixed export and whole-layer promotion.
PACKED_FIELDS = {
    "nvfp4": ("weight_packed", "weight_scale", "weight_global_scale", "input_global_scale"),
    "int4_group": ("weight_packed", "weight_scale", "weight_shape"),
    "mxfp4": ("weight_packed", "weight_scale"),
}

CALIB_ARGS = {
    "attention_backend",
    "gpu_memory_utilization",
    "max_num_batched_tokens",
    "vision_budget",
    "max_images_per_prompt",
    "max_tokens_per_module",
    "rows_per_expert",
    "expert_quota",
    "row_stride",
    "r1_rot",
    "smooth",
    "gate_weight",
    "gate_weight_power",
    "token_weight",
    "token_weight_floor",
    "token_weight_power",
    "token_weight_window",
    "token_weight_num_logprobs",
    "token_weight_temperature",
}


def allowed(obj, keys, label):
    if not isinstance(obj, dict):
        raise ValueError(f"{label}: expected a mapping")
    extra = obj.keys() - set(keys)
    if extra:
        raise ValueError(f"{label}: unsupported keys {sorted(extra)}")


def profile(model, index):
    return detect(read_json(model / "config.json"), index)


def calibration_args(cfg, adapter):
    args = (cfg["compression"].get("calibrate") or {}).get("args") or {}
    allowed(
        args, CALIB_ARGS | adapter.calibration_keys | {"modules", "enable_mtp"}, "calibrate.args"
    )
    smooth = args.get("smooth", {})
    allowed(
        smooth,
        {
            "sample_tokens",
            "num_samples",
            "sample_offset",
            "seed",
            "alphas",
            "smooth_min",
            "smooth_max",
            "minimum_gain",
            "modules",
            "ostquant",
            "flatquant",
        },
        "smooth",
    )
    learned = {"block_size", "lr", "steps", "loss"}
    allowed(smooth.get("ostquant", {}), learned, "ostquant")
    allowed(
        smooth.get("flatquant", {}),
        learned | {"learnable_clipping", "reconstruction", "block_tokens"},
        "flatquant",
    )
    return adapter.calibration_args(cfg, args)


def calibration(comp):
    """Return the collector and required outputs for a parsed CompressionConfig."""
    from angelslim.compressor.quant.ckpt_convert.convert import build_groups

    if comp.name == ["PTQ"]:
        return ("hf" if comp.need_dataset else "none"), False, False
    q = comp.quantization
    groups = build_groups(q.config_groups, q.algorithm, q.gptq) if q.name == "mixed" else []
    hessian = any(g.algorithm == "gptq" for g in groups)
    stats = any(g.fmt.needs_act_stats for g in groups)
    plan = any(g.needs_plan for g in groups)
    return ("vllm" if hessian or stats or plan else "none"), hessian, stats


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
    args = calibration_args(config, adapter)
    collect_h = any(g.algorithm == "gptq" for g in built)
    if collect_h and not args.get("modules"):
        raise ValueError("GPTQ needs a collection filter")
    hooks = re.compile(args["modules"]) if collect_h else None
    hits = {g.name: set() for g in built}
    routed = defaultdict(dict)
    eligible = set()
    for group in built:
        adapter.check_format(group.fmt.name)
        if group.fmt.group <= 0 and group.algorithm == "gptq":
            raise ValueError(f"{group.name}: GPTQ group size must be positive")
        if group.alphas and group.fmt.name == "int8_channel":
            raise ValueError("int8_channel does not support alpha_list")
        if any(not math.isfinite(a) or a <= 0 for a in group.alphas or ()):
            raise ValueError(f"{group.name}: invalid scale multiplier")

    for key in index:
        name = module_name(key)
        group = router.route(name)
        layer = adapter.trunk_layer(name)
        if group:
            if args.get("language_model_only") and layer is None:
                raise ValueError(f"text-only mode cannot quantize non-trunk module: {name}")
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
    if spec.disable_mtp and any(
        n.startswith("model.mtp_layers.") for names in hits.values() for n in names
    ):
        raise ValueError("disable_mtp conflicts with quantized MTP groups")
    if any(g.transform == "r1_rot" for g in built):
        from angelslim.compressor.transform.rotation.r1_rot import make_r1

        make_r1(spec, built)
    if spec.smooth_plan:
        from angelslim.compressor.transform.smooth.core.stats_search import (
            TensorReader,
            offline_group_specs,
        )

        reader = TensorReader(spec.model_path, spec.model_name)
        plans = offline_group_specs(
            reader,
            spec.smooth_modules,
            spec.config_groups,
            spec.algorithm,
            spec.gptq,
            spec.ignore,
        )
        selected = {module_name(k) for plan in plans for k in plan["targets"]}
        requested = {n for g in built if g.needs_plan for n in hits[g.name]}
        if not selected or selected != requested:
            raise ValueError("transform plan does not cover the requested targets")
        options = args.get("smooth", {})
        for plan in plans:
            if "qdq" in plan:
                block = options.get(plan["method"], {}).get("block_size", 128)
                width = reader.shape(plan["targets"][0])[-1]
                if type(block) is not int or block <= 0 or width % block:
                    raise ValueError(f"{plan['name']}: transform block_size must divide {width}")
        mode = options.get("flatquant", {}).get("reconstruction", "linear")
        if mode not in ("linear", "block", "subblock"):
            raise ValueError("invalid flatquant.reconstruction")
        if mode != "linear":
            from angelslim.compressor.transform.flatquant_replay import block_groups

            list(block_groups(reader, plans, joint_mlp=mode == "block"))
    policy = config.get("autoquant", {})
    allowed(policy, {"max_fallback_layers", "max_fallback_ratio"}, "autoquant")
    budget = dict(
        maximum=policy.get("max_fallback_layers", max_fallback),
        ratio=policy.get("max_fallback_ratio"),
    )
    routed = {key: projections for key, projections in routed.items() if key[0] in eligible}
    experts, fallback = validate_experts(groups, routed, adapter, budget)
    return hits, experts, fallback
