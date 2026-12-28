#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Copy a PTQ template into a local run, optionally expanding a batch search spec."""

import argparse
import copy
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(ROOT))

from tools.autoquant.expctl import variant_name  # noqa: E402
from tools.autoquant.quant.adapters.base import EXPERT, TRUNK  # noqa: E402
from tools.autoquant.quant.recipe import (  # noqa: E402
    CALIB_ARGS,
    PACKED_FIELDS,
    allowed,
    calibration,
    calibration_args,
    profile,
    verify,
)


def check_name(name):
    variant_name(name)
    if name in {
        "configs",
        "calibration",
        "baseline",
        "bf16",
        "checkpoints",
        "kl",
        "eval",
        "holdout",
    }:
        raise ValueError(f"reserved run directory: {name}")


def layers(value, available):
    """Select actual layer IDs, never an assumed contiguous layer count."""
    if value == "all":
        return set(available)
    if isinstance(value, str):
        result = set()
        for interval in value.split(","):
            lo, _, hi = interval.strip().partition("-")
            start, stop = int(lo), int(hi or lo)
            if start > stop or stop - start >= len(available):
                raise ValueError(f"invalid layer range: {interval}")
            result.update(range(start, stop + 1))
    elif isinstance(value, list) and all(type(i) is int for i in value):
        result = set(value)
    else:
        raise ValueError("layers must be an integer list, 'all' or a range such as '1-3,5'")
    if not result or not result <= available:
        raise ValueError(f"empty selection or unavailable layers: {sorted(result - available)}")
    return result


def model_keys(model):
    from angelslim.compressor.quant.ckpt_convert.convert import ckpt_keys

    cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
    if cfg.get("quantization_config") or (cfg.get("text_config") or {}).get("quantization_config"):
        raise ValueError("use the unquantized BF16 source, not an existing quantized checkpoint")
    index = ckpt_keys(str(model))
    if not index:
        raise ValueError(f"empty checkpoint: {model}")
    return index


def base_config(base, folder, model, data, adapter, index):
    allowed(
        base,
        {
            "template",
            "model_path",
            "save_root",
            "dataset",
            "calibrate",
            "num_workers",
            "max_fallback_layers",
            "max_fallback_ratio",
            "fallback_format",
        },
        "base",
    )
    template = base.get("template", "auto")
    path = Path(adapter.default_template() if template == "auto" else template)
    if not path.is_absolute():
        path = folder / path if template != "auto" and (folder / path).is_file() else ROOT / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    print(f"model={adapter.model_type} moe={adapter.moe} vlm={adapter.vision} template={path}")
    cfg["model"]["model_path"] = str(model)
    adapter.prepare(cfg, index)
    budget = {k: base[k] for k in ("max_fallback_layers", "max_fallback_ratio") if k in base}
    if budget:
        cfg["autoquant"] = budget
    ds = dict(base.get("dataset", {}))
    allowed(ds, {"data_path", "max_seq_length", "num_samples"}, "base.dataset")
    # Never consume an example template's bundled calibration data implicitly.
    dataset = cfg.setdefault("dataset", {"name": "TextDataset", "max_seq_length": 2048})
    dataset.update(ds, data_path=str(data) if data else "", num_samples=ds.get("num_samples", 0))
    if type(dataset.get("max_seq_length")) is not int or dataset["max_seq_length"] <= 0:
        raise ValueError("dataset.max_seq_length must be a positive integer")
    comp = cfg["compression"]
    quant = comp["quantization"]
    if not adapter.matches(cfg["model"]["name"]):
        raise ValueError(f"template model.name does not match {adapter.model_type}")
    if comp["name"] == "PTQ":
        if base.get("calibrate") or "num_workers" in base:
            raise ValueError("native PTQ uses its model.device_map, not vLLM worker options")
        return cfg
    if quant["name"] == "fp8_blockwise":
        if "num_workers" in base:
            quant.setdefault("quant_method", {})["num_workers"] = base["num_workers"]
        return cfg
    calib = dict(base.get("calibrate", {}))
    allowed(calib, {"tp_size", "max_num_seqs", "args"}, "base.calibrate")
    extra = calib.pop("args", {})
    allowed(extra, CALIB_ARGS | adapter.calibration_keys, "calibrate.args")
    # Resource settings and cache locations belong to this run, not the template.
    runtime = comp.setdefault("calibrate", {})
    runtime.pop("stats_dir", None)
    runtime.pop("hessian_dir", None)
    runtime.setdefault("tp_size", 1)
    runtime.setdefault("max_num_seqs", 2)
    runtime.update(calib, backend="vllm", distributed_executor_backend="mp")
    args = runtime.setdefault("args", {})
    if args.get("dp_size") == 1:
        del args["dp_size"]
    args.update(extra)
    quant["num_workers"] = base.get("num_workers", quant.get("num_workers", 1))
    quant.setdefault("ignore_layers", [])
    text_only = args.get("language_model_only", args.get("hy4_text_only"))
    if template == "auto" and adapter.family == "hy4" and text_only is True:
        adapter.prepare_text_only(cfg)
    return cfg


def configure_collection(cfg, adapter, *, template=False):
    """Use the same collector policy for hand-edited PTQ YAMLs and generated variants."""
    from angelslim.compressor.quant.ckpt_convert import (
        hessian_modules,
        spec_from_config,
    )
    from angelslim.utils.config_parser import SlimConfigParser

    comp = cfg["compression"]
    calib = comp.get("calibrate")
    if calib is not None:
        if comp["name"] == "PTQ":
            raise ValueError("native PTQ does not take compression.calibrate")
        calib["args"] = calibration_args(cfg, adapter)
    parsed = SlimConfigParser()._get_configs(cfg)
    backend, hessian, _ = calibration(parsed.compression_config)
    if calib and any(k.startswith(("token_weight", "gate_weight")) for k in calib["args"]):
        from angelslim.compressor.quant.vllm_calib.hessian_collect import (
            hessian_weighting,
        )

        weighting = hessian_weighting(calib["args"], calib.get("max_num_seqs", 1))
        if not template and weighting and not hessian:
            raise ValueError("Hessian weighting requires a GPTQ group")
    if comp["quantization"]["name"] == "mixed":
        workers = parsed.compression_config.quantization.num_workers
        if type(workers) is not int or workers < 1:
            raise ValueError("num_workers must be a positive integer")
    if backend == "vllm":
        if adapter.vision and not adapter.supports_images:
            raise ValueError(f"{adapter.model_type}: use a data-free VLM template")
        if not calib:
            raise ValueError("add compression.calibrate for vLLM calibration")
        runtime = parsed.compression_config.calibrate
        if any(type(n) is not int or n < 1 for n in (runtime.tp_size, runtime.max_num_seqs)):
            raise ValueError("tp_size and max_num_seqs must be positive integers")
        args = calib["args"]
        if hessian and not args.get("modules"):
            args["modules"] = hessian_modules(spec_from_config(parsed), include_act_stats=True)
    if template:
        return
    if backend == "none":
        cfg.pop("dataset", None)
        if not (calib and "r1_rot" in calib["args"]):
            comp.pop("calibrate", None)
    elif not Path((cfg.get("dataset") or {}).get("data_path") or "").is_file():
        raise ValueError("missing prepared data; set dataset.data_path or supply --data")


def select_linear(params, names):
    by_layer = defaultdict(set)
    for name in names:
        match = TRUNK.match(name)
        if not match:
            raise ValueError(f"not a trunk Linear: {name}")
        by_layer[int(match[1])].add(name)
    selected = layers(params["layers"], set(by_layer)) if "layers" in params else set(by_layer)
    if "skip_layers" in params:
        selected -= layers(params["skip_layers"], selected)
    keep = {name for layer in selected for name in by_layer[layer]}
    for leaf in params.get("skip_modules", []):
        matches = {name for name in keep if name.endswith("." + leaf)}
        if not matches:
            raise ValueError(f"unknown or empty Linear projection {leaf}")
        keep -= matches
    if not keep:
        raise ValueError("empty Linear selection; use enabled: false for a MoE-only control")
    return names - keep


def linear_names(names):
    return {name for name in names if TRUNK.match(name) and not EXPERT.fullmatch(name)}


def apply_fallback(quant, selected, fmt, hits):
    """Derive the source recipe and actual expert prefixes from the template's routing."""
    groups = quant["config_groups"]
    sources, targets = set(), set()
    for name, tensors in hits.items():
        for tensor in tensors:
            match = EXPERT.fullmatch(tensor)
            if match and int(match[1]) in selected:
                sources.add(name)
                targets.add("re:" + re.escape(TRUNK.match(tensor)[0] + "mlp.experts."))
    if len(sources) != 1:
        raise ValueError("fallback_layers must select experts from one source group")
    source = groups[sources.pop()]
    packed = source["format"] in PACKED_FIELDS and fmt in ("mxfp8", "fp8_block", "int8_channel")
    if not packed and (source["format"], fmt) != ("fp8_block", "mxfp8"):
        raise ValueError("fallback_layers requires packed to 8-bit or block FP8 to MXFP8 experts")
    name = f"moe_{fmt}_fallback"
    if name in groups:
        raise ValueError(f"reserved fallback group: {name}")
    fallback = {
        "format": fmt,
        "targets": sorted(targets),
        "algorithm": source.get("algorithm", quant.get("algorithm", "rtn")),
    }
    if "gptq" in source:
        fallback["gptq"] = source["gptq"]
    quant["config_groups"] = {name: fallback, **groups}


def candidate(config, variant, save, hits, experts, fallback_format):
    cfg = copy.deepcopy(config)
    cfg["global"]["save_path"] = str(save)
    quant = cfg["compression"]["quantization"]
    if cfg["compression"]["name"] == "PTQ":
        allowed(variant, {"quant_method", "comment"}, save.name)
        changes = variant.get("quant_method", {})
        options = {
            "int4_awq": {"group_size", "zero_point", "mse_range"},
            "int4_gptq": {"group_size", "actorder"},
            "int4_gptaq": {"group_size", "actorder"},
        }
        allowed(changes, options.get(quant["name"], set()), "quant_method")
        quant.setdefault("quant_method", {}).update(changes)
        return cfg
    if quant["name"] == "fp8_blockwise":
        allowed(variant, {"comment", "skip_layers"}, save.name)
        if "skip_layers" in variant:
            skip = select_linear(variant, linear_names(hits["fp8_blockwise"]))
            quant["ignore_layers"].extend("re:" + re.escape(m) + "$" for m in sorted(skip))
        return cfg

    allowed(variant, {"groups", "fallback_layers", "comment", "calibrate"}, save.name)
    if "calibrate" in variant:
        calib = variant["calibrate"]
        allowed(calib, {"max_num_seqs", "args"}, f"{save.name}.calibrate")
        allowed(calib.get("args", {}), CALIB_ARGS, f"{save.name}.calibrate.args")
        runtime = cfg["compression"]["calibrate"]
        if "max_num_seqs" in calib:
            runtime["max_num_seqs"] = calib["max_num_seqs"]
        runtime["args"].update(calib.get("args", {}))
    groups = quant["config_groups"]
    allowed(variant.get("groups", {}), groups, save.name + ".groups")
    for name, params in variant.get("groups", {}).items():
        if any(not TRUNK.match(m) for m in hits[name]):
            raise ValueError(f"{save.name}: fixed draft group {name}")
        keys = {"algorithm", "alpha_list", "gptq"}
        linear = linear_names(hits[name])
        if linear:
            allowed(params, keys | {"layers", "skip_layers", "skip_modules", "enabled"}, name)
            if not isinstance(params.get("enabled", True), bool):
                raise ValueError("enabled must be a boolean")
            if params.get("enabled") is False:
                allowed(params, {"enabled"}, name)
                if linear != hits[name]:
                    raise ValueError("cannot disable a group containing routed experts")
                quant["ignore_layers"].extend("re:" + re.escape(m) + "$" for m in sorted(linear))
                del groups[name]
                continue
            skip = select_linear(params, linear)
            quant["ignore_layers"].extend("re:" + re.escape(m) + "$" for m in sorted(skip))
        else:
            allowed(params, keys, name)
        groups[name].update({k: v for k, v in params.items() if k in keys})

    if "fallback_layers" in variant and variant["fallback_layers"] != []:
        if not experts:
            raise ValueError("fallback_layers requires quantized routed experts")
        apply_fallback(quant, layers(variant["fallback_layers"], experts), fallback_format, hits)
    return cfg


def add_scan(scan, variants, cfg, hits):
    allowed(scan, {"anchor", "layers", "group"}, "linear_scan")
    if cfg["compression"]["name"] == "PTQ":
        raise ValueError("linear_scan needs a PTQWeightOnly template with explicit routing")
    anchor = scan["anchor"]
    by_layer = defaultdict(set)
    for group, names in hits.items():
        if "group" in scan and group != scan["group"]:
            continue
        for name in linear_names(names):
            by_layer[int(TRUNK.match(name)[1])].add(group)
    if not by_layer:
        raise ValueError("no eligible Linear group for linear_scan")
    for layer in sorted(layers(scan.get("layers", "all"), set(by_layer))):
        name = f"{anchor}_skip_l{layer}"
        if name in variants:
            raise ValueError(f"duplicate scan variant {name}")
        item = copy.deepcopy(variants[anchor])
        for group in by_layer[layer]:
            if cfg["compression"]["quantization"]["name"] == "fp8_blockwise":
                linear = item
            else:
                linear = item.setdefault("groups", {}).setdefault(group, {})
            if "skip_layers" in linear:
                raise ValueError("linear_scan needs an anchor without skip_layers")
            linear["skip_layers"] = [layer]
        variants[name] = item


def generate(spec, folder, *, model=None, data=None, save_root=None, only=None, template=None):
    allowed(spec, {"base", "variants", "linear_scan"}, "spec")
    base = dict(spec["base"])
    if template:
        base["template"] = template
    model = (model or folder / base["model_path"]).resolve()
    source = base.get("dataset", {}).get("data_path")
    data = (data or folder / source).resolve() if data or source else None
    root = (save_root or folder / base.get("save_root", "checkpoints")).resolve()
    if root.is_relative_to(model):
        raise ValueError("save_root must not be inside the BF16 model directory")
    index = model_keys(model)
    adapter = profile(model, index)
    cfg = base_config(base, folder, model, data, adapter, index)
    # A derived collection filter belongs to a particular recipe. A variant
    # switching RTN to GPTQ must not inherit an incomplete generated filter.
    reference = copy.deepcopy(cfg)
    configure_collection(reference, adapter, template=True)
    hits, experts, _ = verify(reference, index)
    fmt = base.get("fallback_format", adapter.fallback_format)
    variants = dict(spec["variants"])
    if not variants:
        raise ValueError("no variants")
    if spec.get("linear_scan"):
        scan = spec["linear_scan"]
        anchor = scan["anchor"]
        check_name(anchor)
        control = candidate(cfg, variants[anchor], root / anchor, hits, experts, fmt)
        configure_collection(control, adapter, template=True)
        add_scan(scan, variants, control, verify(control, index)[0])
    if only and set(only) - variants.keys():
        raise ValueError(f"unknown variants: {set(only) - variants.keys()}")
    output = {}
    for name, params in variants.items():
        check_name(name)
        if only and name not in only:
            continue
        item = candidate(cfg, params, root / name, hits, experts, fmt)
        configure_collection(item, adapter)
        counts, routed, fallback = verify(item, index)
        summary = ", ".join(f"{k}={len(v)}" for k, v in counts.items())
        if routed:
            summary += f"; fallback={sorted(fallback)}/{len(routed)}"
        print(f"{name}: {summary}")
        output[name] = item
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, help="optional batch spec with base and variants")
    parser.add_argument("--template", help="PTQ YAML under configs/ (default: auto-detect)")
    parser.add_argument("--name", help="single candidate name (default: anchor)")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--save-root", type=Path)
    parser.add_argument(
        "--out-dir", type=Path, help="run configs/ directory; defaults beside --spec"
    )
    parser.add_argument("--only", nargs="+", help="select variants from --spec")
    parser.add_argument("--list", action="store_true", help="verify without writing")
    args = parser.parse_args()
    try:
        if args.spec:
            if args.name:
                parser.error("--name is for a single template; use --only with --spec")
            folder = args.spec.resolve().parent
            spec = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
        else:
            if not args.model or not (args.out_dir or args.list):
                parser.error("supply --model and --out-dir (or --list) for a single candidate")
            if args.only:
                parser.error("--only requires --spec")
            folder = args.out_dir.resolve().parent if args.out_dir else Path.cwd()
            spec = {"base": {}, "variants": {args.name or "anchor": {}}}
        configs = generate(
            spec,
            folder,
            model=args.model,
            data=args.data,
            save_root=args.save_root,
            only=args.only,
            template=args.template,
        )
        if not args.list:
            out = args.out_dir or folder / "configs"
            out.mkdir(parents=True, exist_ok=True)
            files = {
                out / f"{name}.yaml": yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
                for name, cfg in configs.items()
            }
            for path, text in files.items():
                if path.exists() and path.read_text(encoding="utf-8") != text:
                    raise ValueError(f"{path} already differs; choose a new variant name")
            for path, text in files.items():
                if not path.exists():
                    with path.open("x", encoding="utf-8") as stream:
                        stream.write(text)
    except (KeyError, TypeError, ValueError, OSError, re.error, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
