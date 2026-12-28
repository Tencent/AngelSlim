#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Promote whole routed-expert layers to MXFP8 without re-quantizing."""

import argparse
import os
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluation.data_utils import model_id, read_json, write_json  # noqa: E402
from tools.autoquant.quant.adapters import detect  # noqa: E402
from tools.autoquant.quant.genconfig import layers  # noqa: E402
from tools.autoquant.quant.recipe import PACKED_FIELDS  # noqa: E402

INDEX = "model.safetensors.index.json"
EXPERT_KEY = re.compile(
    r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(.+)"
)
FORMATS = {
    "mxfp8-quantized": ("mxfp8", {"weight", "weight_scale"}),
    "float-quantized": ("fp8_block", {"weight", "weight_scale"}),
    "nvfp4-pack-quantized": ("nvfp4", set(PACKED_FIELDS["nvfp4"])),
}


def matching_group(meta, module):
    from angelslim.compressor.quant.ckpt_convert.export import _cs_match

    if not _cs_match(module, meta.get("ignore", [])):
        for name, group in meta["config_groups"].items():
            if _cs_match(module, group["targets"]):
                return name, group
    raise ValueError(f"quantized tensor not covered by its metadata: {module}")


def inspect_checkpoint(path):
    """Check actual split tensors, not just the format declared in config.json."""
    from safetensors import safe_open

    config = read_json(path / "config.json")
    if "angelslim_linear_transforms" in config or "angelslim_r1" in config:
        raise ValueError(f"{path}: cannot splice layers with a learned or rotated basis")
    qc = config["quantization_config"]
    if qc["quant_method"] != "compressed-tensors" or not qc["config_groups"]:
        raise ValueError(f"{path}: expected a compressed-tensors checkpoint")
    nested = (config.get("text_config") or {}).get("quantization_config")
    if nested and nested != qc:
        raise ValueError(f"{path}: conflicting text and model quantization metadata")
    index = read_json(path / INDEX)["weight_map"]
    adapter = detect(config, index)
    for shard in set(index.values()):
        if Path(shard).name != shard or not (path / shard).is_file():
            raise ValueError(f"{path}: missing or invalid shard {shard}")
    tensors, leaves = defaultdict(set), defaultdict(set)
    for key in index:
        if adapter.trunk_layer(key) is None:
            continue
        m = EXPERT_KEY.fullmatch(key)
        if m:
            layer = int(m[1])
            tensors[layer, m[2], m[3]].add(m[4])
            leaves[layer, m[2]].add(m[3])
        elif re.match(r"model\.layers\.\d+\.mlp\.experts\.", key):
            raise ValueError(f"unexpected fused or unsupported expert: {key}")
    formats, scales = {}, defaultdict(dict)
    for (layer, expert, leaf), fields in tensors.items():
        module = f"model.layers.{layer}.mlp.experts.{expert}.{leaf}"
        _, group = matching_group(qc, module)
        fmt, expected = FORMATS.get(group.get("format", qc["format"]), (None, None))
        if fields != expected or formats.setdefault(layer, fmt) != fmt:
            raise ValueError(f"invalid or mixed expert precision in layer {layer}")
        adapter.check_format(fmt)
        if leaves[layer, expert] != {"gate_proj", "up_proj", "down_proj"}:
            raise ValueError(f"missing projection in layer {layer}, expert {expert}")
        if "weight" in fields:
            # Block FP8 and MXFP8 use the same keys but incompatible scale encodings.
            weights = group["weights"]
            block = fmt == "fp8_block"
            strategy = "block" if block else "group"
            if weights.get("num_bits") != 8 or weights.get("strategy") != strategy:
                raise ValueError(f"invalid {fmt} weight scheme: {module}")
            key = module + ".weight_scale"
            scales[index[key]][key] = "F32" if block else "U8"
    for shard, entries in scales.items():
        with safe_open(path / shard, framework="pt") as f:
            for key, dtype in entries.items():
                if f.get_slice(key).get_dtype() != dtype:
                    raise ValueError(f"scale encoding disagrees with metadata: {key}")
    if not formats:
        raise ValueError(f"{path}: no split routed experts")
    return config, index, formats


def shard_plan(index):
    by_shard = defaultdict(set)
    for key, shard in index.items():
        match = EXPERT_KEY.fullmatch(key)
        by_shard[shard].add(int(match[1]) if match else None)
    return by_shard


def selected_keys(index, selected):
    keys = defaultdict(set)
    for key, shard in index.items():
        match = EXPERT_KEY.fullmatch(key)
        if match and int(match[1]) in selected:
            keys[shard].add(key)
    return keys


def write_mixed_shard(base, donor, out, keep, take):
    """HF shards may contain multiple expert layers as well as attention weights."""
    from safetensors import safe_open
    from safetensors.torch import save_file

    with safe_open(base, framework="pt") as src, safe_open(donor, framework="pt") as other:
        tensors = {k: src.get_tensor(k) for k in keep}
        tensors.update({k: other.get_tensor(k) for k in take})
        save_file(tensors, out, metadata=src.metadata())


def merged_config(base, config, donor, index, selected):
    """Rebuild targets from the actual modules; groups can span Linear, MTP and experts."""
    from angelslim.compressor.quant.ckpt_convert.convert import Layout
    from angelslim.compressor.quant.ckpt_convert.export import build_cs_config

    runtime = Layout(str(base)).runtime_name
    qc = config["quantization_config"]
    quantized, schemes = {}, {}
    for key in index:
        if not key.endswith(".weight_scale"):
            continue
        module = key.removesuffix(".weight_scale")
        match = EXPERT_KEY.fullmatch(key)
        switching = match and int(match[1]) in selected
        meta = donor["quantization_config"] if switching else qc
        group, spec = matching_group(meta, runtime(module))
        name = "splice_" + group if switching else group
        scheme = dict(spec)
        scheme.pop("targets")
        scheme.setdefault("format", meta["format"])
        if switching and scheme["format"] != "mxfp8-quantized":
            raise ValueError(f"donor is not MXFP8: {module}")
        schemes[name] = scheme
        quantized[module] = name
    plain = {key.removesuffix(".weight") for key in index if key.endswith(".weight")}
    new_qc = build_cs_config(quantized, plain - quantized.keys(), qc["ignore"], schemes, runtime)
    config["quantization_config"] = new_qc
    if "quantization_config" in (config.get("text_config") or {}):
        config["text_config"]["quantization_config"] = new_qc
    return config


def splice(base, donor, selection, out, copy=False, max_fallback_layers=None, *, run_dir=None):
    from angelslim.compressor.quant.ckpt_convert.export import _copy_aux

    if out.exists() or out.is_relative_to(base) or out.is_relative_to(donor):
        raise ValueError("choose a fresh output directory outside both checkpoints")
    if run_dir is not None:
        # Identical architectures and shard plans do not imply identical source weights.
        sources = set()
        for path in (base, donor):
            manifest = read_json(run_dir / path.parent.name / "manifest.json")
            if manifest["ckpt_id"] != model_id(path):
                raise ValueError(f"checkpoint does not match the quantization manifest: {path}")
            sources.add(manifest["inputs"]["model_id"])
        if len(sources) != 1 or not all(sources):
            raise ValueError("cannot splice checkpoints from different base models")
    config, a, formats = inspect_checkpoint(base)
    other, b, donor_formats = inspect_checkpoint(donor)
    for key in ("model_type", "num_hidden_layers", "hidden_size", "vocab_size", "text_config"):
        left, right = config.get(key), other.get(key)
        if key == "text_config":
            left, right = dict(left or {}), dict(right or {})
            left.pop("quantization_config", None)
            right.pop("quantization_config", None)
        if left != right:
            raise ValueError(f"different source architectures: {key}")
    selected = set() if selection == "none" else layers(selection, set(formats))
    existing = {i for i, fmt in formats.items() if fmt == "mxfp8"}
    budget = detect(config, a).budget(len(formats), maximum=max_fallback_layers)
    if existing & selected or len(existing | selected) > budget:
        raise ValueError(f"select new expert layers within the total budget of {budget} layers")
    if any(donor_formats.get(i) != "mxfp8" for i in selected):
        raise ValueError("every requested donor layer must be MXFP8")
    plan = shard_plan(a)
    if plan != shard_plan(b):
        raise ValueError("shard plans differ")
    remove, take = selected_keys(a, selected), selected_keys(b, selected)

    def modules(keys):
        return {(shard, k.rsplit(".", 1)[0]) for shard, names in keys.items() for k in names}

    if modules(remove) != modules(take):
        raise ValueError("the selected shards have different experts or projections")
    merged = {k: s for k, s in a.items() if k not in remove.get(s, ())}
    keep = defaultdict(set)
    for key, shard in merged.items():
        if shard in take:
            keep[shard].add(key)
    for shard, names in take.items():
        merged.update(dict.fromkeys(names, shard))
    result = merged_config(base, config, other, merged, selected)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp)
        for shard in plan:
            if shard in keep:
                write_mixed_shard(
                    base / shard, donor / shard, folder / shard, keep[shard], take[shard]
                )
                continue
            src = (donor if shard in take else base) / shard
            (shutil.copyfile if copy else os.link)(src, folder / shard)
        _copy_aux(str(base), str(folder))
        write_json(folder / INDEX, {"metadata": {}, "weight_map": merged})
        write_json(folder / "config.json", result)
        inspect_checkpoint(folder)
        folder.rename(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["trunk"], default="trunk")
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--from", required=True, dest="donor", type=Path)
    parser.add_argument("--layers", required=True, help="layer IDs or 'none' for a control")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path, help="verify both checkpoints against this run")
    parser.add_argument("--max-fallback-layers", type=int, help="total expert layer budget")
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--copy", action="store_true", help="copy across filesystems")
    storage.add_argument("--hardlink", action="store_true", help="link unmixed shards (default)")
    args = parser.parse_args()
    try:
        splice(
            args.base.resolve(),
            args.donor.resolve(),
            args.layers,
            args.out.resolve(),
            args.copy,
            args.max_fallback_layers,
            run_dir=args.run_dir,
        )
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
