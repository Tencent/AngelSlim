#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Preflight, calibrate and export one or more local PTQ or PTQWeightOnly candidates."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(ROOT))

from evaluation.data_utils import digest, model_id, read_json, write_json  # noqa: E402
from evaluation.vllm_options import determinism  # noqa: E402
from tools.autoquant import expctl  # noqa: E402
from tools.autoquant.quant import genconfig, recipe  # noqa: E402
from tools.autoquant.quant.adapters.base import EXPERT  # noqa: E402
from tools.autoquant.quant.prepare import jsonl  # noqa: E402


def check_config(config, require_images=False, requirements=None):
    if requirements is None:
        from angelslim.utils.config_parser import SlimConfigParser

        requirements = recipe.calibration(
            SlimConfigParser()._get_configs(config).compression_config
        )
    backend = requirements[0]
    if backend == "none":
        if require_images:
            raise ValueError("data-free recipe cannot satisfy --require-images")
        return {"rows": 0, "sha256": None, "sources": {}, "image_rows": 0}
    dataset = config.get("dataset")
    if not dataset or not dataset.get("data_path"):
        raise ValueError(f"{backend} calibration requires a local dataset.data_path")
    args = (config["compression"].get("calibrate") or {}).get("args") or {}
    if args.get("language_model_only", args.get("hy4_text_only", False)) and require_images:
        raise ValueError("--require-images conflicts with text-only calibration")
    data = Path(dataset["data_path"])
    sources, seen_images, sha = Counter(), set(), hashlib.sha256()
    image_rows, count = 0, 0
    for count, row in enumerate(jsonl(data), 1):
        text = row.get("applied_message") or row.get("text")
        images = row.get("images", [])
        if not isinstance(text, str) or not text.strip() or not isinstance(images, list):
            raise ValueError(f"row {count}: expected text and optional images[]")
        for name in images:
            if not isinstance(name, str) or Path(name).name != name or not name:
                raise ValueError(f"row {count}: expected local filename under images/")
            if name not in seen_images:
                sha.update(hashlib.sha256((data.parent / "images" / name).read_bytes()).digest())
                seen_images.add(name)
        image_rows += bool(images)
        sources[str(row.get("source", "unknown"))] += 1
        sha.update(json.dumps(row, sort_keys=True).encode())
    num_samples = dataset.get("num_samples", 0)
    if not count or num_samples not in (0, count):
        raise ValueError(f"{count} rows: need nonempty data and num_samples=0 or row count")
    if require_images and not image_rows:
        raise ValueError("multimodal calibration requested but no row contains an image")
    return {
        "rows": count,
        "sources": dict(sources),
        "image_rows": image_rows,
        "images": len(seen_images),
        "sha256": sha.hexdigest(),
    }


def stage(run, name, status, note="", **paths):
    """Use the same locked journal as the CLI without spawning a process per stage."""
    print(expctl.record(run, name, status, note, **paths), flush=True)


def runtime_versions():
    versions = {}
    for package in ("torch", "transformers", "vllm"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def preflight(path, require_images):
    from angelslim.utils.config_parser import SlimConfigParser

    text = path.read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    model = Path(cfg["model"]["model_path"]).resolve()
    index = genconfig.model_keys(model)
    adapter = recipe.profile(model, index)
    # A copied PTQ YAML needs the same topology protections and hook selection
    # as a generated candidate. Never rewrite the user's template or run copy.
    adapter.prepare(cfg, index)
    genconfig.configure_collection(cfg, adapter)
    config = SlimConfigParser()._get_configs(cfg, config_dir=str(path.parent))
    save = Path(config.global_config.save_path).resolve()
    if save.name != path.stem or save.is_relative_to(model) or model.is_relative_to(save):
        raise ValueError("save_path must be <save_root>/<variant>, separate from the input model")
    comp = config.compression_config
    calib = comp.calibrate
    for shard in set(index.values()):
        if Path(shard).name != shard or not (model / shard).is_file():
            raise ValueError(f"missing or invalid input shard: {shard}")
    hits, experts, fallback = genconfig.verify(cfg, index)
    requirements = recipe.calibration(comp)
    backend, collect_h, collect_moe = requirements
    if backend == "vllm":
        if calib.backend != "vllm" or calib.distributed_executor_backend != "mp":
            raise ValueError("local search requires vllm calibration with the mp executor")
        if calib.stats_dir or calib.hessian_dir or calib.skip_weight_loading:
            raise ValueError("do not override cache directories or use dummy weights")
        if os.environ.get("VLLM_MOE_ONLINE_SMOOTH_PATH"):
            raise ValueError("unset VLLM_MOE_ONLINE_SMOOTH_PATH for the BF16 reference")
    data = check_config(cfg, require_images, requirements)
    # A change to the Linear selection or scale grid can reuse H if the
    # template still uses the same collection hooks and inputs.
    inputs = {
        "model_id": model_id(model),
        "collector": backend,
        "dataset": cfg.get("dataset"),
        "calibrate": cfg["compression"].get("calibrate"),
        "data": data,
        "collect_hessian": collect_h,
        "collect_moe_stats": collect_moe,
        "min_tokens_factor": os.getenv("VLLM_HESSIAN_MIN_TOKENS_FACTOR", "2"),
        "runtime": runtime_versions(),
    }
    if backend == "vllm":
        inputs["determinism"] = determinism()
        if not collect_h and not adapter.vision:
            # Do not reuse activation statistics collected from decoded padding.
            inputs["text_input"] = "masked_token_ids"
        if calib.args.get("language_model_only") and adapter.text_model_check:
            inputs["model_check"] = adapter.text_model_check
        # Only BF16 statistics are shared. Fit each transform in its own run directory.
        runtime = inputs["calibrate"]
        args = {k: v for k, v in runtime["args"].items() if k not in ("smooth", "r1_rot")}
        inputs["calibrate"] = {**runtime, "args": args}
    key = digest(inputs)
    formats = {g: item["format"] for g, item in comp.quantization.config_groups.items()}
    expert_formats = {
        match[1]: formats[group]
        for group, names in hits.items()
        if group in formats
        for name in names
        if (match := EXPERT.fullmatch(name))
    }
    manifest = {
        "variant": path.stem,
        "family": adapter.family,
        "model_type": adapter.model_type,
        "is_moe": adapter.moe,
        "is_vlm": adapter.vision,
        "pipeline": comp.name[0],
        "method": comp.quantization.name,
        "config_path": str(path),
        "model_path": str(model),
        "ckpt_path": str(save / "out"),
        "fingerprint": digest([text, key]),  # preserve group order
        "cache_dir": str(save.parent / ".calibration" / key) if backend == "vllm" else None,
        "inputs": inputs,
        "group_hits": {k: len(v) for k, v in hits.items()},
        "formats": formats,
        "expert_formats": expert_formats,
        "expert_layers": sorted(experts),
        "fallback_layers": sorted(fallback),
    }
    if (
        manifest["pipeline"] == "PTQ"
        and manifest["method"] == "fp8_dynamic"
        and comp.quantization.save_name == "fp8"
        and adapter.family == "glm"
        and not adapter.moe
    ):
        # Native HF PTQ has no shard-level conversion records. Verify the
        # original projection names, including GLM-4's fused gate_up_proj.
        manifest["fp8_targets"] = sorted(hits["fp8_dynamic"])
    return config, manifest


def bind_cache(config, folder):
    from angelslim.compressor.quant.ckpt_convert import needs_hessian

    comp = config.compression_config
    calib = comp.calibrate
    calib.stats_dir = str(folder / "stats")
    if needs_hessian(comp.quantization):
        calib.hessian_dir = str(folder / "hessian")
    calib.args = {**calib.args, "image_embeds_dir": str(folder / "image_embeds")}


def collect(config, inputs, folder):
    import torch

    from angelslim.compressor.quant.ckpt_convert import run_calibration
    from angelslim.compressor.quant.vllm_calib.llm import flatten_angelslim_yaml

    calib = config.compression_config.calibrate
    tp = calib.tp_size
    if torch.cuda.device_count() < tp:
        raise RuntimeError(f"need {tp} visible GPUs; adjust calibrate.tp_size or allocation")
    # Both subprocesses re-read -c. Use the exact resolved inputs used for the
    # cache key, including any derived Hessian filter and checked HF overrides.
    model = Path(config.model_config.model_path).resolve()
    options = flatten_angelslim_yaml(
        {
            "model": {"model_path": str(model)},
            "dataset": inputs["dataset"],
            "compression": {"calibrate": inputs["calibrate"]},
        }
    )
    path = folder / "collector.yaml"
    path.write_text(yaml.safe_dump(options), encoding="utf-8")
    if not options.get("language_model_only") and read_json(model / "config.json").get(
        "vision_config"
    ):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "angelslim.compressor.quant.vllm_calib.image_embeds",
                "-c",
                str(path),
                "--image-embeds-dir",
                str(folder / "image_embeds"),
            ],
            cwd=ROOT,
            check=True,
        )
    bind_cache(config, folder)
    run_calibration(config, str(path), model_check=inputs.get("model_check"), fit_plan=False)


def check_cache(folder, inputs):
    if inputs["collect_hessian"]:
        from angelslim.compressor.quant.vllm_calib.hessian_collect import (
            hessian_weighting,
        )

        meta = read_json(folder / "hessian/hessian_meta.json")
        if meta.get("weighting", {}) != hessian_weighting(inputs["calibrate"]["args"]):
            raise ValueError("cached Hessian weighting differs from the recipe")
        if not meta["groups"] or any(
            not (folder / "hessian" / g["file"]).is_file() for g in meta["groups"].values()
        ):
            raise ValueError(f"missing Hessians in {folder}")
    if inputs["collect_moe_stats"]:
        if not read_json(folder / "stats/moe_expert_stats.json"):
            raise ValueError(f"empty expert statistics in {folder}")
        if inputs["calibrate"]["args"].get("enable_mtp"):
            if not read_json(folder / "stats/mtp_moe_expert_stats.json"):
                raise ValueError(f"empty MTP statistics in {folder}")


def calibrate(config, manifest):
    from angelslim.compressor.quant.ckpt_convert import run_smoothing, smoothing_options

    cache = Path(manifest["cache_dir"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not cache.exists():
            # Never publish a partial cache: the underlying pipeline otherwise
            # treats the mere presence of metadata files as a cache hit.
            with TemporaryDirectory(dir=cache.parent) as tmp:
                folder = Path(tmp)
                collect(config, manifest["inputs"], folder)
                check_cache(folder, manifest["inputs"])
                folder.rename(cache)
        else:
            check_cache(cache, manifest["inputs"])
    bind_cache(config, cache)
    if smoothing_options(config):
        # Pass the resolved recipe, including group order and any text-only overrides.
        comp = config.compression_config
        recipe = {
            "model": {"name": config.model_config.name, "model_path": manifest["model_path"]},
            "dataset": manifest["inputs"]["dataset"],
            "compression": {
                "calibrate": vars(comp.calibrate),
                "quantization": vars(comp.quantization),
            },
        }
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "collector.yaml"
            path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
            run_smoothing(config, str(path), model_check=manifest["inputs"].get("model_check"))


def audit_records(spec, expected):
    """Finalize removes shard records, so count actual GPTQ -> RTN fallbacks first."""
    from angelslim.compressor.quant.ckpt_convert.export import list_shards, record_path

    hits, fallback = Counter(), Counter()
    legacy = spec.legacy
    for shard in list_shards(spec):
        rec = read_json(record_path(spec, shard))
        hits.update(rec["quantized"].values())
        for module, group in rec["quantized"].items():
            if legacy:
                continue  # legacy scales are named after the original weight key
            fmt = spec.config_groups[group]["format"]
            fields = recipe.PACKED_FIELDS.get(fmt, ("weight", "weight_scale"))
            if any(f"{module}.{suffix}" not in rec["index"] for suffix in fields):
                raise ValueError(f"incomplete {fmt} payload for {module}")
        for group, module, reason, n in rec["fallback"]:
            fallback[f"{group}:{module}:{reason}"] += n
    # A fused expert weight expands into multiple outputs; it can never reduce the count.
    missing = [group for group, minimum in expected.items() if hits[group] < minimum]
    if missing:
        raise ValueError(f"export produced too few quantized tensors for {sorted(missing)}")
    return dict(hits), dict(fallback)


def check_export(ckpt, manifest):
    from angelslim.compressor.quant.ckpt_convert.convert import ckpt_keys

    cfg = read_json(ckpt / "config.json")
    nested = (cfg.get("text_config") or {}).get("quantization_config")
    qc = cfg.get("quantization_config") or nested
    if not qc or not qc.get("quant_method") or (nested and nested != qc):
        raise ValueError("missing or conflicting quantization metadata")
    index = ckpt_keys(str(ckpt))
    for shard in set(index.values()):
        if Path(shard).name != shard or not (ckpt / shard).is_file():
            raise ValueError(f"missing or invalid output shard: {shard}")
    if not any(
        k.endswith((".qweight", ".weight_scale", "_scale_inv", ".weight_scale_2")) for k in index
    ):
        raise ValueError(f"no packed weights or quantization scales in {ckpt}")
    if manifest.get("fp8_targets"):
        missing = [
            name
            for name in manifest["fp8_targets"]
            if f"{name}.weight" not in index or f"{name}.weight_scale" not in index
        ]
        if missing:
            raise ValueError(
                f"missing FP8 weight or scale for {len(missing)} targets: {missing[:3]}"
            )
        manifest["quantized_tensors"] = {"fp8_dynamic": len(manifest["fp8_targets"])}
    if manifest["method"] == "mixed":
        if qc["quant_method"] != "compressed-tensors" or not qc.get("config_groups"):
            raise ValueError("expected a compressed-tensors export with active groups")
        # Check actual exported experts, including layer zero on Qwen. Dense
        # exports legitimately have no such keys. The converter splits fused experts.
        layers, projections = set(), {}
        for key in index:
            if not key.endswith(".weight_scale"):
                continue
            module = key.removesuffix(".weight_scale")
            match = EXPERT.fullmatch(module)
            if match:
                if match[2] is None:
                    raise ValueError(f"unsplit quantized expert: {key}")
                fmt = manifest["expert_formats"].get(match[1])
                fields = recipe.PACKED_FIELDS.get(fmt, ("weight", "weight_scale"))
                if not fmt or any(f"{module}.{s}" not in index for s in fields):
                    raise ValueError(f"unexpected expert precision: {module}")
                projections.setdefault((match[1], match[2]), set()).add(match[3])
                layers.add(int(match[1]))
        if any(p != {"gate_proj", "up_proj", "down_proj"} for p in projections.values()):
            raise ValueError("missing expert projection in output checkpoint")
        if sorted(layers) != manifest["expert_layers"]:
            raise ValueError("actual expert coverage does not match candidate YAML")


def native_ptq(path, ckpt, manifest):
    """tools/run.py appends the YAML stem for HF PTQ. Publish only a complete run."""
    with TemporaryDirectory(dir=ckpt.parent) as tmp:
        # New Transformers releases may replace native activations with Hub
        # kernels even for local weights. PTQ must observe the original layers
        # and work without any optional Hub kernel downloads.
        subprocess.run(
            [sys.executable, "tools/run.py", "-c", str(path), "--save-path", tmp],
            cwd=ROOT,
            env={**os.environ, "USE_HUB_KERNELS": "0"},
            check=True,
        )
        staged = Path(tmp) / path.stem
        check_export(staged, manifest)
        staged.rename(ckpt)


def produce(config, manifest, run, resume=False, max_gptq_fallbacks=0):
    from angelslim.compressor.quant.ckpt_convert import (
        convert_checkpoint,
        spec_from_config,
    )

    name = manifest["variant"]
    path, ckpt = Path(manifest["config_path"]), Path(manifest["ckpt_path"])
    record = run / name / "manifest.json"
    if record.parent.is_symlink() or ckpt.is_symlink():
        raise ValueError("refusing to write through a symlinked variant or output directory")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    with (ckpt.parent / ".ptq.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if record.exists():
            old = read_json(record)
            if not resume or old["fingerprint"] != manifest["fingerprint"]:
                raise ValueError("variant already exists; use --resume only with identical inputs")
            if old.get("ckpt_id"):
                if sum((old.get("gptq_fallbacks") or {}).values()) > max_gptq_fallbacks:
                    raise ValueError("completed checkpoint exceeds current GPTQ fallback budget")
                check_export(ckpt, manifest)
                if model_id(ckpt) != old["ckpt_id"]:
                    raise ValueError("completed checkpoint changed on disk")
                print(f"Already quantized: {ckpt}")
                return
        elif ckpt.exists():
            raise ValueError(f"refusing to overwrite an untracked checkpoint: {ckpt}")
        write_json(record, manifest)
        stage(run, name, "pending", config=path, manifest=record)
        try:
            if manifest["cache_dir"]:
                stage(run, name, "calibrating", manifest["cache_dir"])
                calibrate(config, manifest)
            stage(run, name, "quantizing", f"{manifest['pipeline']}: {manifest['method']}")
            if manifest["pipeline"] == "PTQ":
                native_ptq(path, ckpt, manifest)
                manifest["gptq_fallbacks"] = None  # no per-shard conversion records in HF PTQ
                note = "native HF PTQ completed"
            else:
                spec = spec_from_config(config)
                # A refit may select a different basis. Never mix old shards with a new plan.
                convert_checkpoint(
                    spec, stage="quant", skip_existing=resume and not spec.smooth_plan
                )
                hits, fallback = audit_records(spec, manifest["group_hits"])
                manifest.update(quantized_tensors=hits, gptq_fallbacks=fallback)
                write_json(record, manifest)
                if sum(fallback.values()) > max_gptq_fallbacks:
                    raise ValueError(f"GPTQ -> RTN fallback limit exceeded; see {record}")
                convert_checkpoint(spec, stage="finalize")
                check_export(ckpt, manifest)
                note = f"GPTQ -> RTN: {sum(fallback.values())}"
            manifest["ckpt_id"] = model_id(ckpt)
            write_json(record, manifest)
            stage(run, name, "quantized", note, ckpt=ckpt)
        except (Exception, KeyboardInterrupt) as exc:
            stage(run, name, "failed", f"{type(exc).__name__}: {str(exc)[:500]}")
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, nargs="+", required=True)
    parser.add_argument("--run-dir", type=Path, help="defaults to parent of configs/")
    parser.add_argument("--dry-run", action="store_true", help="preflight only, no writes")
    parser.add_argument("--require-images", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-gptq-fallbacks", type=int, default=0)
    args = parser.parse_args()
    if args.max_gptq_fallbacks < 0:
        parser.error("--max-gptq-fallbacks must be nonnegative")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    try:
        for file in args.config:
            path = file.resolve()
            genconfig.check_name(path.stem)
            if not args.run_dir and path.parent.name != "configs":
                parser.error("give --run-dir when the config is outside <run_dir>/configs/")
            run = (args.run_dir or path.parent.parent).resolve()
            config, manifest = preflight(path, args.require_images)
            if args.dry_run:
                print(json.dumps(manifest, indent=2))
            else:
                produce(config, manifest, run, args.resume, args.max_gptq_fallbacks)
    except (
        KeyError,
        TypeError,
        OSError,
        ValueError,
        RuntimeError,
        re.error,
        subprocess.CalledProcessError,
        yaml.YAMLError,
    ) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
