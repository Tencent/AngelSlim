#!/usr/bin/env python3
# Copyright 2025 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate actual PTQ inputs before allocating GPUs. Never fetch a model or image."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.autoquant.quant.prepare import jsonl, load_tokenizer  # noqa: E402

IMAGE_SPAN = re.compile(
    r"<｜hy_image▁start[^｜]*｜><｜hy_image▁pad[^｜]*｜><｜hy_image▁end[^｜]*｜>"
)


def image_cost(processor, vision, path):
    """Token count after the HY4 processor expands a single image placeholder."""
    from PIL import Image

    with Image.open(path) as image:
        image.load()
        if hasattr(processor, "get_number_of_image_patches"):
            h, w = processor.get_number_of_image_patches(image.height, image.width, {})
        else:
            features = processor(images=[image.convert("RGB")], return_tensors="pt")
            _, h, w = features["image_grid_thw"][0].tolist()
    merge = vision.get("spatial_merge_size") or getattr(processor, "merge_size", 2)
    newline = int(vision.get("use_image_newline_token", True))
    extra = 2 if vision.get("cat_extra_token") else 0
    return (h // merge) * (w // merge + newline) + extra


def check(
    data,
    model,
    ctx,
    max_images=4,
    vision_budget=8448,
    num_samples=0,
    require_images=False,
    gptq=True,
):
    cfg = json.loads((model / "config.json").read_text(encoding="utf-8"))
    pad = cfg.get("image_token_id")
    tokenizer = load_tokenizer(model)
    processor = None
    sources, costs = Counter(), {}
    digest = hashlib.sha256()
    image_rows, peak, count = 0, 0, 0
    for count, row in enumerate(jsonl(data), 1):
        text, images = row.get("applied_message"), row.get("images", [])
        if not isinstance(text, str) or not text.strip() or not isinstance(images, list):
            raise ValueError(f"row {count}: expected applied_message and optional images[]")
        if "hy_video" in text:
            raise ValueError(f"row {count}: video is not supported")
        if "hy_image▁" in text:
            spans = IMAGE_SPAN.findall(text)
            if len(spans) != len(images) or "hy_image▁" in IMAGE_SPAN.sub("", text):
                raise ValueError(f"row {count}: incomplete or unpaired HY4 image span")
        ids = tokenizer.encode(text, add_special_tokens=False)
        minimum = 16 if gptq and pad is None else 1  # hessian_collect.load_chunks
        if not minimum <= len(ids) <= ctx:
            raise ValueError(f"row {count}: {len(ids)} tokens, expected {minimum}..{ctx}")
        if ids.count(pad) != len(images) or len(images) > max_images:
            raise ValueError(
                f"row {count}: {ids.count(pad)} image pads, {len(images)} images, "
                f"limit {max_images}"
            )
        if images and processor is None:
            from transformers import AutoProcessor

            proc = AutoProcessor.from_pretrained(
                model, local_files_only=True, trust_remote_code=False
            )
            processor = getattr(proc, "image_processor", proc)
        length = len(ids) - len(images)
        for name in images:
            if not isinstance(name, str) or Path(name).name != name or not name:
                raise ValueError(f"row {count}: expected local filename under images/")
            if name not in costs:
                path = data.parent / "images" / name
                costs[name] = image_cost(processor, cfg["vision_config"], path)
                digest.update(hashlib.sha256(path.read_bytes()).digest())
            length += costs[name]
        if length > ctx + vision_budget:
            raise ValueError(f"row {count}: {length} expanded tokens exceed vision budget")
        image_rows += bool(images)
        peak = max(peak, length)
        sources[str(row.get("source", "unknown"))] += 1
        digest.update(json.dumps(row, sort_keys=True).encode())
    if not count or num_samples not in (0, count):
        raise ValueError(f"{count} rows: need nonempty data and num_samples=0 or row count")
    if require_images and not image_rows:
        raise ValueError("multimodal calibration requested but no row contains an image")
    return {
        "rows": count,
        "sources": dict(sources),
        "image_rows": image_rows,
        "images": len(costs),
        "max_tokens": peak,
        "sha256": digest.hexdigest(),
    }


def check_config(config, require_images=False, requirements=None):
    if requirements is None:
        from angelslim.utils.config_parser import SlimConfigParser
        from tools.autoquant.quant.recipe import calibration

        requirements = calibration(SlimConfigParser()._get_configs(config).compression_config)
    backend, is_gptq, _ = requirements
    if backend == "none":
        if require_images:
            raise ValueError("data-free recipe cannot satisfy --require-images")
        return {"rows": 0, "sha256": None, "sources": {}, "image_rows": 0}
    dataset = config.get("dataset")
    if not dataset or not dataset.get("data_path"):
        raise ValueError(f"{backend} calibration requires a local dataset.data_path")
    comp = config["compression"]
    args = (comp.get("calibrate") or {}).get("args") or {}
    text_only = args.get("language_model_only", args.get("hy4_text_only", False))
    if text_only and require_images:
        raise ValueError("--require-images conflicts with text-only calibration")
    return check(
        Path(dataset["data_path"]),
        Path(config["model"]["model_path"]),
        dataset["max_seq_length"],
        0 if text_only else args.get("max_images_per_prompt", 4),
        args.get("vision_budget", 8448),
        dataset.get("num_samples", 0),
        require_images,
        is_gptq,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("-c", "--config", type=Path)
    src.add_argument("--data", type=Path)
    parser.add_argument("--hf", type=Path, help="local model (required with --data)")
    parser.add_argument("--ctx", type=int, default=16384)
    parser.add_argument("--max-images-per-prompt", type=int, default=4)
    parser.add_argument("--vision-budget", type=int, default=8448)
    parser.add_argument("--require-images", action="store_true")
    args = parser.parse_args()
    try:
        if args.config:
            cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
            summary = check_config(cfg, args.require_images)
        elif args.hf:
            summary = check(
                args.data,
                args.hf,
                args.ctx,
                args.max_images_per_prompt,
                args.vision_budget,
                require_images=args.require_images,
            )
        else:
            parser.error("give --hf with --data")
        print(json.dumps(summary, indent=2))
    except (OSError, ValueError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
