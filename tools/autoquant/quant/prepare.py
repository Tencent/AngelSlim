#!/usr/bin/env python3
# Copyright 2025 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare or mix local AngelSlim PTQ JSONL from text, rollouts or chat messages."""

import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from itertools import islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def write_jsonl(path, rows):
    """An invalid row must not leave a usable-looking partial calibration set."""
    path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        tmp = Path(stream.name)
        try:
            for row in rows:
                counts[row["source"]] += 1
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            if not counts:
                raise ValueError("no calibration rows selected")
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    print(f"{path}: {sum(counts.values())} rows, sources={dict(counts)}")


def load_tokenizer(model):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if not model.is_dir():
        raise ValueError(f"expected a local model directory: {model}")
    try:
        return AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    except (KeyError, ValueError):
        # Some releases ship a tokenizer.json but name a custom tokenizer class.
        if not (model / "tokenizer.json").is_file():
            raise
        return PreTrainedTokenizerFast.from_pretrained(model, local_files_only=True)


def save_image(image, root, out):
    from PIL import Image

    if isinstance(image, str):
        if "://" in image:
            raise ValueError("image URLs are not fetched; supply local images")
        path = root / image
        if not path.is_file():
            path = root / "images" / image
        with Image.open(path) as loaded:
            image = loaded.convert("RGB")
    if not isinstance(image, Image.Image):
        raise ValueError("images must be local paths or decoded dataset images")
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    data = buffer.getvalue()
    name = hashlib.sha256(data).hexdigest() + ".png"
    out.mkdir(parents=True, exist_ok=True)
    if not (out / name).exists():
        (out / name).write_bytes(data)
    return name


def render(row, source, tokenizer, text_field):
    images = row.get("images") or []
    if not isinstance(images, list):
        raise ValueError("images must be an ordered list")
    if not images and row.get("image") is not None:
        images = [row["image"]]

    if source == "auto":
        if row.get("applied_message") or row.get(text_field):
            source = "text"
        elif row.get("messages"):
            source = "sft"
        else:
            source = "rollout"
    if source == "sft":
        if tokenizer is None:
            raise ValueError("messages require --hf with a local chat template")
        messages, embedded = [], []
        image_parts = 0
        for msg in row["messages"]:
            content = msg["content"]
            if isinstance(content, list):
                parts = []
                for part in content:
                    if part.get("type") in ("image", "image_url"):
                        image_parts += 1
                        ref = part.get("image") or part.get("image_url")
                        if ref is not None:
                            embedded.append(ref.get("url") if isinstance(ref, dict) else ref)
                        parts.append({"type": "image"})
                    elif part.get("type") == "text":
                        parts.append(part)
                    else:
                        raise ValueError("only text and image parts are supported")
                content = parts
            messages.append({**msg, "content": content})
        images = images or embedded
        if image_parts and image_parts != len(images):
            raise ValueError("each image part needs a corresponding local image")
        options = {}
        if row.get("reasoning_effort") is not None:
            options["reasoning_effort"] = row["reasoning_effort"]
        text = tokenizer.apply_chat_template(
            messages,
            tools=row.get("tools"),
            tokenize=False,
            add_generation_prompt=False,
            **options,
        )
    elif source == "rollout":
        # Rendered generation prompts already include the assistant prefix.
        text = row["input"] + (row.get("output") or "")
    else:
        text = row.get("applied_message") or row[text_field]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty or non-string calibration text")
    # The VLM loader expands one placeholder per image, not the rollout's pad run.
    text = re.sub(r"(<｜hy_image▁pad[^｜]*｜>)\1+", r"\1", text)
    if "hy_image▁" in text and not images:
        raise ValueError("HY4 image placeholder without local images")
    if "hy_video" in text:
        raise ValueError("video is not supported")
    return text, images


def safe_piece(tokenizer, ids, *, tail=False):
    """Move a token cut inwards if it bisects a multi-byte character."""
    for size in range(len(ids), max(0, len(ids) - 8), -1):
        part = ids[-size:] if tail else ids[:size]
        try:
            decoded = tokenizer.decode(part, clean_up_tokenization_spaces=False)
        except UnicodeDecodeError:
            continue
        if tokenizer.encode(decoded, add_special_tokens=False) == part:
            return decoded, size
    raise ValueError("non-round-tripping token boundary; pre-split text or change --ctx")


def chunks(text, images, tokenizer, ctx, mode, truncate="error", *, ids=None):
    if tokenizer is None:
        yield text
        return
    if ids is None:
        ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= ctx:
        yield text
        return
    if images:
        raise ValueError(f"{len(ids)} tokens exceed --ctx {ctx}; split the image record first")
    if mode != "chunked" and truncate == "error":
        raise ValueError(f"{len(ids)} tokens exceed --ctx {ctx}; use --mode chunked or --truncate")
    if truncate == "head":
        yield safe_piece(tokenizer, ids[:ctx])[0]
        return
    if truncate == "keep-tail":
        if ctx < 2:
            raise ValueError("--ctx too small to keep both head and tail")
        head, n = safe_piece(tokenizer, ids[: (ctx + 1) // 2])
        tail, m = safe_piece(tokenizer, ids[-(ctx - n) :], tail=True)
        # Decode together to respect word separators. BPE may re-tokenize the seam.
        kept = tokenizer.decode(ids[:n] + ids[-m:], clean_up_tokenization_spaces=False)
        if not kept.startswith(head) or not kept.endswith(tail):
            raise ValueError("cannot preserve head and tail; pre-split text or change --ctx")
        if len(tokenizer.encode(kept, add_special_tokens=False)) > ctx:
            raise ValueError("head and tail exceed --ctx after re-encoding")
        yield kept
        return
    # Balance the chunks to avoid tiny tails.
    start = 0
    while start < len(ids):
        remaining = len(ids) - start
        parts = (remaining + ctx - 1) // ctx
        end = start + (remaining + parts - 1) // parts
        decoded, size = safe_piece(tokenizer, ids[start:end])
        yield decoded
        start += size


def pack(rows, tokenizer, ctx):
    """Join whole short rows, never split a row to fill the remaining space."""
    if len(rows) > 1:
        text = "\n".join(row["applied_message"] for row in rows)
        # Token counts need not be additive. On overflow keep the original records.
        if 0 < len(tokenizer.encode(text, add_special_tokens=False)) <= ctx:
            yield {**rows[0], "applied_message": text, "packed_ids": [r["id"] for r in rows]}
            return
    yield from rows


def sample(rows, n, seed):
    """Reservoir sampling bounds memory for long local rollouts."""
    if not n:
        yield from rows
        return
    rng, selected = random.Random(seed), []
    for i, row in enumerate(rows):
        if i < n:
            selected.append(row)
        else:
            j = rng.randrange(i + 1)
            if j < n:
                selected[j] = row
    if len(selected) != n:
        raise ValueError(f"requested {n} records, found only {len(selected)}")
    yield from selected


def inputs(args):
    limit = getattr(args, "limit", None)
    if args.src:
        return sample(islice(jsonl(args.src), limit), args.num_samples, args.seed)
    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    from datasets import DatasetDict, load_dataset, load_from_disk

    if Path(args.dataset).is_dir():
        ds = load_from_disk(args.dataset)
        if isinstance(ds, DatasetDict):
            ds = ds[args.split]
    else:
        ds = load_dataset(args.dataset, args.subset, split=args.split, revision=args.revision)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    if args.num_samples:
        ds = ds.select(random.Random(args.seed).sample(range(len(ds)), args.num_samples))
    return ds


def prepare(args):
    rows = inputs(args)
    tokenizer = load_tokenizer(args.hf) if args.hf else None
    root = args.images_root or (args.src.parent if args.src else Path.cwd())
    default_source = str(args.dataset or args.src.stem)
    truncate = getattr(args, "truncate", "error")
    mixed = args.mode == "mixed"
    separator = len(tokenizer.encode("\n", add_special_tokens=False)) if mixed else 0
    pending, used, truncated = [], 0, 0
    for i, row in enumerate(rows):
        try:
            text, images = render(row, args.source, tokenizer, args.text_field)
            labels = (row.get(k) for k in ("source", "data_source", "topic"))
            source = next((str(s) for s in labels if s not in (None, "")), default_source)
            key = row.get("id", i)
            ids = None
            if mixed:
                ids = tokenizer.encode(text, add_special_tokens=False)
                size = len(ids)
                short = not images and 0 < size < args.ctx
                if pending and (
                    not short or pending[0]["source"] != source or used + size > args.ctx
                ):
                    yield from pack(pending, tokenizer, args.ctx)
                    pending, used = [], 0
                if short:
                    pending.append(
                        {"id": f"{key}:0", "source": source, "applied_message": text, "images": []}
                    )
                    used += size + separator
                    continue
            parts = chunks(text, images, tokenizer, args.ctx, args.mode, truncate, ids=ids)
            for j, part in enumerate(parts):
                names = [save_image(img, root, args.out.parent / "images") for img in images]
                record = {
                    "id": f"{key}:{j}",
                    "source": source,
                    "applied_message": part,
                    "images": names,
                }
                if args.mode != "chunked" and part != text:
                    record["truncated"] = truncate
                    truncated += 1
                yield record
        except (KeyError, ValueError, TypeError, OSError) as exc:
            raise ValueError(f"sample {i}: {exc}") from exc
    if pending:
        yield from pack(pending, tokenizer, args.ctx)
    if truncated:
        print(f"truncated {truncated} text rows with --truncate {truncate}", file=sys.stderr)


def matches(row, where):
    for key, expected in where.items():
        choices = expected if isinstance(expected, list) else [expected]
        value = bool(row.get("images")) if key == "images" else row.get(key)
        if value is None or not any(fnmatchcase(str(value), str(c)) for c in choices):
            return False
    return True


def interleave(buckets):
    """Keep prefixes representative even if a collector reaches its row limit early."""
    sizes = [len(b) for b in buckets]
    total = sum(sizes)
    taken = [0] * len(sizes)
    for k in range(1, total + 1):
        i = max(
            (j for j in range(len(sizes)) if taken[j] < sizes[j]),
            key=lambda j: sizes[j] * k - taken[j] * total,
        )
        yield buckets[i][taken[i]]
        taken[i] += 1


def mix(spec_path, out):
    spec = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    used, buckets = defaultdict(set), []
    for i, pick in enumerate(spec["picks"]):
        path = (spec_path.parent / pick["src"]).resolve()
        if path == out.resolve():
            raise ValueError("mix output must differ from all sources")
        count = pick["n"]
        if not isinstance(count, int) or count < 0:
            raise ValueError("picks[].n must be a nonnegative integer (0 = all)")
        rows = (
            (idx, row)
            for idx, row in enumerate(jsonl(path))
            if idx not in used[path] and matches(row, pick.get("where", {}))
        )
        bucket = []
        for idx, row in sample(rows, count, spec.get("seed", 0) + i):
            if not row.get("applied_message"):
                raise ValueError(f"{path}: run tools/autoquant/quant/prepare.py first")
            used[path].add(idx)
            bucket.append((path, {**row, "source": pick.get("name") or row["source"]}))
        if not bucket:
            raise ValueError(f"no matching data for pick {i}: {path}")
        buckets.append(bucket)

    for path, row in interleave(buckets):
        row["images"] = [
            save_image(img, path.parent / "images", out.parent / "images")
            for img in row.get("images", [])
        ]
        yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--src", type=Path, help="local JSONL")
    src.add_argument("--dataset", help="HF dataset ID or local save_to_disk directory")
    src.add_argument("--mix", type=Path, help="source quotas YAML to interleave prepared JSONL")
    parser.add_argument("--subset")
    parser.add_argument("--revision")
    parser.add_argument("--split", default="train")
    parser.add_argument("--allow-download", action="store_true", help="allow HF dataset download")
    parser.add_argument("--source", choices=("auto", "sft", "rollout", "text"), default="auto")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--images-root", type=Path)
    parser.add_argument("--hf", type=Path, help="local tokenizer for chat/length checks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--limit", type=int, help="read at most this many source records before sampling"
    )
    parser.add_argument("--num-samples", type=int, default=0, help="input rows, 0 = all")
    parser.add_argument("--ctx", "--max-length", type=int, default=16384)
    parser.add_argument(
        "--mode",
        choices=("whole", "chunked", "mixed"),
        default="whole",
        help="whole records (default), split long text, or pack adjacent same-source short text",
    )
    parser.add_argument(
        "--truncate",
        choices=("error", "head", "keep-tail"),
        default="error",
        help="overlong whole/mixed text: fail (default), keep prefix or both ends (~half each)",
    )
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.mix:
        try:
            write_jsonl(args.out, mix(args.mix, args.out))
        except (ValueError, OSError, KeyError, yaml.YAMLError) as exc:
            parser.error(str(exc))
        return
    if args.num_samples < 0 or args.ctx < 1:
        parser.error("--num-samples must be nonnegative and --ctx positive")
    if args.limit is not None and (args.limit < 1 or args.num_samples > args.limit):
        parser.error("--limit must be positive and at least --num-samples")
    if args.mode == "chunked" and args.truncate != "error":
        parser.error("--mode chunked splits all text and cannot be combined with truncation")
    if args.mode != "whole" and not args.hf:
        parser.error(f"--mode {args.mode} requires --hf")
    if args.truncate != "error" and not args.hf:
        parser.error("--truncate requires --hf")
    if args.src and args.src.resolve() == args.out.resolve():
        parser.error("--out must differ from --src")
    try:
        write_jsonl(args.out, prepare(args))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
