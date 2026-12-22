# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Freeze local JSONL validation examples into the exact token sequences used for KL."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.autoquant.judger.artifacts import atomic_output  # noqa: E402


def validation_path(path):
    path = Path(path)
    if path.is_dir():
        if not (path / "val.jsonl").exists() and (path / "val32.jsonl").exists():
            return path / "val32.jsonl"
        return path / "val.jsonl"
    return path


def records(path, source=None):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            topic = source or row.get("source") or row.get("data_source") or Path(path).stem
            uid = row.get("id", number)
            if not isinstance(topic, str) or not topic.strip() or uid is None or not str(uid):
                raise ValueError(f"{path}:{number}: invalid source or id")
            yield (topic, str(uid)), row


def token_ids(row, tokenizer):
    if row.get("images") or row.get("videos"):
        raise ValueError("KL uses text tokens only; do not discard media inputs silently")
    if "input_ids" in row:
        ids = row["input_ids"]
    else:
        if tokenizer is None:
            raise ValueError("expected input_ids; use build_val_set.py with --model for text")
        if "messages" in row:
            for message in row["messages"]:
                content = message.get("content")
                if isinstance(content, list) and any(p.get("type") != "text" for p in content):
                    raise ValueError("KL validation supports text-only conversations")
            text = tokenizer.apply_chat_template(
                row["messages"], tokenize=False, add_generation_prompt=False
            )
        else:
            text = row.get("text") or row.get("applied_message")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("expected non-empty text, messages, or input_ids")
        ids = tokenizer.encode(text, add_special_tokens=False)
    if not isinstance(ids, list) or len(ids) < 2 or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError("input_ids must contain at least two non-negative integer tokens")
    return ids


def load_validation(path, limit=None):
    samples = []
    seen = set()
    for key, row in records(validation_path(path)):
        if key in seen:
            raise ValueError(f"duplicate validation (source, id): {key}")
        seen.add(key)
        samples.append({"source": key[0], "id": key[1], "input_ids": token_ids(row, None)})
        if limit and len(samples) == limit:
            break
    if not samples:
        raise ValueError("empty validation set")
    return samples


def build(inputs, out, *, tokenizer=None, per_source=None, seed=0, max_tokens=32767):
    """Reservoir-sample independently within each topic before tokenization."""
    if max_tokens < 2 or (per_source is not None and per_source < 1):
        raise ValueError("--max-tokens must be >= 2 and --per-source must be positive")
    rngs, seen = {}, set()
    groups, counts = defaultdict(list), Counter()
    path = Path(out)
    if path.is_dir() or not path.suffix:
        path /= "val.jsonl"
    for item in inputs:
        label, sep, filename = str(item).partition("=")
        if not sep or Path(item).is_file():
            label, filename = None, str(item)
        if Path(filename).resolve() == path.resolve():
            raise ValueError("validation output must not overwrite the source")
        previous = len(seen)
        for key, row in records(filename, label):
            if key in seen:
                raise ValueError(f"duplicate validation (source, id): {key}")
            seen.add(key)
            source, uid = key
            counts[source] += 1
            bucket = groups[source]
            if per_source is None or len(bucket) < per_source:
                bucket.append((uid, row))
            else:
                if source not in rngs:
                    rngs[source] = random.Random(f"{seed}:{source}")
                idx = rngs[source].randrange(counts[source])
                if idx < per_source:
                    bucket[idx] = (uid, row)
        if len(seen) == previous:
            raise ValueError(f"{filename}: empty validation input")
    if not groups:
        raise ValueError("no validation examples found")
    with atomic_output(path) as stream:
        for source, rows in sorted(groups.items()):
            for uid, row in rows:
                ids = token_ids(row, tokenizer)
                sample = {
                    "source": source,
                    "id": uid,
                    "input_ids": ids[:max_tokens],
                    "tokens_before": len(ids),
                }
                stream.write((json.dumps(sample, ensure_ascii=False) + "\n").encode())
    print(f"{path}: " + ", ".join(f"{s}={len(g)}/{counts[s]}" for s, g in groups.items()))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", "--source", action="append", required=True, metavar="[NAME=]FILE"
    )
    parser.add_argument("--out", required=True, help="JSONL file or directory for val.jsonl")
    parser.add_argument("--model", help="local tokenizer; not needed for input_ids")
    parser.add_argument("--per-source", type=int, help="maximum samples per topic")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=32767)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()
    tokenizer = None
    if args.model:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=args.trust_remote_code
        )
    build(
        args.input,
        args.out,
        tokenizer=tokenizer,
        per_source=args.per_source,
        seed=args.seed,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
