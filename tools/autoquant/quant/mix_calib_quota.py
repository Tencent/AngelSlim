#!/usr/bin/env python3
# Copyright 2025 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sample and interleave prepared PTQ JSONL sources by explicit quotas."""

import argparse
import sys
from collections import defaultdict
from fnmatch import fnmatchcase
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.autoquant.quant.prepare import (  # noqa: E402
    jsonl,
    sample,
    save_image,
    write_jsonl,
)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        write_jsonl(args.out, mix(args.spec, args.out))
    except (ValueError, KeyError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
