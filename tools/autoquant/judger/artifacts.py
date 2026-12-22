# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small, dependency-free helpers shared by the local scoring and evaluation CLIs."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from contextlib import contextmanager
from pathlib import Path


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


@contextmanager
def atomic_output(path):
    """Never expose a half-written score or cache to a concurrent reader."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            yield stream
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def write_json(path, obj):
    with atomic_output(path) as stream:
        text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write((text + "\n").encode())


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def variant_name(name):
    if not name or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
        raise ValueError(f"expected a single variant name, got {name!r}")
    return name


def _sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def model_id(path):
    """Content identity for sidecars and small models; stat large weight sets.

    Copied tokenizer/config mtimes are not stable on all shared filesystems.
    Bound the total amount of weight I/O per check, not the size of each shard.
    """
    path = Path(path).resolve()
    config = read_json(path / "config.json")
    sidecars, weights = [], []
    for f in sorted(path.iterdir()):
        if not f.is_file() or f.name == "config.json":
            continue
        if f.suffix in (".safetensors", ".bin"):
            stat = f.stat()
            weights.append((f.name, stat.st_size, stat.st_mtime_ns))
        elif f.suffix in (".json", ".model", ".jinja", ".tiktoken") or f.name in (
            "merges.txt",
            "vocab.txt",
        ):
            sidecars.append((f.name, _sha256(f)))
    if sum(size for _, size, _ in weights) <= 2 * 1024**3:
        weights = [(name, _sha256(path / name)) for name, _, _ in weights]
    return digest([str(path), config, sidecars, weights])
