# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared offline data, tokenization, output and checkpoint identity helpers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import tempfile
from contextlib import contextmanager
from numbers import Real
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


def number(value, label):
    """Validate both fresh metric values and numbers read from saved reports."""
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{label}: expected a finite number, got {value!r}")
    return float(value)


def _sha256(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def linear_transforms(config):
    """Validate the checkpoint's online activation contract before loading weights."""
    if "angelslim_linear_transforms" not in config:
        return None
    spec = config["angelslim_linear_transforms"]
    if not isinstance(spec, dict) or spec.get("file") != "angelslim/linear_transforms.safetensors":
        raise ValueError("invalid AngelSlim linear transform sidecar")
    text(spec.get("model_name"), "linear transform model_name")
    for key in ("architectures", "targets"):
        names = spec.get(key)
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(f"invalid linear transform {key}")
    return spec


def original_config(config):
    """Resolve the original architecture without changing the exported checkpoint."""
    if online := linear_transforms(config):
        return {**config, "architectures": online["architectures"]}
    return config


def model_id(path):
    """Content identity for sidecars and small models; stat large weight sets.

    Copied tokenizer/config mtimes are not stable on all shared filesystems.
    Bound the total amount of weight I/O per check, not the size of each shard.
    """
    path = Path(path).resolve()
    config = read_json(path / "config.json")
    sidecars, weights = [], []
    if online := linear_transforms(config):
        sidecars.append((online["file"], _sha256(path / online["file"])))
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


def text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty text for {field}")
    return value


def sample_id(value):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError("invalid id")
    return str(value)


def question_fields(row, category, *, has_reference=True):
    """Read one AngelSlim question without joining its reference to the user turn."""
    if row.get("category") != category:
        raise ValueError(f"expected category {category!r}, got {row.get('category')!r}")
    sample_id(row.get("question_id"))
    turns = row.get("turns")
    if not isinstance(turns, list) or len(turns) != 1:
        raise ValueError("expected exactly one turn per evaluation question")
    prompt = text(turns[0], "turns[0]")
    if not has_reference:
        return prompt, None
    reference = row.get("reference")
    if not isinstance(reference, list) or len(reference) != 1:
        raise ValueError("expected one reference per evaluation question")
    return prompt, text(reference[0], "reference[0]")


def local_rows(path):
    if not path.is_file():
        raise ValueError(f"expected a local file: {path}")
    if path.suffix == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix == ".json":
        with path.open(encoding="utf-8") as stream:
            rows = json.load(stream)
        if isinstance(rows, dict):
            rows = rows.get("data")
        if not isinstance(rows, list):
            raise ValueError(f"{path}: expected a JSON array or a data array")
        yield from rows
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq

        # One MRCR prompt can exceed 5 MB. Never materialize a shard as a table.
        with path.open("rb") as stream:
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=1):
                yield from batch.to_pylist()
    else:
        raise ValueError(f"{path}: expected .csv, .json, .jsonl or .parquet")


@contextmanager
def staged_output(path):
    """Publish a single file or a whole prompt/gold directory with one rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "out"
        yield staged
        staged.replace(path)


def write_rows(args, convert, *streams):
    output = args.output.resolve()
    if any(path.resolve() == output for path in args.input):
        raise ValueError("output must not overwrite the source")
    seen = set()
    for path in args.input:
        for index, row in enumerate(local_rows(path), 1):
            try:
                if not isinstance(row, dict):
                    raise ValueError("expected an object")
                records = convert(row)
                if records is None:  # Explicit needle or length selection only.
                    continue
                uid = records[0]["id"]
                if uid in seen:
                    raise ValueError(f"duplicate id {uid!r}")
                seen.add(uid)
                for stream, record in zip(streams, records, strict=True):
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            except (KeyError, ValueError, TypeError, OSError) as exc:
                raise ValueError(f"{path}: row {index}: {exc}") from exc
            if len(seen) == args.limit:
                return len(seen)
    if not seen:
        raise ValueError("no rows selected")
    return len(seen)


def load_tokenizer(path):
    if not path.is_dir():
        raise ValueError("--hf must be a local tokenizer directory")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(path.resolve()), local_files_only=True, trust_remote_code=False
    )


def token_hash(tokens):
    # The rendered-task format hashes the default JSON representation, including spaces.
    return hashlib.sha256(json.dumps(list(tokens)).encode()).hexdigest()


def chat_options(model, no_thinking):
    """HY V4 defaults to high reasoning effort and ignores enable_thinking."""
    if not no_thinking:
        return {}
    path = model / "config.json"
    if path.is_file():
        config = original_config(read_json(path))
        if config.get("architectures") in (
            ["HYV4VLForConditionalGeneration"],
            ["HYV4FlashForConditionalGeneration"],
            ["HYV4FlashVLForConditionalGeneration"],
        ):
            return {"reasoning_effort": "no_think"}
    return {"enable_thinking": False}


def context_limit(model, tokenizer, requested, *, rope=None):
    """Count against the local checkpoint as well as the tokenizer (which may be unbounded)."""
    limits = [requested, getattr(tokenizer, "model_max_length", None)]
    path = model / "config.json"
    if path.is_file():
        config = read_json(path)
        text = config.get("text_config") or config
        scaling = rope or text.get("rope_parameters") or text.get("rope_scaling") or {}
        if scaling.get("rope_type") == "yarn" and "original_max_position_embeddings" in scaling:
            limits.append(int(scaling["original_max_position_embeddings"] * scaling["factor"]))
        else:
            limits.append(text.get("max_position_embeddings"))
    return min(limit for limit in limits if type(limit) is int and limit > 0)


def run_preparation(parser, argv=None):
    """Use the same source protection for standalone scripts and the combined CLI."""
    args = parser.parse_args(argv)
    try:
        # Multi-shard converters also check every source in write_rows.
        source = getattr(args, "input", None)
        if isinstance(source, Path) and source.resolve() == args.output.resolve():
            raise ValueError("output must not overwrite the source")
        return args.handler(args)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with staged_output(path) as target:
        with target.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def load_json_records(path: Path) -> list[dict]:
    rows = list(local_rows(path))
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: expected JSON objects")
    return rows


def load_hf_rows(
    dataset_id: str, split: str, allow_downloads: bool, *, revision: str
) -> list[dict]:
    if not allow_downloads:
        raise ValueError("pass --allow-downloads to load a Hugging Face dataset id")
    from datasets import load_dataset

    table = load_dataset(dataset_id, split=split, revision=revision)
    return [dict(row) for row in table]


LETTERS = "ABCDEFGHIJ"
SUFFIX = "The correct answer is ("


def choice_record(task, uid, question, subject, options, index):
    if (
        not isinstance(options, list)
        or not 3 <= len(options) <= len(LETTERS)
        or not all(isinstance(o, str) and o.strip() for o in options)
        or type(index) is not int
        or not 0 <= index < len(options)
    ):
        raise ValueError("invalid options or answer index")
    question = text(question, "question")
    choices = "\n".join(f"{LETTERS[i]}. {option}" for i, option in enumerate(options))
    return {
        "id": sample_id(uid),
        "subject": text(subject, "category"),
        "benchmark": task,
        "option_count": len(options),
        "answer": LETTERS[index],
        "prompt": f"Choose the correct option.\n{question}\n{choices}",
    }


def validate_letters(tokenizer, count):
    prefix = tokenizer.encode(SUFFIX, add_special_tokens=False)
    for letter in LETTERS[:count]:
        ids = tokenizer.encode(SUFFIX + letter, add_special_tokens=False)
        if ids[:-1] != prefix or tokenizer.decode(ids[-1:]) != letter:
            raise ValueError(f"{letter} is not one token after the answer prefix")


MRCR_NEEDLES = (2, 4, 8)
MRCR_BINS = ("8k", "16k", "32k", "64k", "128k", "256k", "512k", "1m")


def mrcr_length_bin(tokens):
    if tokens < 4096:
        return "lt4k"
    for power, name in enumerate(MRCR_BINS, 13):
        if tokens <= 2**power:
            return name
    return "gt1m"


def check_puzzle_url(url):
    # ppbench expects a puzz.link encoding and opens it in its local JS engine.
    if not isinstance(url, str) or not re.fullmatch(
        r"https?://puzz\.link/p\?[a-z0-9]+/[a-zA-Z0-9./_~+!%:=,-]+", url
    ):
        raise ValueError("expected a canonical puzz.link puzzle URL")


def load_puzzle(url):
    """Open a fresh board with the optional local ppbench engine."""
    check_puzzle_url(url)
    from ppbench import Puzzle

    return Puzzle.from_url(url)
