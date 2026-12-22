# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare local AA-LCR and OpenAI MRCR exports. No downloads, inference or judges."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import tempfile
from contextlib import contextmanager
from difflib import SequenceMatcher
from pathlib import Path
from unicodedata import normalize

AA_PROMPT = """BEGIN INPUT DOCUMENTS

{documents}

END INPUT DOCUMENTS

Answer the following question using the input documents provided above.

START QUESTION

{question}

END QUESTION
"""

NEEDLES = (2, 4, 8)
BINS = ("8k", "16k", "32k", "64k", "128k", "256k", "512k", "1m")


def _text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected nonempty text for {field}")
    return value


def _id(value):
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError("invalid id")
    return str(value)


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


def _write(args, convert, *streams):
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


def _component(value):
    name = _text(value, "document path component")
    if name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError("expected a single document path component")
    return name


def _document(root, folder, name):
    path = folder / _component(name)
    if not path.is_file():
        # The upstream ZIP has unflagged UTF-8 names (ZIP readers may use CP437)
        # and decomposed accents. Never guess between multiple matching files.
        variants = {normalize(form, name) for form in ("NFC", "NFD")}
        variants |= {s.encode().decode("cp437") for s in variants}
        matches = [folder / s for s in variants if (folder / s).is_file()]
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous document: {path}")
        path = matches[0]
    path = path.resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("document escapes --documents")
    return _text(path.read_text(encoding="utf-8"), name)


def _aa_lcr(row, root):
    uid = _id(row["question_id"])
    question = _text(row["question"], "question")
    answer = row["answer"]
    if isinstance(answer, list):
        answer = ";".join(_text(part, "answer criterion") for part in answer)
    gold = {"id": uid, "question": question, "answer": _text(answer, "answer")}

    folder = root / _component(row["document_category"]) / _component(row["document_set_id"])
    names = row["data_source_filenames"]
    if isinstance(names, str):
        names = names.split(";")
    if not isinstance(names, list) or not names:
        raise ValueError("missing data_source_filenames")
    docs = []
    for i, name in enumerate(names, 1):
        text = _document(root, folder, name)
        docs.append(f"BEGIN DOCUMENT {i}:\n{text}\nEND DOCUMENT {i}")
    prompt = AA_PROMPT.format(documents="\n\n".join(docs), question=question)
    item = {"id": uid, "prompt": prompt, "benchmark": "aa_lcr", "generation_only": True}
    return item, gold


def prepare_aa_lcr(args: argparse.Namespace) -> Path:
    root = args.documents.resolve(strict=True)
    if not root.is_dir() or args.output.exists():
        raise ValueError("aa-lcr needs a document directory and a new output directory")
    with staged_output(args.output) as pack:
        pack.mkdir(mode=0o700)
        with (
            (pack / "prompts.jsonl").open("w", encoding="utf-8") as prompts,
            (pack / "gold.jsonl").open("w", encoding="utf-8") as gold,
        ):
            count = _write(args, lambda row: _aa_lcr(row, root), prompts, gold)
    print(f"{args.output}: {count} AA-LCR prompts (generation only; external judge)")
    return args.output


def mrcr_score(prediction: str, answer: str, prefix: str) -> float:
    """OpenAI's grade(): exact prefix gate, then ratio with default autojunk."""
    _text(prefix, "prefix")
    if not prediction.startswith(prefix):
        return 0.0
    prediction = prediction.removeprefix(prefix)
    answer = answer.removeprefix(prefix)
    return SequenceMatcher(None, prediction, answer).ratio()


def _o200k(path):
    """Offline o200k_base: tiktoken.get_encoding would download on a cache miss."""
    import tiktoken

    if not path.is_file():
        raise ValueError("--o200k-base must be a local vocabulary file")
    data = path.read_bytes()
    # Recipe and vocabulary digest: tiktoken_ext.openai_public.o200k_base.
    expected = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("expected the original o200k_base.tiktoken vocabulary")
    ranks = {base64.b64decode(k): int(v) for k, v in map(bytes.split, data.splitlines())}
    lead = r"[^\r\n\p{L}\p{N}]?"
    upper = r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]"
    lower = r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]"
    suffix = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
    pattern = (
        rf"{lead}{upper}*{lower}+{suffix}|{lead}{upper}+{lower}*{suffix}|"
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    return tiktoken.Encoding(
        "o200k_base",
        pat_str=pattern,
        mergeable_ranks=ranks,
        special_tokens={"<|endoftext|>": 199999, "<|endofprompt|>": 200018},
    )


def _length_bin(tokens):
    if tokens < 4096:
        return "lt4k"
    for power, name in enumerate(BINS, 13):
        if tokens <= 2**power:
            return name
    return "gt1m"


def _tokenizer(path):
    if not path.is_dir():
        raise ValueError("--hf must be a local tokenizer directory")
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        str(path.resolve()), local_files_only=True, trust_remote_code=False
    )


def token_hash(tokens):
    return hashlib.sha256(json.dumps(list(tokens)).encode()).hexdigest()


def chat_options(model, no_thinking):
    """HY V4 defaults to high reasoning effort and ignores enable_thinking."""
    if not no_thinking:
        return {}
    path = model / "config.json"
    if path.is_file():
        config = json.loads(path.read_text(encoding="utf-8"))
        if config.get("architectures") == ["HYV4VLForConditionalGeneration"]:
            return {"reasoning_effort": "no_think"}
    return {"enable_thinking": False}


def context_limit(model, tokenizer, requested, *, rope=None):
    """Count against the local checkpoint as well as the tokenizer (which may be unbounded)."""
    limits = [requested, getattr(tokenizer, "model_max_length", None)]
    path = model / "config.json"
    if path.is_file():
        config = json.loads(path.read_text(encoding="utf-8"))
        text = config.get("text_config") or config
        scaling = rope or text.get("rope_parameters") or text.get("rope_scaling") or {}
        if scaling.get("rope_type") == "yarn" and "original_max_position_embeddings" in scaling:
            limits.append(int(scaling["original_max_position_embeddings"] * scaling["factor"]))
        else:
            limits.append(text.get("max_position_embeddings"))
    return min(limit for limit in limits if type(limit) is int and limit > 0)


def _messages(prompt, prefix):
    messages = json.loads(prompt) if isinstance(prompt, str) else prompt
    if not isinstance(messages, list) or not messages:
        raise ValueError("prompt must encode a nonempty array of chat messages")
    result = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant", "system"):
            raise ValueError("invalid chat message")
        result.append({"role": msg["role"], "content": _text(msg.get("content"), "content")})
    if result[-1]["role"] != "user" or prefix not in result[-1]["content"]:
        raise ValueError("prompt must end with the user's prefix request")
    return result


def _mrcr(row, args, tokenizer, encoder, options):
    needles = row["n_needles"]
    if type(needles) is not int or needles not in NEEDLES:
        raise ValueError(f"n_needles must be one of {NEEDLES}")
    if args.needles and needles not in args.needles:
        return None
    prefix = _text(row["random_string_to_prepend"], "random_string_to_prepend")
    answer = _text(row["answer"], "answer")
    messages = _messages(row["prompt"], prefix)
    if encoder is not None:
        total = sum(len(encoder.encode(m["content"])) for m in messages)
        total += len(encoder.encode(answer))
        if args.length_bin and _length_bin(total) not in args.length_bin:
            return None

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **options
    )
    _text(prompt, "rendered chat prompt")
    # Some templates silently drop turns. Permit trimming at message boundaries.
    pos = 0
    for message in messages:
        content = message["content"].strip()
        start = prompt.find(content, pos)
        if start < 0:
            raise ValueError("chat template dropped or changed message content")
        pos = start + len(content)
    if answer.startswith(prefix) and answer in prompt:
        raise ValueError("prompt contains the prefixed answer")
    tokens = tokenizer.encode(prompt, add_special_tokens=False, truncation=False)
    n_prompt = len(tokens)
    n_answer = len(tokenizer.encode(answer, add_special_tokens=False, truncation=False))
    if encoder is None:
        total = n_prompt + n_answer
        if args.length_bin and _length_bin(total) not in args.length_bin:
            return None
    capacity = context_limit(args.hf, tokenizer, args.max_model_len)
    if n_prompt + args.max_gen_toks > capacity or n_answer > args.max_gen_toks:
        raise ValueError(
            f"prompt={n_prompt}, answer={n_answer} tokens do not fit "
            f"context={capacity} with --max-gen-toks {args.max_gen_toks}"
        )
    item = {
        **row,
        "id": _id(row.get("id", prefix)),
        "benchmark": "mrcr",
        "prompt": prompt,
        "prefix": prefix,
        "prompt_tokens": n_prompt,
        "token_hash": token_hash(tokens),
        "answer_tokens": n_answer,
        "bin_tokens": total,
        "length_bin": _length_bin(total),
        "length_source": "o200k_base" if encoder is not None else "hf_chat",
    }
    return (item,)


def prepare_mrcr(args: argparse.Namespace) -> Path:
    if args.max_model_len <= args.max_gen_toks:
        raise ValueError("--max-model-len must exceed --max-gen-toks")
    if args.o200k_base and args.o200k_base.resolve() == args.output.resolve():
        raise ValueError("output must not overwrite the vocabulary")
    tokenizer = _tokenizer(args.hf)
    options = chat_options(args.hf, args.no_thinking)
    encoder = _o200k(args.o200k_base) if args.o200k_base else None
    with staged_output(args.output) as path:
        with path.open("w", encoding="utf-8") as stream:
            count = _write(args, lambda row: _mrcr(row, args, tokenizer, encoder, options), stream)
    print(f"{args.output}: {count} MRCR items (chat template already applied)")
    return args.output


def _positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def add_parsers(sub):
    aa = sub.add_parser("aa-lcr", help="AA-LCR -> offline prompts and separate gold")
    aa.add_argument("--documents", type=Path, required=True, help="parent of category folders")
    aa.add_argument("--output", type=Path, required=True, help="new output directory")
    aa.set_defaults(handler=prepare_aa_lcr)

    mrcr = sub.add_parser("mrcr", help="OpenAI MRCR -> local chat-formatted JSONL")
    mrcr.add_argument("--output", type=Path, required=True, help="JSONL file")
    mrcr.add_argument("--hf", type=Path, required=True, help="local chat tokenizer directory")
    mrcr.add_argument("--max-model-len", type=_positive, required=True)
    mrcr.add_argument("--max-gen-toks", type=_positive, required=True)
    mrcr.add_argument(
        "--no-thinking",
        action="store_true",
        help="request no_think on HY V4 VL or enable_thinking=False on other templates",
    )
    mrcr.add_argument("--needles", type=int, nargs="+", choices=NEEDLES)
    mrcr.add_argument(
        "--length-bin",
        nargs="+",
        choices=("lt4k", *BINS, "gt1m"),
        help="prompt + answer bins; uses rendered HF tokens unless --o200k-base is set",
    )
    mrcr.add_argument("--o200k-base", type=Path, help="local o200k_base.tiktoken for bins")
    mrcr.set_defaults(handler=prepare_mrcr)
    for parser in (aa, mrcr):
        parser.add_argument("--input", type=Path, required=True, nargs="+", help="local exports")
        parser.add_argument("--limit", type=_positive, help="first N selected records")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_parsers(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
