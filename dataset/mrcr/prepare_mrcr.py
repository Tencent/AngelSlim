# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Render OpenAI MRCR chats with the local tokenizer, without truncation."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import data_utils as common  # noqa: E402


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


def _messages(prompt, prefix):
    messages = json.loads(prompt) if isinstance(prompt, str) else prompt
    if not isinstance(messages, list) or not messages:
        raise ValueError("prompt must encode a nonempty array of chat messages")
    result = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant", "system"):
            raise ValueError("invalid chat message")
        result.append({"role": msg["role"], "content": common.text(msg.get("content"), "content")})
    if result[-1]["role"] != "user" or prefix not in result[-1]["content"]:
        raise ValueError("prompt must end with the user's prefix request")
    return result


def _mrcr(row, args, tokenizer, encoder, options):
    if "turns" in row:
        # The single turn holds the original JSON conversation, not a rendered chat.
        prompt, answer = common.question_fields(row, "mrcr")
        row = {
            k: v
            for k, v in row.items()
            if k not in ("question_id", "category", "source_row", "turns", "reference")
        }
        row.update(prompt=prompt, answer=answer)
    needles = row["n_needles"]
    if type(needles) is not int or needles not in common.MRCR_NEEDLES:
        raise ValueError(f"n_needles must be one of {common.MRCR_NEEDLES}")
    if args.needles and needles not in args.needles:
        return None
    prefix = common.text(row["random_string_to_prepend"], "random_string_to_prepend")
    answer = common.text(row["answer"], "answer")
    messages = _messages(row["prompt"], prefix)
    if encoder is not None:
        total = sum(len(encoder.encode(m["content"])) for m in messages)
        total += len(encoder.encode(answer))
        if args.length_bin and common.mrcr_length_bin(total) not in args.length_bin:
            return None

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, **options
    )
    common.text(prompt, "rendered chat prompt")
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
        if args.length_bin and common.mrcr_length_bin(total) not in args.length_bin:
            return None
    capacity = common.context_limit(args.hf, tokenizer, args.max_model_len)
    if n_prompt + args.max_gen_toks > capacity or n_answer > args.max_gen_toks:
        raise ValueError(
            f"prompt={n_prompt}, answer={n_answer} tokens do not fit "
            f"context={capacity} with --max-gen-toks {args.max_gen_toks}"
        )
    item = {
        **row,
        "id": common.sample_id(row.get("id", prefix)),
        "benchmark": "mrcr",
        "prompt": prompt,
        "prefix": prefix,
        "prompt_tokens": n_prompt,
        "token_hash": common.token_hash(tokens),
        "answer_tokens": n_answer,
        "bin_tokens": total,
        "length_bin": common.mrcr_length_bin(total),
        "length_source": "o200k_base" if encoder is not None else "hf_chat",
    }
    return (item,)


def prepare_mrcr(args: argparse.Namespace) -> Path:
    if args.max_model_len <= args.max_gen_toks:
        raise ValueError("--max-model-len must exceed --max-gen-toks")
    if args.o200k_base and args.o200k_base.resolve() == args.output.resolve():
        raise ValueError("output must not overwrite the vocabulary")
    tokenizer = common.load_tokenizer(args.hf)
    options = common.chat_options(args.hf, args.no_thinking)
    encoder = _o200k(args.o200k_base) if args.o200k_base else None
    with common.staged_output(args.output) as path:
        with path.open("w", encoding="utf-8") as stream:
            count = common.write_rows(
                args, lambda row: _mrcr(row, args, tokenizer, encoder, options), stream
            )
    print(f"{args.output}: {count} MRCR items (chat template already applied)")
    return args.output


def add_arguments(parser):
    parser.add_argument("--input", type=Path, required=True, nargs="+", help="local exports")
    parser.add_argument("--limit", type=common.positive_int, help="first N selected records")
    parser.add_argument("--output", type=Path, required=True, help="JSONL file")
    parser.add_argument("--hf", type=Path, required=True, help="local chat tokenizer directory")
    parser.add_argument("--max-model-len", type=common.positive_int, required=True)
    parser.add_argument("--max-gen-toks", type=common.positive_int, required=True)
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="request no_think on HY V4 VL or enable_thinking=False on other templates",
    )
    parser.add_argument("--needles", type=int, nargs="+", choices=common.MRCR_NEEDLES)
    parser.add_argument(
        "--length-bin",
        nargs="+",
        choices=("lt4k", *common.MRCR_BINS, "gt1m"),
        help="prompt + answer bins; uses rendered HF tokens unless --o200k-base is set",
    )
    parser.add_argument("--o200k-base", type=Path, help="local o200k_base.tiktoken for bins")
    parser.set_defaults(handler=prepare_mrcr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return common.run_preparation(parser, argv)


if __name__ == "__main__":
    main()
