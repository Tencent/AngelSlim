# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate AA-LCR / CritPt answers locally. Never execute responses or submit them."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import vllm_options as model_options  # noqa: E402
from evaluation.data_utils import (  # noqa: E402
    atomic_output,
    chat_options,
    context_limit,
    digest,
    linear_transforms,
    local_rows,
    model_id,
    read_json,
    write_json,
)


def requests(args, tokenizer):
    """Pass only the question as a user message. Check length *after* applying the template."""
    seen = set()
    source = None
    options = chat_options(args.model, args.no_thinking)
    for row in islice(local_rows(args.prompts), args.limit):
        if not isinstance(row, dict) or row.get("generation_only") is not True or "answer" in row:
            raise ValueError("use a generation-only prompts.jsonl, never a gold or scored file")
        benchmark = row.get("benchmark")
        if benchmark not in ("aa_lcr", "critpt") or source not in (None, benchmark):
            raise ValueError("expected a single AA-LCR or CritPt prompt pack")
        source = benchmark
        uid = row.get("id")
        if not isinstance(uid, str) or not uid.strip() or uid in seen:
            raise ValueError("empty or duplicate generation id")
        if benchmark == "critpt" and row.get("problem_id") != uid:
            raise ValueError("CritPt problem ID mismatch")
        seen.add(uid)
        prompt = row["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{uid}: missing prompt")
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **options,
        )
        if prompt.strip() not in rendered:
            raise ValueError(f"{uid}: chat template changed or dropped the question")
        ids = tokenizer.encode(rendered, add_special_tokens=False, truncation=False)
        if not ids or len(ids) + args.max_gen_toks > args.max_model_len:
            raise ValueError(
                f"{uid}: {len(ids)} input + {args.max_gen_toks} output tokens "
                f"exceed context {args.max_model_len}; refusing truncation"
            )
        metadata = {
            "id": uid,
            "benchmark": source,
            "prompt_hash": digest(ids),
            "prompt_tokens": len(ids),
        }
        if source == "critpt":
            metadata["problem_id"] = uid
        yield metadata, ids
    if not seen:
        raise ValueError("empty prompt pack")


def generate(args, *, engine=None):
    """Use plain vLLM by default. A caller may supply its own kernel instrumentation."""
    from transformers import AutoTokenizer

    model = args.model.resolve(strict=True)
    if not model.is_dir():
        raise ValueError("expected a local model directory")
    config = model / "config.json"
    if engine is None and config.is_file() and linear_transforms(read_json(config)):
        raise ValueError("use the benchmark runner's 'generate' command for online transforms")
    options = (engine or model_options).engine_options(args)
    if args.qwen3_yarn and options.get("language_model_only"):
        raise ValueError("Qwen3 YaRN cannot be combined with text-only mode")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model), local_files_only=True, trust_remote_code=args.trust_remote_code
    )
    rope = model_options.qwen3_yarn(model) if args.qwen3_yarn else None
    capacity = context_limit(model, tokenizer, args.max_model_len, rope=rope)
    if args.max_model_len > capacity:
        raise ValueError(
            f"requested context {args.max_model_len} exceeds model/tokenizer limit {capacity}"
        )
    planned = [info for info, _ in requests(args, tokenizer)]
    peak = max(item["prompt_tokens"] for item in planned)
    print(f"{len(planned)} prompts, longest rendered input: {peak} tokens")
    if args.preflight:
        return
    manifest = args.output.with_suffix(".manifest.json")
    if args.output.exists() or manifest.exists() or args.output.suffix != ".jsonl":
        raise ValueError("choose a new output.jsonl and keep its manifest beside it")
    from vllm import LLM, SamplingParams

    identity = model_id(model)
    if rope:
        options["hf_overrides"] = model_options.yarn_overrides(rope)
    if engine is None:
        requested = {"moe_backend": args.moe_backend, "linear_backend": args.linear_backend}
        kernels = model_options.kernel_options(args.moe_backend, args.linear_backend)
    else:
        requested = engine.requested_kernels(args)
        kernels = engine.generation_kernels(args)
    overrides = {**options, **kernels}
    if "hf_overrides" in options and "hf_overrides" in kernels:
        overrides["hf_overrides"] = {**options["hf_overrides"], **kernels["hf_overrides"]}
    llm = LLM(model=str(model), **overrides)
    finish = None
    if engine is not None:
        finish = engine.observe(llm, model, overrides, linear_qdq=args.mxfp8_linear_qdq)
    sampling = SamplingParams(temperature=0, max_tokens=args.max_gen_toks)
    reasons = Counter()
    with atomic_output(args.output) as stream:
        for expected, (item, ids) in zip(planned, requests(args, tokenizer), strict=True):
            if item != expected:
                raise ValueError("prompt pack changed after preflight")
            (result,) = llm.generate([{"prompt_token_ids": ids}], sampling, use_tqdm=False)
            if list(result.prompt_token_ids) != ids:
                raise ValueError("engine changed prompt tokens")
            (choice,) = result.outputs
            reasons[choice.finish_reason] += 1
            item.update(
                completion=choice.text,
                finish_reason=choice.finish_reason,
                generated_tokens=len(choice.token_ids),
                model_id=identity,
            )
            stream.write((json.dumps(item, ensure_ascii=False) + "\n").encode())
        actual = finish() if finish is not None else {"engine": "vllm"}
    write_json(
        manifest,
        {
            "model_id": identity,
            "execution": actual,
            "options": options,
            "runtime": model_options.runtime(),
            "kernels": requested,
            "engine_overrides": kernels,
            "max_gen_toks": args.max_gen_toks,
            "no_thinking": args.no_thinking,
            "n": len(planned),
            "input_hash": digest(planned),
            "finish_reasons": dict(reasons),
            "scored": False,
        },
    )
    print(
        f"{args.output}: responses only, not submitted or scored; finish reasons: {dict(reasons)}"
    )
    return args.output


def main(argv=None, *, engine=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "For model-specific text or QDQ options use the benchmark runner's generate command."
            if engine is None
            else None
        ),
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument(
        "--qwen3-yarn",
        action="store_true",
        help="explicitly apply Qwen3 static 4x YaRN for long prompts only",
    )
    parser.add_argument("--max-gen-toks", type=int, required=True)
    parser.add_argument("--limit", type=int)
    (engine or model_options).add_engine_args(parser)
    args = parser.parse_args(argv)
    if engine is None and args.moe_backend in ("emulation", "emulation_pertoken"):
        parser.error("use the benchmark runner's 'generate' command for expert emulation")
    if not args.preflight and not args.output:
        parser.error("--output is required for generation")
    if not args.max_model_len or not 0 < args.max_gen_toks < args.max_model_len:
        parser.error("supply --max-model-len and a smaller positive --max-gen-toks")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    try:
        return generate(args, engine=engine)
    except (KeyError, OSError, ImportError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
