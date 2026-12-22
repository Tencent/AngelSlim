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
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.autoquant.benchmarks.adapters.long_context import (  # noqa: E402
    chat_options,
    context_limit,
    local_rows,
)
from tools.autoquant.judger import engine  # noqa: E402
from tools.autoquant.judger.artifacts import (  # noqa: E402
    atomic_output,
    digest,
    model_id,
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


def qwen3_yarn(model):
    """Opt-in static scaling from the Qwen3 card, only for unscaled 32K Qwen3."""
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    params = config.get("rope_parameters") or {}
    if (
        config.get("model_type") not in ("qwen3", "qwen3_moe")
        or config.get("max_position_embeddings") not in (32768, 40960)
        or config.get("rope_scaling")
        or params.get("rope_type", "default") != "default"
        or params.get("rope_theta", config.get("rope_theta")) != 1000000
    ):
        raise ValueError("--qwen3-yarn requires a compatible unscaled Qwen3 checkpoint")
    return {
        "rope_type": "yarn",
        "original_max_position_embeddings": 32768,
        "factor": 4.0,
        "rope_theta": 1000000,
    }


def yarn_overrides(rope):
    # Newer vLLM treats YaRN's position limit as already scaled. Keep the
    # original window in rope_parameters for computing the rotary frequencies.
    return {
        "rope_parameters": rope,
        "max_position_embeddings": int(rope["original_max_position_embeddings"] * rope["factor"]),
    }


def generate(args):
    from transformers import AutoTokenizer

    model = args.model.resolve(strict=True)
    if not model.is_dir():
        raise ValueError("expected a local model directory")
    options = engine.engine_options(args)
    if args.hy4_text_only and args.qwen3_yarn:
        raise ValueError("Qwen3 YaRN cannot be combined with HY4 text mode")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model), local_files_only=True, trust_remote_code=args.trust_remote_code
    )
    rope = qwen3_yarn(model) if args.qwen3_yarn else None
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
        options["hf_overrides"] = yarn_overrides(rope)
    if args.hy4_text_only and not engine.emulation.is_quantized(model):
        if args.mxfp8_linear_qdq or args.moe_backend != "auto" or args.linear_backend != "auto":
            raise ValueError("do not request candidate kernels for HY4 BF16 generation")
        kernels = engine.reference_options(args)
    else:
        kernels = engine.kernel_options(args)
    llm = LLM(model=str(model), **options, **kernels)
    finish = engine.observe(llm, model, {**options, **kernels}, linear_qdq=args.mxfp8_linear_qdq)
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
        actual = finish()
    write_json(
        manifest,
        {
            "model_id": identity,
            "execution": actual,
            "options": options,
            "runtime": engine.runtime(),
            "kernels": engine.requested_kernels(args),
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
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
    engine.add_engine_args(parser)
    args = parser.parse_args(argv)
    if not args.preflight and not args.output:
        parser.error("--output is required for generation")
    if not args.max_model_len or not 0 < args.max_gen_toks < args.max_model_len:
        parser.error("supply --max-model-len and a smaller positive --max-gen-toks")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    try:
        return generate(args)
    except (KeyError, OSError, ImportError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
