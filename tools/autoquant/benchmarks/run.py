# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run local JSONL or named lm-eval tasks against one checkpoint, with no hosted judge."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.autoquant.benchmarks import graders  # noqa: E402
from tools.autoquant.benchmarks.adapters import (  # noqa: E402
    choice,
    long_context,
    pencil,
)
from tools.autoquant.benchmarks.results import number  # noqa: E402
from tools.autoquant.judger import engine  # noqa: E402
from tools.autoquant.judger.artifacts import (  # noqa: E402
    digest,
    model_id,
    read_json,
    variant_name,
    write_json,
)

RENDERED = ("mrcr", "choice_letter")
LOCAL_GRADERS = ("exact_match", "math_boxed", "json_equal", "pencil_board", *RENDERED)
BENCHMARK_GRADERS = {
    **dict.fromkeys(choice.TASKS.values(), "choice_letter"),
    "apex_2025": "math_boxed",
    "pencil_moves": "json_equal",
    "pencil_board": "pencil_board",
    "mrcr": "mrcr",
}


def check_local_task(path, grader="exact_match", allowed_drop=None):
    """Fail before model loading rather than render a missing Jinja field as empty."""
    count = 0
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict) and (
                row.get("generation_only")
                or row.get("benchmark") in ("aa_lcr", "critpt")
                or row.get("answer") == "UNOFFICIAL_PLACEHOLDER"
            ):
                raise ValueError(f"{path}:{line_no}: generation only; cannot use for eligibility")
            if not isinstance(row, dict) or not all(
                isinstance(row.get(k), str) and row[k].strip() for k in ("prompt", "answer")
            ):
                raise ValueError(f"{path}:{line_no}: expected nonempty prompt and answer strings")
            required = BENCHMARK_GRADERS.get(row.get("benchmark"))
            if required and required != grader:
                raise ValueError(f"{path}:{line_no}: expected grader {required}")
            if grader == "choice_letter":
                size = row.get("option_count")
                if (
                    required != grader
                    or type(size) is not int
                    or not 3 <= size <= len(choice.LETTERS)
                    or not row["prompt"].endswith(choice.SUFFIX)
                    or len(row["answer"]) != 1
                    or row["answer"] not in choice.LETTERS[:size]
                    or not isinstance(row.get("subject"), str)
                    or not row["subject"].strip()
                    or not isinstance(row.get("id"), str)
                    or not row["id"].strip()
                    or not row.get("token_hash")
                    or type(row.get("prompt_tokens")) is not int
                    or row["id"] in seen
                ):
                    raise ValueError(f"{path}:{line_no}: invalid or duplicate choice item")
                seen.add(row["id"])
            elif grader == "mrcr":
                if (
                    required != "mrcr"
                    or not isinstance(row.get("prefix"), str)
                    or not row["prefix"].strip()
                    or row["prefix"] != row.get("random_string_to_prepend")
                    or not row.get("token_hash")
                ):
                    raise ValueError("prepare MRCR with adapters/prepare.py mrcr first")
                if (
                    row.get("n_needles") not in long_context.NEEDLES
                    or row.get("length_source") not in ("hf_chat", "o200k_base")
                    or type(row.get("bin_tokens")) is not int
                    or row["bin_tokens"] <= 0
                    or row.get("length_bin") != long_context._length_bin(row["bin_tokens"])
                ):
                    raise ValueError("invalid MRCR needle count or length bin")
            elif grader == "pencil_board":
                if required != "pencil_board" or row["answer"] != row.get("puzzlink_url"):
                    raise ValueError("prepare puzzle data with pencil --board first")
                pencil.check_url(row["answer"])
            elif (
                required == "json_equal" or row.get("puzzlink_url")
            ) and allowed_drop is not None:
                raise ValueError("move-list matching is diagnostic only; use pencil --board")
            if grader == "math_boxed" and graders.parse_math(row["answer"]) is None:
                raise ValueError(f"{path}:{line_no}: unsupported math_boxed reference")
            count += 1
    if not count:
        raise ValueError(f"{path}: empty benchmark")


def task_specs(config):
    """Use an explicit metric/filter key and scale. Never guess units from the score."""
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or set(cfg) != {"tasks"} or not isinstance(cfg["tasks"], dict):
        raise ValueError("expected a YAML mapping with one 'tasks' mapping")
    if not cfg["tasks"]:
        raise ValueError("no benchmark tasks specified")
    specs = {}
    for name, row in cfg["tasks"].items():
        if not isinstance(name, str) or not name or not isinstance(row, dict):
            raise ValueError("each task needs a name and a mapping")
        unknown = set(row) - {
            "metric",
            "scale",
            "allowed_drop",
            "data_path",
            "max_gen_toks",
            "grader",
            "until",
        }
        if unknown:
            raise ValueError(f"{name}: unknown fields {sorted(unknown)}")
        spec = dict(row)
        if "data_path" in spec:
            if not isinstance(spec["data_path"], str):
                raise ValueError(f"{name}: data_path must be a local JSONL path")
            path = (config.parent / spec["data_path"]).resolve(strict=True)
            spec["data_path"] = str(path)
            grader = spec.setdefault("grader", "exact_match")
            spec.setdefault("max_gen_toks", 1 if grader == "choice_letter" else 64)
            if type(spec["max_gen_toks"]) is not int or spec["max_gen_toks"] < 1:
                raise ValueError(f"{name}: max_gen_toks must be a positive integer")
            if grader == "choice_letter" and spec["max_gen_toks"] != 1:
                raise ValueError(f"{name}: choice_letter requires max_gen_toks: 1")
            if grader not in LOCAL_GRADERS:
                raise ValueError(f"{name}: grader must be one of {LOCAL_GRADERS}")
            check_local_task(path, grader, spec.get("allowed_drop"))
            metric = grader if grader in ("pencil_board", "mrcr") else "exact_match"
            if spec.setdefault("metric", f"{metric},none") != f"{metric},none":
                raise ValueError(f"{name}: {grader} requires metric {metric},none")
            default_until = ["\n"] if grader == "exact_match" else []
            until = spec.setdefault("until", default_until)
            if type(until) is not list or not all(
                isinstance(item, str) and item for item in until
            ):
                raise ValueError(f"{name}: until must be a list of stop strings")
            if grader in RENDERED and until:
                raise ValueError(f"{name}: omit until for {grader}")
        elif {"max_gen_toks", "grader", "until"} & set(spec):
            raise ValueError(f"{name}: grader, until and max_gen_toks are for local tasks only")
        if not isinstance(spec.get("metric"), str) or not spec["metric"]:
            raise ValueError(f"{name}: supply the exact lm-eval metric, e.g. acc,none")
        if number(spec.setdefault("scale", 100), f"{name}.scale") <= 0:
            raise ValueError(f"{name}: scale must be positive")
        if spec.get("allowed_drop") is not None and number(spec["allowed_drop"], name) < 0:
            raise ValueError(f"{name}: allowed_drop must be non-negative")
        specs[name] = spec
    return specs


def _process_results(grader_name):
    if grader_name == "choice_letter":
        grader_name = "exact_match"
    grade = None if grader_name == "mrcr" else graders.resolve(grader_name)

    def process_results(doc, results):
        if len(results) != 1 or not isinstance(results[0], str):
            raise ValueError("expected a single model completion")
        if grader_name == "mrcr":
            return {"mrcr": long_context.mrcr_score(results[0], doc["answer"], doc["prefix"])}
        key = "pencil_board" if grader_name == "pencil_board" else "exact_match"
        return {key: float(grade(results[0], doc["answer"]))}

    return process_results


def lm_task(name, spec, *, for_hash=False):
    if "data_path" not in spec:
        return name
    grader = spec.get("grader", "exact_match")
    task = {
        "task": name,
        "dataset_path": "json",
        "dataset_kwargs": {"data_files": {"test": spec["data_path"]}},
        "test_split": "test",
        "output_type": "generate_until",
        "doc_to_text": "{{prompt}}",
        "doc_to_target": "{{answer}}",
        "generation_kwargs": {
            "until": list(spec.get("until", ["\n"])),
            "do_sample": False,
            "max_gen_toks": spec["max_gen_toks"],
        },
        "metric_list": [
            {
                "metric": spec.get("metric", "exact_match,none").split(",")[0],
                "aggregation": "mean",
                "higher_is_better": True,
            }
        ],
        "grader": grader,
    }
    if for_hash:
        return task
    task = {key: value for key, value in task.items() if key != "grader"}
    task["process_results"] = _process_results(grader)
    return task


def check_rendered(specs, args, backend=None):
    """Check prepared prompts both before engine allocation and on the real backend."""
    tasks = [s for s in specs.values() if s.get("grader") in RENDERED]
    if not tasks:
        return
    if args.backend != "vllm" or args.apply_chat_template or not args.max_model_len:
        raise ValueError("rendered tasks need vllm, --max-model-len and no extra template")
    tok = backend.tokenizer if backend is not None else long_context._tokenizer(args.model)
    capacity = long_context.context_limit(args.model, tok, args.max_model_len)
    if backend is not None:
        capacity = min(capacity, backend.max_length)
    checked = 0
    for task in tasks:
        for row in long_context.local_rows(Path(task["data_path"])):
            ids = (
                backend.tok_encode(row["prompt"])
                if backend is not None
                else tok.encode(row["prompt"], add_special_tokens=False, truncation=False)
            )
            if (
                len(ids) != row["prompt_tokens"]
                or long_context.token_hash(ids) != row["token_hash"]
            ):
                raise ValueError("prompt tokens changed; rebuild with the scoring tokenizer")
            if task["grader"] == "choice_letter":
                if len(ids) + 1 > capacity:
                    raise ValueError("choice task would truncate a prompt")
                if row["option_count"] > checked:
                    choice.validate_letters(tok, row["option_count"])
                    checked = row["option_count"]
                continue
            n_answer = len(tok.encode(row["answer"], add_special_tokens=False, truncation=False))
            if row["answer_tokens"] != n_answer:
                raise ValueError("MRCR answer length changed; rebuild the evaluation pack")
            if row["length_source"] == "hf_chat" and row["bin_tokens"] != len(ids) + n_answer:
                raise ValueError("MRCR bin token count disagrees with the local tokenizer")
            if len(ids) + task["max_gen_toks"] > capacity or n_answer > task["max_gen_toks"]:
                raise ValueError("MRCR would truncate a prompt or answer; check token limits")


def extract(raw, specs):
    """Keep input hashes, not prompts, answers or model completions, in the report."""
    rows = {}
    for name, spec in specs.items():
        key = spec["metric"]
        entry = raw["results"].get(name, {})
        if key not in entry:
            raise ValueError(f"{name}: missing metric {key}; available: {sorted(entry)}")
        value = number(entry[key], f"{name}.{key}")
        direction = raw["higher_is_better"][name].get(key.split(",")[0])
        if type(direction) is not bool:
            raise ValueError(f"{name}: unknown metric direction for {key}")
        samples = raw.get("samples", {}).get(name, [])
        n = raw.get("n-samples", {}).get(name, {}).get("effective")
        if not samples or len(samples) != n:
            raise ValueError(f"{name}: incomplete sample log; specify individual lm-eval tasks")
        inputs = sorted((s["doc_hash"], s["prompt_hash"], s["target_hash"]) for s in samples)
        rows[name] = {
            "metric": key,
            "score": value * spec["scale"],
            "scale": spec["scale"],
            "higher_is_better": direction,
            "allowed_drop": spec.get("allowed_drop"),
            "n": n,
            "version": raw["versions"][name],
            "sample_hash": digest(inputs),
        }
        if spec.get("grader") in RENDERED:
            buckets = defaultdict(list)
            for sample in samples:
                doc = sample["doc"]
                if sample["arguments"][0][0] != doc["prompt"]:
                    raise ValueError(f"{name}: rendered prompt changed at inference")
                if spec["grader"] == "mrcr":
                    group = f"{doc['length_source']}/{doc['n_needles']}needle/{doc['length_bin']}"
                    value = sample["mrcr"]
                else:
                    group = doc["subject"]
                    value = sample["exact_match"]
                buckets[group].append(number(value, name))
            rows[name]["buckets"] = {
                k: {"n": len(v), "score": sum(v) / len(v) * spec["scale"]}
                for k, v in sorted(buckets.items())
            }
    return rows


def evaluate(args):
    specs = task_specs(args.config)
    if args.num_fewshot and any("data_path" in task for task in specs.values()):
        raise ValueError(
            "local JSONL has no training split; cannot use held-out examples as shots"
        )
    check_rendered(specs, args)
    model = args.model.resolve()
    identity = model_id(model)
    config = read_json(model / "config.json")
    text = config.get("text_config") or config
    if args.baseline and (config.get("quantization_config") or text.get("quantization_config")):
        raise ValueError("--baseline requires an unquantized checkpoint")
    name = "baseline" if args.baseline else variant_name(args.variant)
    output = args.run_dir / "baseline" if args.baseline else args.run_dir / "eval" / name
    reference_options = {}
    if args.backend == "vllm":
        engine.check_architecture(config)
        options = engine.engine_options(args)
        reference_options = engine.reference_options(args)
        runtime = engine.runtime()
        kernels = reference_options if args.baseline else engine.kernel_options(args)
    else:
        if (
            args.tp != 1
            or args.attention_backend
            or args.moe_backend != "auto"
            or args.linear_backend != "auto"
            or args.mxfp8_linear_qdq
            or getattr(args, "hy4_text_only", False)
            or getattr(args, "bf16_expert_offload_gb", 0)
            or getattr(args, "no_async_scheduling", False)
        ):
            raise ValueError("TP and kernel overrides require --backend vllm")
        options = {"dtype": "bfloat16", "trust_remote_code": args.trust_remote_code}
        if args.max_model_len:
            options["max_length"] = args.max_model_len
        runtime = {"transformers": version("transformers"), "torch": version("torch")}
        kernels = {}
    protocol = {
        "backend": args.backend,
        "runtime": runtime,
        "lm_eval": version("lm_eval"),
        "task_config_hash": digest([lm_task(k, v, for_hash=True) for k, v in specs.items()]),
        "options": options,
        "seed": args.seed,
        "limit": args.limit,
        "num_fewshot": args.num_fewshot,
        "batch_size": args.batch_size,
        "apply_chat_template": args.apply_chat_template,
        "tasks": specs,
    }
    if reference_options:
        protocol["bf16_options"] = reference_options
    if any(s.get("grader") == "pencil_board" for s in specs.values()):
        protocol["ppbench"] = version("ppbench")
    import lm_eval

    backend = args.backend
    model_args = {"pretrained": str(model), **options, **kernels}
    if any(s.get("grader") in RENDERED for s in specs.values()):
        protocol["add_bos_token"] = model_args["add_bos_token"] = False
    finish = None
    if args.backend == "vllm":
        from lm_eval.models.vllm_causallms import VLLM

        backend = VLLM(batch_size=args.batch_size, **model_args)
        check_rendered(specs, args, backend)
        finish = engine.observe(
            backend.model,
            model,
            {**options, **kernels},
            linear_qdq=not args.baseline and args.mxfp8_linear_qdq,
        )
        model_args = None
    raw = lm_eval.simple_evaluate(
        model=backend,
        model_args=model_args,
        tasks=[lm_task(key, spec) for key, spec in specs.items()],
        limit=args.limit,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        apply_chat_template=args.apply_chat_template,
        random_seed=args.seed,
        numpy_random_seed=args.seed,
        torch_random_seed=args.seed,
        fewshot_random_seed=args.seed,
        bootstrap_iters=0,
        log_samples=True,
        confirm_run_unsafe_code=False,
    )
    result = {
        "name": name,
        "baseline": args.baseline,
        "model": str(model),
        "model_id": identity,
        "protocol": protocol,
        "kernels": {} if args.baseline else engine.requested_kernels(args),
        "execution": finish() if finish else {"engine": "hf"},
        "tasks": extract(raw, specs),
    }
    path = output / "metrics.json"
    write_json(path, result)
    print(f"{path}: " + ", ".join(f"{k}={v['score']:.6g}" for k, v in result["tasks"].items()))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="local HF checkpoint")
    parser.add_argument("--config", type=Path, required=True, help="benchmark task YAML")
    parser.add_argument("--run-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", action="store_true", help="write baseline/metrics.json")
    mode.add_argument("--variant", "--name", help="write eval/<variant>/metrics.json")
    parser.add_argument("--backend", choices=("hf", "vllm"), default="vllm")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-fewshot", type=int, default=0)
    parser.add_argument("--apply-chat-template", action="store_true")
    parser.add_argument("--allow-downloads", action="store_true", help="allow uncached HF tasks")
    engine.add_engine_args(parser)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_fewshot < 0 or (args.limit is not None and args.limit < 1):
        parser.error("invalid batch size, few-shot count or sample limit")
    if not args.allow_downloads:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    try:
        return evaluate(args)
    except (ImportError, KeyError, OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
