# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load, evaluate and summarize local JSONL and named lm-eval tasks."""

from __future__ import annotations

import json
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import yaml

from evaluation import data_utils as common
from evaluation import local_graders as graders

RENDERED = ("mrcr", "choice_letter")
LOCAL_GRADERS = ("exact_match", "math_boxed", "json_equal", "pencil_board", *RENDERED)
BENCHMARK_GRADERS = {
    "arc_challenge": "choice_letter",
    "mmlu_pro": "choice_letter",
    "apex_2025": "math_boxed",
    "pencil_moves": "json_equal",
    "pencil_board": "pencil_board",
    "mrcr": "mrcr",
}


def local_spec(name, row):
    """Apply the grader's generation and metric contract to one local task."""
    spec = dict(row)
    grader = spec.setdefault("grader", "exact_match")
    if grader not in LOCAL_GRADERS:
        raise ValueError(f"{name}: grader must be one of {LOCAL_GRADERS}")
    spec.setdefault("max_gen_toks", 1 if grader == "choice_letter" else 64)
    if type(spec["max_gen_toks"]) is not int or spec["max_gen_toks"] < 1:
        raise ValueError(f"{name}: max_gen_toks must be a positive integer")
    if grader == "choice_letter" and spec["max_gen_toks"] != 1:
        raise ValueError(f"{name}: choice_letter requires max_gen_toks: 1")
    metric = grader if grader in ("pencil_board", "mrcr") else "exact_match"
    if spec.setdefault("metric", f"{metric},none") != f"{metric},none":
        raise ValueError(f"{name}: {grader} requires metric {metric},none")
    until = spec.setdefault("until", ["\n"] if grader == "exact_match" else [])
    if type(until) is not list or not all(isinstance(item, str) and item for item in until):
        raise ValueError(f"{name}: until must be a list of stop strings")
    if grader in RENDERED and until:
        raise ValueError(f"{name}: omit until for {grader}")
    return spec


def checked_rows(path, grader="exact_match"):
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
                raise ValueError(
                    f"{path}:{line_no}: generation only; cannot use for local scoring"
                )
            if isinstance(row, dict) and "turns" in row and "prompt" not in row:
                raise ValueError(
                    f"{path}:{line_no}: convert question.jsonl with "
                    "evaluation/prepare_eval_data.py first"
                )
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
                    or not 3 <= size <= len(common.LETTERS)
                    or not row["prompt"].endswith(common.SUFFIX)
                    or len(row["answer"]) != 1
                    or row["answer"] not in common.LETTERS[:size]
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
                    raise ValueError(
                        "prepare MRCR with evaluation/prepare_eval_data.py mrcr first"
                    )
                if (
                    row.get("n_needles") not in common.MRCR_NEEDLES
                    or row.get("length_source") not in ("hf_chat", "o200k_base")
                    or type(row.get("bin_tokens")) is not int
                    or row["bin_tokens"] <= 0
                    or row.get("length_bin") != common.mrcr_length_bin(row["bin_tokens"])
                ):
                    raise ValueError("invalid MRCR needle count or length bin")
            elif grader == "pencil_board":
                if required != "pencil_board" or row["answer"] != row.get("puzzlink_url"):
                    raise ValueError("prepare puzzle data with pencil --board first")
                common.check_puzzle_url(row["answer"])
            if grader == "math_boxed" and graders.parse_math(row["answer"]) is None:
                raise ValueError(f"{path}:{line_no}: unsupported math_boxed reference")
            if grader == "json_equal":
                try:
                    json.dumps(json.loads(row["answer"]), allow_nan=False)
                except (ValueError, RecursionError) as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON reference") from exc
            count += 1
            yield row
    if not count:
        raise ValueError(f"{path}: empty benchmark")


def _process_results(grader_name):
    if grader_name == "choice_letter":
        grader_name = "exact_match"
    grade = None if grader_name == "mrcr" else graders.resolve(grader_name)

    def process_results(doc, results):
        if len(results) != 1 or not isinstance(results[0], str):
            raise ValueError("expected a single model completion")
        if grader_name == "mrcr":
            return {"mrcr": graders.mrcr_score(results[0], doc["answer"], doc["prefix"])}
        key = "pencil_board" if grader_name == "pencil_board" else "exact_match"
        return {key: float(grade(results[0], doc["answer"]))}

    return process_results


def lm_task(name, spec, *, for_hash=False):
    """Translate a normalized local spec into lm-eval's task or its JSON-safe fingerprint."""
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
    tok = backend.tokenizer if backend is not None else common.load_tokenizer(args.model)
    capacity = common.context_limit(args.model, tok, args.max_model_len)
    if backend is not None:
        capacity = min(capacity, backend.max_length)
    checked = 0
    for task in tasks:
        for row in common.local_rows(Path(task["data_path"])):
            ids = (
                backend.tok_encode(row["prompt"])
                if backend is not None
                else tok.encode(row["prompt"], add_special_tokens=False, truncation=False)
            )
            if len(ids) != row["prompt_tokens"] or common.token_hash(ids) != row["token_hash"]:
                raise ValueError("prompt tokens changed; rebuild with the scoring tokenizer")
            if task["grader"] == "choice_letter":
                if len(ids) + 1 > capacity:
                    raise ValueError("choice task would truncate a prompt")
                if row["option_count"] > checked:
                    common.validate_letters(tok, row["option_count"])
                    checked = row["option_count"]
                continue
            n_answer = len(tok.encode(row["answer"], add_special_tokens=False, truncation=False))
            if row["answer_tokens"] != n_answer:
                raise ValueError("MRCR answer length changed; rebuild the evaluation pack")
            if row["length_source"] == "hf_chat" and row["bin_tokens"] != len(ids) + n_answer:
                raise ValueError("MRCR bin token count disagrees with the local tokenizer")
            if len(ids) + task["max_gen_toks"] > capacity or n_answer > task["max_gen_toks"]:
                raise ValueError("MRCR would truncate a prompt or answer; check token limits")


def check_local_task(path, grader="exact_match", allowed_drop=None):
    """Validate every row; a move-list smoke test is not an eligibility gate."""
    for row in checked_rows(path, grader):
        if allowed_drop is None or grader in ("pencil_board", *RENDERED):
            continue
        if row.get("benchmark") == "pencil_moves" or row.get("puzzlink_url"):
            raise ValueError("move-list matching is diagnostic only; use pencil --board")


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
        if "data_path" in row:
            if not isinstance(row["data_path"], str):
                raise ValueError(f"{name}: data_path must be a local JSONL path")
            path = (config.parent / row["data_path"]).resolve(strict=True)
            spec = local_spec(name, row)
            spec["data_path"] = str(path)
            check_local_task(path, spec["grader"], spec.get("allowed_drop"))
        else:
            spec = dict(row)
            if {"max_gen_toks", "grader", "until"} & set(spec):
                raise ValueError(
                    f"{name}: grader, until and max_gen_toks are for local tasks only"
                )
        if not isinstance(spec.get("metric"), str) or not spec["metric"]:
            raise ValueError(f"{name}: supply the exact lm-eval metric, e.g. acc,none")
        if common.number(spec.setdefault("scale", 100), f"{name}.scale") <= 0:
            raise ValueError(f"{name}: scale must be positive")
        if spec.get("allowed_drop") is not None and common.number(spec["allowed_drop"], name) < 0:
            raise ValueError(f"{name}: allowed_drop must be non-negative")
        specs[name] = spec
    return specs


def task_protocol(specs, args):
    """Validate inputs before engine allocation and record the effective task settings."""
    if args.num_fewshot and any("data_path" in task for task in specs.values()):
        raise ValueError(
            "local JSONL has no training split; cannot use held-out examples as shots"
        )
    if (args.backend != "vllm" or args.baseline) and common.linear_transforms(
        common.read_json(args.model / "config.json")
    ):
        raise ValueError("online activation transforms require a vLLM candidate run")
    check_rendered(specs, args)
    protocol = {
        "lm_eval": version("lm_eval"),
        "task_config_hash": common.digest(
            [lm_task(k, v, for_hash=True) for k, v in specs.items()]
        ),
        "seed": args.seed,
        "limit": args.limit,
        "num_fewshot": args.num_fewshot,
        "batch_size": args.batch_size,
        "apply_chat_template": args.apply_chat_template,
        "tasks": specs,
    }
    if any(s.get("grader") == "pencil_board" for s in specs.values()):
        protocol["ppbench"] = version("ppbench")
    if any(s.get("grader") in RENDERED for s in specs.values()):
        protocol["add_bos_token"] = False
    return protocol


def evaluate(protocol, model, model_args=None):
    """Run the harness once, returning scores and fingerprints without the raw samples."""
    import lm_eval

    specs = protocol["tasks"]
    seed = protocol["seed"]
    raw = lm_eval.simple_evaluate(
        model=model,
        model_args=model_args,
        tasks=[lm_task(key, spec) for key, spec in specs.items()],
        limit=protocol["limit"],
        num_fewshot=protocol["num_fewshot"],
        batch_size=protocol["batch_size"],
        apply_chat_template=protocol["apply_chat_template"],
        random_seed=seed,
        numpy_random_seed=seed,
        torch_random_seed=seed,
        fewshot_random_seed=seed,
        bootstrap_iters=0,
        log_samples=True,
        confirm_run_unsafe_code=False,
    )
    return extract(raw, specs)


def extract(raw, specs):
    """Keep input hashes, not prompts, answers or model completions, in the report."""
    rows = {}
    for name, spec in specs.items():
        key = spec["metric"]
        entry = raw["results"].get(name, {})
        if key not in entry:
            raise ValueError(f"{name}: missing metric {key}; available: {sorted(entry)}")
        value = common.number(entry[key], f"{name}.{key}")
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
            "sample_hash": common.digest(inputs),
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
                buckets[group].append(common.number(value, name))
            rows[name]["buckets"] = {
                k: {"n": len(v), "score": sum(v) / len(v) * spec["scale"]}
                for k, v in sorted(buckets.items())
            }
    return rows
