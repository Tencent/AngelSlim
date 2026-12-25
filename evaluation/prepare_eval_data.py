# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert AngelSlim question.jsonl or upstream exports to evaluation inputs.

Does not download by default, does not call hosted judges, and does not execute
model-generated code. Apex is CC BY-NC-SA 4.0 — keep redistribution out of this
repository and respect non-commercial terms when using the data.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import data_utils as common  # noqa: E402


def arc_question(row):
    uid = row["id"]
    choices = row["choices"]
    if not isinstance(choices, dict):
        raise ValueError("expected ARC choices with label and text lists")
    labels, options = choices["label"], choices["text"]
    if (
        not isinstance(options, list)
        or not isinstance(labels, list)
        or not all(isinstance(label, str) and label.strip() for label in labels)
        or len(labels) != len(options)
        or len(set(labels)) != len(labels)
        or row["answerKey"] not in labels
    ):
        raise ValueError("invalid ARC labels or answerKey")
    index = labels.index(row["answerKey"])
    return common.choice_record("arc_challenge", uid, row["question"], "science", options, index)


def mmlu_question(row):
    item = common.choice_record(
        "mmlu_pro",
        row["question_id"],
        row["question"],
        row["category"],
        row["options"],
        row["answer_index"],
    )
    if row["answer"] != item["answer"]:
        raise ValueError("MMLU-Pro answer disagrees with answer_index")
    return item


CHOICES = {"arc-challenge": arc_question, "mmlu-pro": mmlu_question}


def choice_question(row, command):
    if "turns" not in row:
        return CHOICES[command](row)
    task = command.replace("-", "_")
    prompt, answer = common.question_fields(row, task)
    count = row.get("option_count")
    if (
        type(count) is not int
        or not 3 <= count <= len(common.LETTERS)
        or len(answer) != 1
        or answer not in common.LETTERS[:count]
        or any(f"\n{letter}. " not in prompt for letter in common.LETTERS[:count])
    ):
        raise ValueError("invalid option count or reference letter")
    return {
        "id": common.sample_id(row.get("source_id", row["question_id"])),
        "subject": common.text(row["subject"], "subject"),
        "benchmark": task,
        "option_count": count,
        "answer": answer,
        "prompt": prompt,
    }


def prepare_choices(args):
    tokenizer = common.load_tokenizer(args.hf)
    options = common.chat_options(args.hf, args.no_thinking)
    checked = 0

    def convert(row):
        nonlocal checked
        item = choice_question(row, args.command)
        if item["option_count"] > checked:
            common.validate_letters(tokenizer, item["option_count"])
            checked = item["option_count"]
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            add_generation_prompt=True,
            tokenize=False,
            **options,
        )
        if item["prompt"] not in prompt:
            raise ValueError("chat template modified or removed the question")
        item["prompt"] = prompt + common.SUFFIX
        ids = tokenizer.encode(item["prompt"], add_special_tokens=False, truncation=False)
        item.update(prompt_tokens=len(ids), token_hash=common.token_hash(ids))
        return (item,)

    with (
        common.staged_output(args.output) as tmp,
        tmp.open("w", encoding="utf-8") as stream,
    ):
        count = common.write_rows(args, convert, stream)
    print(
        f"{args.output}: {count} {args.command} items; use grader: choice_letter, max_gen_toks: 1"
    )
    return args.output


def pack_critpt(args: argparse.Namespace) -> Path:
    templates = json.loads(Path(args.templates).read_text(encoding="utf-8"))
    if not isinstance(templates, dict) or not templates:
        raise ValueError("templates.json must map problem_id -> metadata")
    generations = common.load_json_records(Path(args.generations))
    by_id = {}
    models = set()
    for row in generations:
        problem_id = row.get("problem_id")
        code = row.get("generated_code") or row.get("completion")
        if not isinstance(problem_id, str) or problem_id not in templates:
            raise ValueError(f"generation missing known problem_id: {problem_id!r}")
        if (
            row.get("benchmark", "critpt") != "critpt"
            or row.get("finish_reason", "stop") != "stop"
        ):
            raise ValueError(f"{problem_id}: expected a complete CritPt generation")
        models.add(row.get("model_id"))
        if len(models) > 1:
            raise ValueError("mixed model identities in CritPt batch")
        if (
            not isinstance(code, str)
            or not code.strip()
            or code.strip() == "UNOFFICIAL_PLACEHOLDER"
        ):
            raise ValueError(f"{problem_id}: empty generated_code")
        if problem_id in by_id:
            raise ValueError(f"duplicate generation for {problem_id}")
        by_id[problem_id] = code.strip()
    missing = sorted(set(templates) - set(by_id))
    if missing:
        raise ValueError(
            f"incomplete CritPt batch; missing {len(missing)} ids, e.g. {missing[:3]}"
        )
    config = json.loads(args.generation_config) if args.generation_config else {}
    if not isinstance(config, dict):
        raise ValueError("--generation-config must be a JSON object")
    stamp = datetime.now(timezone.utc).isoformat()
    submissions = []
    for problem_id, code in sorted(by_id.items()):
        submissions.append(
            {
                "problem_id": problem_id,
                "generated_code": code,
                "model": args.model,
                "timestamp": stamp,
                "generation_config": config,
            }
        )
    payload = {
        "submissions": submissions,
        "batch_metadata": {
            "source": "angelslim",
            "total_submissions": len(submissions),
            "timestamp": stamp,
            "note": "Offline pack only. Score with the official CritPt harness.",
        },
    }
    path = Path(args.output)
    if path.resolve() in (args.generations.resolve(), args.templates.resolve()):
        raise ValueError("output must not overwrite CritPt inputs")
    with common.staged_output(path) as target:
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(f"{path}: packed {len(submissions)} CritPt submissions (not scored here)")
    return path


def write_example_yaml(args: argparse.Namespace) -> Path:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        "# Examples for local scoring. Point data_path at prepared JSONL.\n"
        "# CritPt and AA-LCR require external grading and are not local scoring tasks.\n"
        "tasks:\n"
        "  apex_2025:\n"
        "    data_path: apex_2025.jsonl\n"
        "    grader: math_boxed\n"
        "    max_gen_toks: 8192\n"
        "    scale: 100\n"
        "  pencil_golden_30:\n"
        "    data_path: pencil_golden_30.jsonl\n"
        "    grader: pencil_board  # pencil --board, requires ppbench + Node.js\n"
        "    max_gen_toks: 4096\n"
        "    scale: 100\n"
        "  # mrcr_2needle_8k:\n"
        "  #   data_path: mrcr_2needle_8k.jsonl\n"
        "  #   grader: mrcr\n"
        "  #   max_gen_toks: 4096\n"
    )
    path.write_text(text, encoding="utf-8")
    print(path)
    return path


def build_parser():
    from dataset.aa_lcr import prepare_aa_lcr
    from dataset.apex_2025 import prepare_apex
    from dataset.critpt import prepare_critpt
    from dataset.mrcr import prepare_mrcr
    from dataset.pencil import prepare_pencil

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for task in CHOICES:
        choices = sub.add_parser(task, help="local zero-shot one-letter comparison")
        choices.add_argument("--input", type=Path, required=True, nargs="+")
        choices.add_argument("--output", type=Path, required=True)
        choices.add_argument("--hf", type=Path, required=True, help="local tokenizer directory")
        choices.add_argument("--no-thinking", action="store_true")
        choices.add_argument("--limit", type=common.positive_int)
        choices.set_defaults(handler=prepare_choices)

    for command, module in (
        ("apex", prepare_apex),
        ("pencil", prepare_pencil),
        ("critpt", prepare_critpt),
        ("aa-lcr", prepare_aa_lcr),
        ("mrcr", prepare_mrcr),
    ):
        module.add_arguments(sub.add_parser(command, help=module.__doc__))

    pack = sub.add_parser("critpt-pack", help="Pack generations into a CritPt batch JSON")
    pack.add_argument("--templates", type=Path, required=True)
    pack.add_argument("--generations", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--model", default="local-checkpoint")
    pack.add_argument("--generation-config", default="")
    pack.set_defaults(handler=pack_critpt)

    example = sub.add_parser("example-yaml", help="Write an example tasks.yaml")
    example.add_argument("--output", type=Path, required=True)
    example.set_defaults(handler=write_example_yaml)
    return parser


def main(argv=None):
    return common.run_preparation(build_parser(), argv)


if __name__ == "__main__":
    main()
