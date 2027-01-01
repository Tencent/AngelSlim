# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare MathArena Apex 2025 locally for authorized non-commercial use only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import data_utils as common  # noqa: E402

APEX_PROMPT = (
    "Solve the following competition problem. Put the final answer after the "
    "solution inside \\boxed{{}}.\n\n{problem}"
)


def prepare_apex(args: argparse.Namespace) -> Path:
    if args.input:
        rows = common.load_json_records(Path(args.input))
    else:
        rows = common.load_hf_rows(
            "MathArena/apex_2025",
            args.split,
            args.allow_downloads,
            revision="ac8a641db12cc87be39e61ea89f2e04c80c5f2e7",
        )
    out = []
    for index, row in enumerate(rows):
        if "turns" in row:
            problem, answer = common.question_fields(row, "apex_2025")
        else:
            problem = common.text(row.get("problem"), "problem")
            answer = common.text(row.get("answer"), "answer")
        if args.as_questions:
            item = {
                "question_id": index,
                "category": "apex_2025",
                "turns": [problem],
                "reference": [answer],
            }
        else:
            item = {
                "benchmark": "apex_2025",
                "prompt": APEX_PROMPT.format(problem=problem.strip()),
                "answer": answer.strip(),
            }
        if row.get("problem_idx") is not None:
            item["problem_idx"] = row["problem_idx"]
        if isinstance(row.get("source"), str):
            item["source"] = row["source"]
        out.append(item)
    if not out:
        raise ValueError("apex conversion produced no rows")
    path = Path(args.output)
    common.write_jsonl(path, out)
    print(f"{path}: {len(out)} apex items (CC BY-NC-SA 4.0; do not vendor into git)")
    return path


def add_arguments(parser):
    parser.add_argument("--input", type=Path, help="local question.jsonl or upstream export")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--as-questions",
        action="store_true",
        help="write a local question.jsonl instead of a scored task input (non-commercial only)",
    )
    parser.add_argument("--split", default="train")
    parser.add_argument("--allow-downloads", action="store_true")
    parser.set_defaults(handler=prepare_apex)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return common.run_preparation(parser, argv)


if __name__ == "__main__":
    main()
