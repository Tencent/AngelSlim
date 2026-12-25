# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare CritPt prompts and templates for offline answer generation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import data_utils as common  # noqa: E402

CRITPT_PROMPT = (
    "You are solving a research-level physics challenge. Read the problem and "
    "fill the Python template so that `answer()` returns the required value. "
    "Return only a complete Python module that defines `answer`.\n\n"
    "# Problem\n{problem}\n\n# Template\n```python\n{template}\n```\n"
)


def prepare_critpt(args: argparse.Namespace) -> Path:
    if args.input:
        rows = common.load_json_records(Path(args.input))
    else:
        rows = common.load_hf_rows(
            "CritPt-Benchmark/CritPt",
            args.split,
            args.allow_downloads,
            revision="37ecba7e9d00eda858d7be1adba19a38ba50e7a6",
        )
    out_dir = Path(args.output)
    if out_dir.exists():
        raise ValueError("critpt requires a new output directory")
    prompts = []
    templates = {}
    for row in rows:
        problem_id = row.get("problem_id")
        if "turns" in row:
            description, _ = common.question_fields(row, "critpt", has_reference=False)
        else:
            description = row.get("problem_description")
        template = row.get("code_template")
        if not isinstance(problem_id, str) or not problem_id.strip():
            raise ValueError("critpt row missing problem_id")
        if problem_id.strip() in templates:
            raise ValueError(f"duplicate problem_id {problem_id}")
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"{problem_id}: missing problem_description")
        if not isinstance(template, str) or not template.strip():
            raise ValueError(f"{problem_id}: missing code_template")
        prompts.append(
            {
                "prompt": CRITPT_PROMPT.format(
                    problem=description.strip(), template=template.strip()
                ),
                "benchmark": "critpt",
                "generation_only": True,
                "id": problem_id.strip(),
                "problem_id": problem_id.strip(),
            }
        )
        templates[problem_id.strip()] = {
            "code_template": template,
            "problem_type": row.get("problem_type"),
        }
    if not prompts:
        raise ValueError("critpt conversion produced no rows")
    with common.staged_output(out_dir) as pack:
        pack.mkdir(mode=0o700)
        common.write_jsonl(pack / "prompts.jsonl", prompts)
        (pack / "templates.json").write_text(
            json.dumps(templates, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(f"{out_dir}: {len(prompts)} critpt prompts (offline pack; no local score)")
    return out_dir


def add_arguments(parser):
    parser.add_argument("--input", type=Path, help="local JSON/JSONL export")
    parser.add_argument("--output", type=Path, required=True, help="output directory")
    parser.add_argument("--split", default="train")
    parser.add_argument("--allow-downloads", action="store_true")
    parser.set_defaults(handler=prepare_critpt)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return common.run_preparation(parser, argv)


if __name__ == "__main__":
    main()
