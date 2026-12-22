# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Convert public offline datasets into AutoQuant local JSONL (or CritPt packs).

Does not download by default, does not call hosted judges, and does not execute
model-generated code. Apex is CC BY-NC-SA 4.0 — keep redistribution out of this
repository and respect non-commercial terms when using the data.
"""

from __future__ import annotations

import argparse
import base64
import json
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from . import choice, long_context, pencil
else:
    import choice
    import long_context
    import pencil

APEX_PROMPT = (
    "Solve the following competition problem. Put the final answer after the "
    "solution inside \\boxed{{}}.\n\n{problem}"
)

PENCIL_PROMPT = (
    "Solve the pencil puzzle below. Reply with a JSON array of pzpr.js moves "
    'only, for example ["mouse,left,3,5", "key,1"]. Do not wrap the array '
    "in markdown.\n\n"
    "puzzle_type: {pid}\n"
    "puzzlink_url: {url}\n"
    "width: {width}\n"
    "height: {height}\n"
)

CRITPT_PROMPT = (
    "You are solving a research-level physics challenge. Read the problem and "
    "fill the Python template so that `answer()` returns the required value. "
    "Return only a complete Python module that defines `answer`.\n\n"
    "# Problem\n{problem}\n\n# Template\n```python\n{template}\n```\n"
)

PENCIL_XOR_KEY = b"ppbench"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with long_context.staged_output(path) as target:
        with target.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _load_json_records(path: Path) -> list[dict]:
    rows = list(long_context.local_rows(path))
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{path}: expected JSON objects")
    return rows


def _load_hf_rows(dataset_id: str, split: str, allow_downloads: bool) -> list[dict]:
    if not allow_downloads:
        raise ValueError("pass --allow-downloads to load a Hugging Face dataset id")
    from datasets import load_dataset

    table = load_dataset(dataset_id, split=split)
    return [dict(row) for row in table]


def _decode_pencil_solution(record: dict) -> dict:
    if isinstance(record.get("solution"), dict):
        return record["solution"]
    enc = record.get("solution_enc")
    if not isinstance(enc, str) or not enc:
        raise ValueError("pencil record needs solution or solution_enc")
    raw = base64.b64decode(enc)
    plain = bytes(byte ^ PENCIL_XOR_KEY[i % len(PENCIL_XOR_KEY)] for i, byte in enumerate(raw))
    solution = json.loads(plain.decode())
    if not isinstance(solution, dict):
        raise ValueError("decoded pencil solution must be an object")
    return solution


def prepare_apex(args: argparse.Namespace) -> Path:
    if args.input:
        rows = _load_json_records(Path(args.input))
    else:
        rows = _load_hf_rows("MathArena/apex_2025", args.split, args.allow_downloads)
    out = []
    for row in rows:
        problem = row.get("problem")
        answer = row.get("answer")
        if not isinstance(problem, str) or not problem.strip():
            raise ValueError("apex row missing problem text")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("apex row missing answer text")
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
    _write_jsonl(path, out)
    print(f"{path}: {len(out)} apex items (CC BY-NC-SA 4.0; do not vendor into git)")
    return path


def prepare_pencil(args: argparse.Namespace) -> Path:
    out = []
    for row in long_context.local_rows(args.input):
        if not isinstance(row, dict):
            raise ValueError("expected a pencil record")
        url = row.get("puzzlink_url") or row.get("puzzle_url")
        pid = row.get("pid")
        if not isinstance(url, str) or not url.strip():
            raise ValueError("pencil row missing puzzlink_url")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError("pencil row missing pid")
        item = {"pid": pid.strip(), "puzzlink_url": url.strip()}
        if args.board:
            item.update(benchmark="pencil_board", prompt=pencil.prompt(url, pid), answer=url)
        else:
            solution = _decode_pencil_solution(row)
            moves = solution.get("moves_required") or solution.get("moves_full")
            if not isinstance(moves, list) or not moves:
                raise ValueError("pencil solution missing moves_required/moves_full")
            item.update(
                benchmark="pencil_moves",
                prompt=PENCIL_PROMPT.format(
                    pid=pid.strip(),
                    url=url.strip(),
                    width=row.get("width", ""),
                    height=row.get("height", ""),
                ),
                answer=json.dumps(moves, ensure_ascii=False, separators=(",", ":")),
            )
        out.append(item)
        if len(out) == args.limit:
            break
    if not out:
        raise ValueError("pencil conversion produced no rows")
    path = Path(args.output)
    _write_jsonl(path, out)
    mode = "ppbench board replay" if args.board else "move-list smoke only; no eligibility"
    print(f"{path}: {len(out)} pencil items ({mode})")
    return path


def prepare_critpt(args: argparse.Namespace) -> Path:
    if args.input:
        rows = _load_json_records(Path(args.input))
    else:
        rows = _load_hf_rows("CritPt-Benchmark/CritPt", args.split, args.allow_downloads)
    out_dir = Path(args.output)
    if out_dir.exists():
        raise ValueError("critpt requires a new output directory")
    prompts = []
    templates = {}
    for row in rows:
        problem_id = row.get("problem_id")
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
    with long_context.staged_output(out_dir) as pack:
        pack.mkdir(mode=0o700)
        _write_jsonl(pack / "prompts.jsonl", prompts)
        (pack / "templates.json").write_text(
            json.dumps(templates, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(f"{out_dir}: {len(prompts)} critpt prompts (offline pack; no local score)")
    return out_dir


def pack_critpt(args: argparse.Namespace) -> Path:
    templates = json.loads(Path(args.templates).read_text(encoding="utf-8"))
    if not isinstance(templates, dict) or not templates:
        raise ValueError("templates.json must map problem_id -> metadata")
    generations = _load_json_records(Path(args.generations))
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
            "source": "angelslim-autoquant",
            "total_submissions": len(submissions),
            "timestamp": stamp,
            "note": "Offline pack only. Score with the official CritPt harness.",
        },
    }
    path = Path(args.output)
    if path.resolve() in (args.generations.resolve(), args.templates.resolve()):
        raise ValueError("output must not overwrite CritPt inputs")
    with long_context.staged_output(path) as target:
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(f"{path}: packed {len(submissions)} CritPt submissions (not scored here)")
    return path


def write_example_yaml(args: argparse.Namespace) -> Path:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        "# Example holdout tasks for public suites. Point data_path at prepared JSONL.\n"
        "# Set allowed_drop only from an explicit pre-lock budget. CritPt is not listed:\n"
        "# its official score is external and must not enter track.py as a local exact_match.\n"
        "tasks:\n"
        "  apex_2025:\n"
        "    data_path: apex_2025.jsonl\n"
        "    grader: math_boxed\n"
        "    max_gen_toks: 8192\n"
        "    scale: 100\n"
        "    allowed_drop: null\n"
        "  pencil_golden_30:\n"
        "    data_path: pencil_golden_30.jsonl\n"
        "    grader: pencil_board  # pencil --board, requires ppbench + Node.js\n"
        "    max_gen_toks: 4096\n"
        "    scale: 100\n"
        "    allowed_drop: null\n"
        "  # mrcr_2needle_8k:\n"
        "  #   data_path: mrcr_2needle_8k.jsonl\n"
        "  #   grader: mrcr\n"
        "  #   max_gen_toks: 4096\n"
        "  #   allowed_drop: null\n"
    )
    path.write_text(text, encoding="utf-8")
    print(path)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for task in choice.TASKS:
        choices = sub.add_parser(task, help="local zero-shot one-letter comparison")
        choices.add_argument("--input", type=Path, required=True, nargs="+")
        choices.add_argument("--output", type=Path, required=True)
        choices.add_argument("--hf", type=Path, required=True, help="local tokenizer directory")
        choices.add_argument("--no-thinking", action="store_true")
        choices.add_argument("--limit", type=long_context._positive)
        choices.set_defaults(handler=choice.prepare)

    apex = sub.add_parser("apex", help="MathArena Apex 2025 -> local JSONL")
    apex.add_argument("--input", type=Path, help="local JSON/JSONL export")
    apex.add_argument("--output", type=Path, required=True)
    apex.add_argument("--split", default="train")
    apex.add_argument("--allow-downloads", action="store_true")

    puzzle = sub.add_parser("pencil", help="Pencil Puzzle Bench JSONL -> local JSONL")
    puzzle.add_argument("--input", type=Path, required=True)
    puzzle.add_argument("--output", type=Path, required=True)
    puzzle.add_argument("--limit", type=int)
    puzzle.add_argument("--board", action="store_true", help="render board and use ppbench replay")

    critpt = sub.add_parser("critpt", help="CritPt HF/local rows -> offline prompt pack")
    critpt.add_argument("--input", type=Path, help="local JSON/JSONL export")
    critpt.add_argument("--output", type=Path, required=True, help="output directory")
    critpt.add_argument("--split", default="train")
    critpt.add_argument("--allow-downloads", action="store_true")

    pack = sub.add_parser("critpt-pack", help="Pack generations into a CritPt batch JSON")
    pack.add_argument("--templates", type=Path, required=True)
    pack.add_argument("--generations", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    pack.add_argument("--model", default="local-checkpoint")
    pack.add_argument("--generation-config", default="")

    example = sub.add_parser("example-yaml", help="Write an example tasks.yaml")
    example.add_argument("--output", type=Path, required=True)
    long_context.add_parsers(sub)

    args = parser.parse_args(argv)
    try:
        if hasattr(args, "handler"):
            return args.handler(args)
        if getattr(args, "input", None) and args.input.resolve() == args.output.resolve():
            raise ValueError("output must not overwrite the source")
        if getattr(args, "limit", None) is not None and args.limit <= 0:
            raise ValueError("--limit must be positive")
        if args.command == "apex":
            return prepare_apex(args)
        if args.command == "pencil":
            return prepare_pencil(args)
        if args.command == "critpt":
            return prepare_critpt(args)
        if args.command == "critpt-pack":
            return pack_critpt(args)
        if args.command == "example-yaml":
            return write_example_yaml(args)
        raise ValueError(f"unknown command {args.command}")
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
