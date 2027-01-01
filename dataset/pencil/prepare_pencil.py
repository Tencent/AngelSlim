# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare Pencil Puzzle Bench boards or diagnostic move-list examples."""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import data_utils as common  # noqa: E402

PENCIL_PROMPT = (
    "Solve the pencil puzzle below. Reply with a JSON array of pzpr.js moves "
    'only, for example ["mouse,left,3,5", "key,1"]. Do not wrap the array '
    "in markdown.\n\n"
    "puzzle_type: {pid}\n"
    "puzzlink_url: {url}\n"
    "width: {width}\n"
    "height: {height}\n"
)


PENCIL_XOR_KEY = b"ppbench"


def prompt(url, pid):
    puzzle = common.load_puzzle(url)
    rules = puzzle.get_rules_text()
    state = puzzle.get_string_repr()
    if puzzle.pid != pid or not rules or not state or puzzle.is_complete():
        raise ValueError(f"{pid}: missing rules, PID mismatch or already solved board")
    return (
        f"Solve this {pid} puzzle.\nRules:\n{rules}\nBoard (pzpr file format):\n{state}\n"
        "Return only a JSON array of pzpr play moves. Cell centres use odd x,y starting "
        'at 1,1 (top left). Examples: "mouse,left,1,1", "mouse,right,3,1", '
        '"mouse,left,1,1,1,3", "key,1". Do not edit clues or change board settings.'
    )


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


def prepare_pencil(args: argparse.Namespace) -> Path:
    out = []
    for row in common.local_rows(args.input):
        if not isinstance(row, dict):
            raise ValueError("expected a pencil record")
        url = row.get("puzzlink_url") or row.get("puzzle_url")
        pid = row.get("pid")
        if not isinstance(url, str) or not url.strip():
            raise ValueError("pencil row missing puzzlink_url")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError("pencil row missing pid")
        item = {"pid": pid.strip(), "puzzlink_url": url.strip()}
        if "turns" in row:
            if not args.board:
                raise ValueError("bundled Pencil questions contain no solutions; use --board")
            common.check_puzzle_url(url)
            board, _ = common.question_fields(row, "pencil", has_reference=False)
            item.update(benchmark="pencil_board", prompt=board, answer=url)
        elif args.board:
            item.update(benchmark="pencil_board", prompt=prompt(url, pid), answer=url)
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
    common.write_jsonl(path, out)
    mode = "ppbench board replay" if args.board else "move-list smoke only; no eligibility"
    print(f"{path}: {len(out)} pencil items ({mode})")
    return path


def add_arguments(parser):
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=common.positive_int)
    parser.add_argument("--board", action="store_true", help="render board and use ppbench replay")
    parser.set_defaults(handler=prepare_pencil)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    return common.run_preparation(parser, argv)


if __name__ == "__main__":
    main()
