# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-shot text puzzles. The optional ppbench engine, not a move list, checks the board."""

from __future__ import annotations

import json
import re


def check_url(url):
    # ppbench expects a puzz.link encoding and opens it in its local JS engine.
    if not isinstance(url, str) or not re.fullmatch(
        r"https?://puzz\.link/p\?[a-z0-9]+/[a-zA-Z0-9./_~+!%:=,-]+", url
    ):
        raise ValueError("expected a canonical puzz.link puzzle URL")


def _fresh(url):
    check_url(url)
    from ppbench import Puzzle

    return Puzzle.from_url(url)


def prompt(url, pid):
    puzzle = _fresh(url)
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


def solved(prediction, url):
    block = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", prediction, re.S | re.I)
    try:
        moves = json.loads(block[1] if block else prediction)
    except (ValueError, RecursionError):
        return False
    if not isinstance(moves, list) or not 0 < len(moves) <= 8192:
        return False
    # Restrict to play actions. Never forward arbitrary board/config commands.
    for move in moves:
        if not isinstance(move, str) or not re.fullmatch(
            r"mouse,(?:left|right)(?:x[2-9])?(?:,\d{1,3},\d{1,3}){1,64}"
            r"|key,[a-zA-Z0-9_-]{1,16}|cursor,\d{1,3},\d{1,3}",
            move,
        ):
            return False
    puzzle = _fresh(url)
    for move in moves:
        puzzle.send_move(move)
    return bool(puzzle.is_complete())
