# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline graders for local JSONL benchmarks. No hosted judge and no code execution."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from difflib import SequenceMatcher
from typing import Callable

from evaluation import data_utils as common

_BOX = re.compile(r"(?:\\boxed|\\fbox)\s*\{")
_FRAC = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_SQRT_BR = re.compile(r"\\sqrt\s*\{([^{}]+)\}")
_SQRT_N = re.compile(r"\\sqrt\s*([0-9]+)")
_IMPLIED = (
    (re.compile(r"(\d)\s*\("), r"\1*("),
    (re.compile(r"\)\s*(\d)"), r")*\1"),
    (re.compile(r"\)\s*\("), r")*("),
    (re.compile(r"(\d)\s*(pi|sqrt|E)\b"), r"\1*\2"),
    (re.compile(r"(pi|E)\s*\("), r"\1*("),
)
_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def extract_boxed(text: str) -> str | None:
    """Return the content of the last \\boxed / \\fbox group, or None."""
    if not isinstance(text, str) or not text:
        return None
    start = None
    for match in _BOX.finditer(text):
        start = match.end()
    if start is not None:
        depth = 1
        for i in range(start, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                return text[start:i]
    return None


def _rewrite_latex(expr: str) -> str:
    text = expr.strip()
    text = text.replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")
    text = text.replace(r"\left", "").replace(r"\right", "")
    text = text.replace(r"\cdot", "*").replace(r"\times", "*")
    text = text.replace(r"\pi", "pi").replace(r"\Pi", "pi")
    for _ in range(8):
        updated = _FRAC.sub(r"(\1)/(\2)", text)
        updated = _SQRT_BR.sub(r"sqrt(\1)", updated)
        updated = _SQRT_N.sub(r"sqrt(\1)", updated)
        if updated == text:
            break
        text = updated
    text = text.replace("{", "(").replace("}", ")")
    text = text.replace("^", "**")
    text = text.replace(r"\,", " ").replace(r"\!", "")
    for pattern, repl in _IMPLIED:
        text = pattern.sub(repl, text)
    return text.strip()


def parse_math(expr: str):
    """Read a small, bounded arithmetic grammar. Do not evaluate completion text."""
    if not isinstance(expr, str) or not expr.strip() or len(expr) > 256:
        return None
    import sympy

    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sympy.Rational(ast.get_source_segment(text, node))
        if isinstance(node, ast.Name) and node.id == "pi":
            return sympy.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            return _ARITHMETIC[type(node.op)](convert(node.left), convert(node.right))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and type(node.right.value) is int:
                base = convert(node.left)
                if node.right.value <= 12 and base.is_Rational and len(str(base)) <= 64:
                    return base**node.right.value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "sqrt" and len(node.args) == 1 and not node.keywords:
                arg = convert(node.args[0])
                if arg.is_Rational and 0 <= arg <= 10**12 and arg.q <= 10**12:
                    return sympy.sqrt(arg)
        raise ValueError("unsupported math expression")

    text = _rewrite_latex(expr)
    if not re.fullmatch(r"[0-9pisqrt.()+*/\s-]+", text):
        return None
    try:
        tree = ast.parse(text, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 64:
            return None
        value = convert(tree.body)
        return value if value.is_real and value.is_finite else None
    except (ArithmeticError, ValueError, SyntaxError, TypeError, RecursionError):
        return None


def math_equal(prediction: str, gold: str) -> bool:
    """Symbolic equality after extracting a boxed answer when present."""
    boxed = extract_boxed(prediction)
    candidate = boxed if boxed is not None else prediction.strip()
    left = parse_math(candidate)
    right = parse_math(gold)
    if right is None:
        raise ValueError("unsupported reference answer for math_boxed")
    if left is None:
        return False
    try:
        return bool(left == right or (left - right).expand() == 0)
    except (ArithmeticError, ValueError, TypeError):
        return False


def extract_json_value(text: str, *, default=None):
    """Parse a JSON value from raw model text, preferring fenced or trailing JSON."""
    if not isinstance(text, str) or not text.strip():
        return default
    stripped = text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", stripped, re.IGNORECASE)
    if fence:
        stripped = fence.group(1).strip()
    try:
        return json.loads(stripped)
    except (ValueError, RecursionError):
        pass
    for opener, closer in (("[", "]"), ("{", "}")):
        start = stripped.find(opener)
        end = stripped.rfind(closer)
        if start >= 0 and end > start:
            try:
                return json.loads(stripped[start : end + 1])
            except (ValueError, RecursionError):
                continue
    return default


def _same_json(got, target):
    # Python treats booleans as integers, including inside lists and objects.
    if isinstance(got, bool) or isinstance(target, bool):
        return got is target
    if isinstance(got, dict) and isinstance(target, dict):
        return got.keys() == target.keys() and all(
            _same_json(got[k], v) for k, v in target.items()
        )
    if isinstance(got, list) and isinstance(target, list):
        return len(got) == len(target) and all(_same_json(a, b) for a, b in zip(got, target))
    if isinstance(got, float) and not math.isfinite(got):
        return False
    return got == target


def json_equal(prediction: str, gold: str) -> bool:
    """Compare canonical JSON values; gold must be valid JSON."""
    try:
        target = json.loads(gold) if isinstance(gold, str) else gold
        return _same_json(extract_json_value(prediction, default=object()), target)
    except (ValueError, RecursionError):
        return False


def exact_match(prediction: str, gold: str) -> bool:
    return prediction.strip() == gold.strip()


def pencil_board(prediction: str, url: str) -> bool:
    """Replay only permitted play actions, then check the final board, not a reference trace."""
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
    puzzle = common.load_puzzle(url)
    for move in moves:
        puzzle.send_move(move)
    return bool(puzzle.is_complete())


def mrcr_score(prediction: str, answer: str, prefix: str) -> float:
    """OpenAI's grade(): exact prefix gate, then ratio with default autojunk."""
    common.text(prefix, "prefix")
    if not prediction.startswith(prefix):
        return 0.0
    prediction = prediction.removeprefix(prefix)
    answer = answer.removeprefix(prefix)
    return SequenceMatcher(None, prediction, answer).ratio()


def resolve(name: str) -> Callable[[str, str], bool]:
    table = {
        "pencil_board": pencil_board,
        "exact_match": exact_match,
        "math_boxed": math_equal,
        "json_equal": json_equal,
    }
    if name not in table:
        raise ValueError(f"unknown grader {name!r}; expected one of {sorted(table)}")
    return table[name]
