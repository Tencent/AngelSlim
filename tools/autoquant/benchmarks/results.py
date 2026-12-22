# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation contract shared by the benchmark adapter and local experiment tracker."""

from __future__ import annotations

import math
from numbers import Real


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{label}: expected a finite number, got {value!r}")
    return float(value)


def task_verdict(details):
    statuses = {row["verdict"] for row in details.values()}
    if "fail" in statuses:
        return "fail"
    return "pass" if statuses == {"pass"} else "unassessed"


def compare(baseline, candidate):
    """Lower-is-better metrics invert the allowed direction, not the displayed delta."""
    if not baseline.get("baseline") or candidate.get("baseline"):
        raise ValueError("expected BF16 baseline and candidate results")
    if not baseline.get("protocol") or candidate.get("protocol") != baseline["protocol"]:
        raise ValueError("different benchmark protocols; rerun with the same settings")
    tasks = baseline["tasks"]
    if not tasks or tasks.keys() != candidate["tasks"].keys():
        raise ValueError("different or missing benchmark tasks")
    details = {}
    for name, ref in tasks.items():
        test = candidate["tasks"][name]
        for key in ("metric", "scale", "higher_is_better", "n", "sample_hash", "version"):
            if ref[key] != test[key]:
                raise ValueError(f"{name}: different {key}")
        if not ref["sample_hash"] or ref["n"] <= 0 or type(ref["higher_is_better"]) is not bool:
            raise ValueError(f"{name}: unverified evaluation samples")
        before = number(ref["score"], name)
        after = number(test["score"], name)
        delta = after - before
        budget = ref.get("allowed_drop")
        if test.get("allowed_drop") != budget:
            raise ValueError(f"{name}: changed allowed_drop")
        verdict = "unassessed"
        if budget is not None:
            if number(budget, name) < 0:
                raise ValueError(f"{name}: negative allowed_drop")
            loss = -delta if ref["higher_is_better"] else delta
            verdict = (
                "pass" if loss <= budget or math.isclose(loss, budget, abs_tol=1e-12) else "fail"
            )
        details[name] = {
            "baseline": before,
            "score": after,
            "delta": delta,
            "allowed_drop": budget,
            "verdict": verdict,
        }
    return task_verdict(details), details
