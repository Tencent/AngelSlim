# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Join local experiment state, KL and benchmark results without modifying stage records."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.data_utils import (  # noqa: E402
    atomic_output,
    model_id,
    number,
    read_json,
    write_json,
)
from tools.autoquant.judger import execution  # noqa: E402
from tools.autoquant.judger import metrics as kl_metrics  # noqa: E402
from tools.autoquant.judger.report import collect  # noqa: E402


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


def verify(name, state, manifest, kl, baseline, result, control):
    if state.get("name", name) != name or result["name"] != name or kl["name"] != name:
        raise ValueError("variant identity mismatch")
    if result["model_id"] != kl["model_id"] or baseline["model_id"] != kl["reference_model_id"]:
        raise ValueError("benchmark and KL used different checkpoints")
    execution.check_control(
        control,
        reference_id=kl["reference_id"],
        model_id=baseline["model_id"],
        protocol=kl.get("protocol"),
        actual=baseline.get("execution"),
    )
    if not isinstance(kl.get("kernels"), dict) or result.get("kernels") != kl["kernels"]:
        raise ValueError("different requested candidate kernels")
    execution.require_same(kl.get("execution"), result.get("execution"), "KL vs benchmark")
    # The two tasks can have different context lengths and batch sizes, not
    # different inference semantics or library versions.
    k, b = kl["protocol"], result["protocol"]
    if (
        b.get("backend") != "vllm"
        or k["runtime"] != b["runtime"]
        or k.get("bf16_options") != b.get("bf16_options")
        or any(
            k["options"].get(key) != b["options"].get(key)
            for key in (
                "dtype",
                "tensor_parallel_size",
                "attention_backend",
                "block_size",
                "seed",
                "language_model_only",
                "hf_overrides",
                "async_scheduling",
            )
        )
    ):
        raise ValueError("different runtime or numerical settings for KL and benchmark")
    tp = k["options"].get("tensor_parallel_size", 1)
    if any(len(item["execution"]["workers"]) != tp for item in (kl, control)):
        raise ValueError("execution evidence does not cover the requested TP ranks")
    if manifest is not None:
        if manifest.get("ckpt_id") != kl["model_id"]:
            raise ValueError("checkpoint does not match the quantization manifest")
        if manifest["inputs"]["model_id"] != baseline["model_id"]:
            raise ValueError("quantization used another base model")
    if model_id(state.get("ckpt_path") or result["model"]) != kl["model_id"]:
        raise ValueError("checkpoint has changed since scoring")


def snapshot(run, baseline_path=None, cache=None):
    run = Path(run)
    baseline_path = baseline_path or run / "baseline" / "metrics.json"
    baseline = read_json(baseline_path) if baseline_path.is_file() else None
    # Finalists may have a second, independently measured set of required tasks.
    # Never promote a validation-only pass after the holdout gate is enabled.
    holdout = run / "holdout"
    needs_holdout = holdout.is_dir()
    final_path = holdout / "baseline" / "metrics.json"
    final = read_json(final_path) if final_path.is_file() else None
    tasks = dict(baseline["tasks"]) if baseline else {}
    if final:
        for task, info in final["tasks"].items():
            key = f"holdout/{task}"
            if key in tasks:
                raise ValueError(f"duplicate task name {key}")
            tasks[key] = info
    check = (cache or run / "baseline" / "ref") / "self_check.json"
    control = read_json(check) if check.is_file() else None
    states = {p.parent.name: read_json(p) for p in run.glob("*/state.json")}
    evaluations = {p.parent.name: p for p in (run / "eval").glob("*/metrics.json")}
    scores = {k: v for k, v in collect(run / "kl").items() if not v.get("bf16_control")}
    names = {p.stem for p in (run / "configs").glob("*.yaml")}
    names.update(states)
    names.update(evaluations)
    names.update(scores)
    rows = {}
    eligible = []
    for name in sorted(names):
        state = states.get(name, {})
        stage = state.get("stage", "untracked")
        kl = scores.get(name)
        metrics = evaluations.get(name)
        row = {
            "stage": stage,
            "note": state.get("note", ""),
            "verdict": "unassessed",
            "kl": kl["mean"] if kl else {},
            "actual_kernels": execution.describe_run(kl.get("execution") if kl else None),
            "kl_warning": (kl.get("quality") or {}).get("warning", "") if kl else "",
            "tasks": {},
        }
        rows[name] = row
        if stage == "failed":
            row["verdict"] = "failed"
            continue
        if kl and execution.is_diagnostic(kl):
            row["reason"] = "runtime QDQ diagnostic, not an exported candidate"
            continue
        if stage not in ("untracked", "done"):
            row["reason"] = "awaiting completion"
            continue
        if baseline is None or metrics is None:
            row["reason"] = "missing baseline" if baseline is None else "awaiting evaluation"
            continue
        try:
            result = read_json(metrics)
            row["benchmark_kernels"] = execution.describe_run(result.get("execution"))
            if not kl:
                row["reason"] = "awaiting KL"
                continue
            path = run / name / "manifest.json"
            manifest = read_json(path) if path.is_file() else None
            verify(name, state, manifest, kl, baseline, result, control)
            verdict, row["tasks"] = compare(baseline, result)
            quality = kl_metrics.quality(kl)
            if not quality["rankable"]:
                row["kl_warning"] = quality["warning"]
                row["reason"] = "KL not suitable for selection"
                continue
            row["verdict"] = verdict
            if needs_holdout:
                row["validation_verdict"] = verdict
                path = holdout / "eval" / name / "metrics.json"
                if not final or not path.is_file():
                    if verdict != "fail":
                        row.update(verdict="unassessed", reason="awaiting holdout evaluation")
                    continue
                evaluation = read_json(path)
                verify(name, state, manifest, kl, final, evaluation, control)
                validation_hashes = {t["sample_hash"] for t in baseline["tasks"].values()}
                if any(t["sample_hash"] in validation_hashes for t in final["tasks"].values()):
                    raise ValueError("holdout reuses a validation sample set")
                row["holdout_verdict"], details = compare(final, evaluation)
                row["tasks"].update({f"holdout/{k}": v for k, v in details.items()})
                row["verdict"] = task_verdict(row["tasks"])
            if row["verdict"] == "unassessed":
                row["reason"] = "missing allowed_drop"
            elif row["verdict"] == "pass":
                # Standalone evaluations can report scores without certifying a PTQ export.
                if stage != "done" or manifest is None:
                    row["reason"] = "selection requires a completed run and its PTQ manifest"
                else:
                    eligible.append(name)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            row.update(verdict="incomparable", reason=str(exc))
    return {
        "group": run.name,
        "baseline": tasks,
        "variants": rows,
        "eligible": eligible,
    }


def render(summary):
    def fmt(n):
        return "—" if n is None else f"{n:.6g}"

    lines = [
        f"# AutoQuant: {summary['group']}",
        "",
        "Eligible: " + (", ".join(summary["eligible"]) or "none"),
        "",
        "Variant | Stage | Benchmark gate | FKL | Entropy-weighted flip | Notes",
        "--- | --- | --- | --- | --- | ---",
    ]
    for name, row in summary["variants"].items():
        note = "; ".join(filter(None, [row.get("reason"), row.get("kl_warning"), row["note"]]))
        note = " ".join(note.splitlines()).replace("|", r"\|")
        lines.append(
            f"{name} | {row['stage']} | {row['verdict']} | {fmt(row['kl'].get('fkl'))} | "
            f"{fmt(row['kl'].get('ent_w_top1_flip'))} | {note}"
        )
    lines += ["", "## Observed candidate kernels", ""]
    for name, row in summary["variants"].items():
        current = row["actual_kernels"]
        measured = row.get("benchmark_kernels")
        detail = (
            f"KL: {current}; benchmark: {measured}"
            if measured and measured != current
            else current
        )
        lines.append(f"- {name}: {detail}")
    for task, base in summary["baseline"].items():
        direction = "higher" if base["higher_is_better"] else "lower"
        lines += [
            "",
            f"## {task} ({base['metric']}, {direction} is better)",
            "",
            f"BF16: {fmt(base['score'])}; allowed drop: {fmt(base['allowed_drop'])}.",
            "",
            "Variant | Score | Δ vs BF16 | Verdict",
            "--- | --- | --- | ---",
        ]
        for name, row in summary["variants"].items():
            item = row["tasks"].get(task)
            if item:
                lines.append(
                    f"{name} | {fmt(item['score'])} | {item['delta']:+.6g} | {item['verdict']}"
                )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--baseline-json", type=Path, help="compatible baseline/metrics.json")
    parser.add_argument("--cache", type=Path, help="override <run-dir>/baseline/ref")
    parser.add_argument("--out", type=Path, help="default: <run-dir>/report.md")
    args = parser.parse_args(argv)
    if not args.run_dir.is_dir():
        parser.error(f"unknown group directory: {args.run_dir}")
    if args.baseline_json and not args.baseline_json.is_file():
        parser.error(f"no baseline at {args.baseline_json}")
    summary = snapshot(args.run_dir, args.baseline_json, args.cache)
    text = render(summary)
    with atomic_output(args.out or args.run_dir / "report.md") as stream:
        stream.write(text.encode())
    write_json(args.run_dir / "summary.json", summary)
    print(text, end="")


if __name__ == "__main__":
    main()
