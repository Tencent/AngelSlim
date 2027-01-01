#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Record local PTQ stages and create a model card only after the tracker accepts a run."""

import argparse
import fcntl
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.data_utils import read_json, write_json  # noqa: E402

STAGES = (
    "pending",
    "calibrating",
    "quantizing",
    "quantized",
    "scoring",
    "scored",
    "evaluating",
    "done",
    "failed",
)
ARTIFACTS = ("config", "ckpt", "kl", "eval", "manifest")


def variant_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name):
        raise ValueError(f"expected a single variant name, got {name!r}")
    return name


def variant_dir(run_dir, variant):
    folder = run_dir / variant_name(variant)
    if folder.is_symlink():
        raise ValueError(f"refusing to write through symlink {folder}")
    return folder


def record(run_dir, variant, stage, note="", **artifacts):
    """Write the same journal entry for the Python producer and the CLI."""
    run_dir = Path(run_dir).expanduser().resolve()
    folder = variant_dir(run_dir, variant)
    if stage not in STAGES or (stage == "failed" and not note.strip()):
        raise ValueError("use a valid stage and include --note for failures")
    unknown = artifacts.keys() - set(ARTIFACTS)
    if unknown:
        raise ValueError(f"unknown artifacts: {sorted(unknown)}")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "state.json"
    # Lock the whole read-modify-write across experiment groups, not just the rename.
    with (run_dir.parent / "MEMORY.md").open("a", encoding="utf-8") as memory:
        fcntl.flock(memory, fcntl.LOCK_EX)
        state = read_json(path) if path.exists() else {}
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        state.update(name=variant, stage=stage, updated_at=now, note=note)
        for field, value in artifacts.items():
            if value is not None:
                state[field + "_path"] = str(Path(value).expanduser().resolve())
        write_json(path, state)
        text = " ".join(note.splitlines())
        memory.write(f"- {now} `{run_dir.name}/{variant}` **{stage}** {text}\n")
    return path


def model_card(run_dir, variant, note, baseline):
    """Recheck the current local gate before creating a new, non-published card."""
    from tools.autoquant.track import snapshot

    folder = variant_dir(run_dir, variant)
    summary = snapshot(run_dir, baseline_path=baseline)
    result = summary["variants"].get(variant, {})
    if result.get("stage") != "done" or variant not in summary["eligible"]:
        raise ValueError("a model card requires a completed, eligible candidate")
    manifest = read_json(folder / "manifest.json")
    scores = result["kl"]
    fallbacks = manifest.get("gptq_fallbacks")
    if fallbacks is None:
        fallbacks = "not reported by the native PTQ pipeline"
    lines = [
        f"# {run_dir.name} / {variant}",
        "",
        f"- BF16: `{manifest['model_path']}`",
        f"- Pipeline: `{manifest.get('pipeline', 'PTQWeightOnly')}`",
        f"- Formats: `{manifest.get('formats') or manifest.get('method', 'mixed')}`",
        f"- Configuration: `{manifest['config_path']}`",
        f"- Checkpoint: `{manifest['ckpt_path']}`",
        f"- Calibration SHA-256: `{manifest['inputs']['data']['sha256'] or 'data-free'}`",
        f"- Matched tensors: `{manifest['group_hits']}`",
        f"- Expert fallback layers: `{manifest['fallback_layers']}`",
        f"- GPTQ to RTN fallbacks: `{fallbacks}`",
        f"- Observed KL and benchmark kernels: `{result['actual_kernels']}`",
        f"- FKL: {scores['fkl']}; entropy-weighted flip: {scores['ent_w_top1_flip']}",
        "",
        "## Downstream results",
        "",
    ]
    for task, row in result["tasks"].items():
        lines.append(
            f"- {task} ({summary['baseline'][task]['metric']}): {row['score']}, "
            f"BF16 {row['baseline']}, delta {row['delta']:+g}, budget {row['allowed_drop']}"
        )
    lines.extend(["", "## Selection evidence, performance and limitations", "", note, ""])
    path = folder / "model_card.md"
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="WORK_DIR/<group>")
    sub = parser.add_subparsers(dest="command", required=True)
    update = sub.add_parser("set")
    update.add_argument("variant")
    update.add_argument("--stage", required=True, choices=STAGES)
    for key in ARTIFACTS:
        update.add_argument("--" + key, type=Path)
    update.add_argument("--note", default="")
    listing = sub.add_parser("ls")
    listing.add_argument("--json", action="store_true")
    card = sub.add_parser("card", help="create a local card after evaluation")
    card.add_argument("variant")
    card.add_argument("--note", required=True, help="selection evidence and limitations")
    card.add_argument("--baseline-json", type=Path)
    for command in (listing, update, card):
        command.add_argument("--run-dir", type=Path, default=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not args.run_dir:
        parser.error("give --run-dir WORK_DIR/<group>")
    run_dir = args.run_dir.expanduser().resolve()
    try:
        if args.command == "set":
            artifacts = {k: getattr(args, k) for k in ARTIFACTS}
            print(record(run_dir, args.variant, args.stage, args.note, **artifacts))
        elif args.command == "card":
            print(model_card(run_dir, args.variant, args.note, args.baseline_json))
        else:
            states = [read_json(p) for p in sorted(run_dir.glob("*/state.json"))]
            if args.json:
                print(json.dumps(states, ensure_ascii=False, indent=2))
            else:
                for state in states:
                    print(state["name"], state["stage"], state.get("note", ""), sep="\t")
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
