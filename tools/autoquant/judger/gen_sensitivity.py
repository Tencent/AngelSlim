#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Turn a linear scan and other ablations into paired, per-source sensitivity tables."""

import argparse
import re
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tools.autoquant.judger.artifacts import read_json, write_json  # noqa: E402
from tools.autoquant.judger.metrics import PRIMARY  # noqa: E402
from tools.autoquant.judger.report import collect, compare  # noqa: E402


def sensitivity(kl_dir, base_kl, out):
    base = read_json(base_kl)
    name = base.get("name") or Path(base_kl).stem.removeprefix("kl_")
    scan = re.compile(rf"{re.escape(name)}_skip_l(\d+)$")
    candidates = {
        key: result
        for key, result in collect(kl_dir).items()
        if key != name and not result.get("bf16_control")
    }
    if not candidates:
        raise ValueError("no ablations to compare with the anchor")
    scores = compare(candidates, base)["by_source"]
    tables = {"per_layer": [], "variants": []}
    for source, rows in scores.items():
        groups = {"per_layer": [], "variants": []}
        for row in rows:
            if row.get("warning"):
                raise ValueError(f"{row['variant']}: {row['warning']}; cannot rank layers")
            match = scan.fullmatch(row["variant"])
            group = "per_layer" if match else "variants"
            label = int(match[1]) if match else row["variant"]
            cells = [label, row["n"]]
            for metric in PRIMARY:
                diff = row[f"paired_{metric}"]
                cells.append({"val": diff["delta"], "t": diff["t"]})
            groups[group].append(cells)
        for group, values in groups.items():
            if not values:
                continue
            x = "layer" if group == "per_layer" else "variant"
            tables[group].append(
                {
                    "name": source,
                    "columns": [x, "n", *(f"Δ{metric}" for metric in PRIMARY)],
                    "rows": sorted(values, key=lambda r: r[0]),
                    "bar": {"x": x, "y": "Δfkl", "good": "low"},
                }
            )
    for group, entries in tables.items():
        if entries:
            path = Path(out) / f"sens_{group}.json"
            write_json(
                path,
                {
                    "title": f"Sensitivity vs {name}: {group}",
                    "note": "Ablation minus anchor; negative means lower error. t is paired.",
                    "reference_id": base.get("reference_id"),
                    "tables": entries,
                },
            )
            print(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kl-dir", type=Path, required=True)
    parser.add_argument("--base-kl", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="defaults to the KL directory")
    args = parser.parse_args(argv)
    sensitivity(args.kl_dir, args.base_kl, args.out or args.kl_dir)


if __name__ == "__main__":
    main()
