#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Turn a linear scan and other ablations into paired, per-source sensitivity tables."""

import argparse
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluation.data_utils import read_json, write_json  # noqa: E402
from tools.autoquant.expctl import variant_name  # noqa: E402
from tools.autoquant.judger.metrics import PRIMARY  # noqa: E402
from tools.autoquant.judger.report import (  # noqa: E402
    annotate_layers,
    collect,
    compare,
)


def _layer_changes(name, variants, configs, group):
    """Prefer actual routed coverage over labels, including non-contiguous layer sets."""
    if configs is None:
        return {}
    entries = [{"variant": variant_name(v)} for v in (name, *variants)]
    for row in entries:
        if not (configs / (row["variant"] + ".yaml")).is_file():
            raise ValueError(f"missing candidate YAML for {row['variant']}")
    annotate_layers({"overall": entries, "by_source": {}}, configs, group)
    base = set(entries[0]["layers"] or [])
    return {
        r["variant"]: sorted(base.symmetric_difference(r["layers"] or [])) for r in entries[1:]
    }


def _measurement(cell):
    """Parse a legacy 'delta (t)' cell; unavailable measurements stay missing."""
    # Older tables use a Chinese prefix for "not measured".
    missing = ("not measured", "\u6d4b\u4e0d\u5230")
    if cell.lower() in {"", "-", "—", "n/a"} or cell.lower().startswith(missing):
        return None
    value, sep, tail = cell.partition("(")
    if sep and not tail.endswith(")"):
        raise ValueError(f"invalid sensitivity cell: {cell}")
    val, t = float(value), float(tail[:-1]) if sep else None
    if not math.isfinite(val) or (t is not None and not math.isfinite(t)):
        raise ValueError("non-finite sensitivity measurement")
    return {"val": val, "t": t}


def import_linear_tables(path):
    """Import display-only Markdown tables. This does not manufacture KL samples."""
    tables = []
    title = None
    header = None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("#"):
            title = line[4:].strip() if line.startswith("### ") else None
            header = None
        elif title and line.startswith("|"):
            cells = [c.replace("**", "").strip() for c in line.strip("|").split("|")]
            if header is None:
                header = cells
                rows = []
                tables.append({"name": title, "columns": header, "rows": rows})
            elif all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                continue
            else:
                if len(cells) < 3 or len(cells) != len(header):
                    raise ValueError(f"{title}: inconsistent sensitivity columns")
                labels = [int(c) if c.isdigit() else c for c in cells[:2]]
                rows.append([*labels, *(_measurement(c) for c in cells[2:])])
    if not tables or any(not t["rows"] for t in tables):
        raise ValueError("expected nonempty sensitivity tables under ### headings")
    return {
        "title": "Linear sensitivity (imported)",
        "diagnostic_only": True,
        "note": "Imported Markdown; no verified per-example scores. Not for candidate selection.",
        "tables": tables,
    }


def sensitivity(kl_dir, base_kl, out, *, configs=None, group=None, ablation=False):
    base = read_json(base_kl)
    name = base.get("name") or Path(base_kl).stem.removeprefix("kl_")
    scan = re.compile(rf"(?:{re.escape(name)}_skip_l|spl2_l)(\d+)")
    block = re.compile(r"(?:skip|block)(\d+)_(\d+)")
    candidates = {
        key: result
        for key, result in collect(kl_dir).items()
        if key != name and not result.get("bf16_control")
    }
    if not candidates:
        raise ValueError("no ablations to compare with the anchor")
    comparison = compare(candidates, base, ablation=ablation)
    axis = comparison.get("ablation_axis")
    changes = _layer_changes(name, candidates, configs, group)
    tables = defaultdict(list)
    for source, rows in comparison["by_source"].items():
        groups = defaultdict(list)
        for row in rows:
            if row.get("warning"):
                raise ValueError(f"{row['variant']}: {row['warning']}; cannot rank layers")
            variant = row["variant"]
            cells = []
            for metric in PRIMARY:
                diff = row[f"paired_{metric}"]
                cells.append({"val": diff["delta"], "t": diff["t"]})
            if ablation:
                key = "moe_ablation" if axis.startswith("moe_") else "linear_ablation"
                groups[key].append([variant, row["n"], row["fkl"], *cells])
                continue
            layers = changes.get(variant)
            single = scan.fullmatch(variant)
            interval = block.fullmatch(variant)
            if single:
                layer = int(single[1])
                if layers is not None and layers != [layer]:
                    raise ValueError(f"{variant}: scan label disagrees with routed layer change")
                groups["per_layer"].append([layer, row["n"], *cells])
            else:
                groups["variants"].append([variant, row["n"], *cells])
                if layers or (layers is None and interval):
                    label = (
                        ",".join(map(str, layers)) if layers else f"{interval[1]}-{interval[2]}"
                    )
                    groups["block4"].append([variant, label, row["n"], row["fkl"], *cells])
        for key, values in groups.items():
            x = "layer" if key == "per_layer" else "variant"
            columns = [x, "layers", "n"] if key == "block4" else [x, "n"]
            if key == "block4" or ablation:
                columns.append("fkl")
            tables[key].append(
                {
                    "name": source,
                    "columns": [*columns, *(f"Δ{metric}" for metric in PRIMARY)],
                    "rows": sorted(values, key=lambda r: r[0]),
                    "bar": {"x": x, "y": "Δfkl", "good": "low"},
                }
            )
    for key, entries in tables.items():
        path = Path(out) / f"sens_{key}.json"
        write_json(
            path,
            {
                "title": f"Sensitivity vs {name}: {key}",
                "note": "Candidate minus anchor; negative means lower error. t is paired.",
                "reference_id": base.get("reference_id"),
                "diagnostic_only": ablation,
                "ablation_axis": axis,
                "layer_group": group,
                "tables": entries,
            },
        )
        print(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kl-dir", type=Path)
    parser.add_argument("--base-kl", type=Path)
    parser.add_argument("--layers-of", type=Path, help="read actual candidate YAML routing")
    parser.add_argument("--group", help="measure layer changes in this quantization group")
    parser.add_argument("--ablation", action="store_true", help="same-checkpoint QDQ diagnostics")
    parser.add_argument("--sensitivity-md", type=Path, help="also import legacy Linear tables")
    parser.add_argument("--out", type=Path, help="defaults to the KL directory")
    args = parser.parse_args(argv)
    if bool(args.kl_dir) != bool(args.base_kl):
        parser.error("use --kl-dir and --base-kl together")
    if not args.kl_dir and not (args.sensitivity_md and args.out):
        parser.error("provide a KL comparison or --sensitivity-md with --out")
    if bool(args.layers_of) != bool(args.group):
        parser.error("use --layers-of and --group together")
    if args.layers_of and not args.kl_dir:
        parser.error("--layers-of requires a KL comparison")
    if args.ablation and (args.layers_of or args.sensitivity_md):
        parser.error("keep runtime ablations separate from recipe scans and Markdown imports")
    out = args.out or args.kl_dir
    imported = import_linear_tables(args.sensitivity_md) if args.sensitivity_md else None
    if args.kl_dir:
        sensitivity(
            args.kl_dir,
            args.base_kl,
            out,
            configs=args.layers_of,
            group=args.group,
            ablation=args.ablation,
        )
    if imported:
        path = out / "sens_linear_ablation.json"
        write_json(path, imported)
        print(path)


if __name__ == "__main__":
    main()
