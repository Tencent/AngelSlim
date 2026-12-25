# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare KL scores and optionally export paired sensitivity tables by source."""

from __future__ import annotations

import argparse
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluation.data_utils import atomic_output, read_json, write_json  # noqa: E402
from tools.autoquant.expctl import variant_name  # noqa: E402
from tools.autoquant.judger import execution, metrics  # noqa: E402
from tools.autoquant.judger.metrics import PRIMARY  # noqa: E402

DIAGNOSTICS = (
    (
        "rkl",
        "jsd",
        "top1_flip",
        "ent_ref",
        "fkl_stable",
        "fkl_formula_err",
        "ref_tail",
        "cand_tail",
    ),
    ("nll", "ppl", "nll_ref", "ppl_ref", "target_in_topk", "coverage", "covered_samples"),
    ("nll_cov", "ppl_cov", "nll_ref_cov", "ppl_ref_cov", "dnll"),
)


def collect(kl_dir):
    results = {}
    for path in sorted(Path(kl_dir).glob("kl_*.json")):
        name = path.stem[3:]
        result = read_json(path)
        if result.get("name", name) != name:
            raise ValueError(f"{path}: mismatched variant name")
        results[name] = result
    return results


def indexed(result):
    rows = {}
    for row in result["samples"]:
        key = (row["source"], str(row["id"]))
        if key in rows:
            raise ValueError(f"duplicate validation (source, id): {key}")
        if any(not math.isfinite(row[m]) for m in PRIMARY):
            raise ValueError(f"non-finite score for {key}")
        rows[key] = row
    if not rows:
        raise ValueError("empty sample list")
    return rows


def paired(diffs):
    """Return the signed candidate-minus-anchor mean and paired t statistic."""
    mean = statistics.fmean(diffs)
    std = statistics.stdev(diffs) if len(diffs) > 1 else 0
    return {
        "delta": mean,
        "t": mean * math.sqrt(len(diffs)) / std if std else None,
        "n": len(diffs),
        "improved": sum(d < 0 for d in diffs),
        "worsened": sum(d > 0 for d in diffs),
    }


def compare(results, baseline=None, *, ablation=False):
    """Return overall and by-source tables, with an optional *KL* anchor, not a task score."""
    if not results:
        raise ValueError("no kl_*.json found")
    protocols = [*results.values()]
    if baseline is not None:
        protocols.append(baseline)
    if ablation:
        if not baseline or not baseline.get("model_id"):
            raise ValueError("an ablation requires an explicit anchor with a model_id")
        if any(r.get("model_id") != baseline["model_id"] for r in protocols):
            raise ValueError("runtime ablation requires the same on-disk checkpoint")
    elif any(execution.is_diagnostic(r) for r in protocols):
        raise ValueError("runtime diagnostics require --ablation; do not rank as checkpoints")
    for key in ("reference_id", "protocol", "kernels"):
        if ablation and key == "kernels":
            continue  # the intentional runtime contrast; still validate actual kernels below
        group = [r for r in protocols if key != "kernels" or not r.get("bf16_control")]
        if group and any(r.get(key) != group[0].get(key) for r in group):
            raise ValueError(f"incomparable KL runs: different {key}")
    axis = execution.check_candidates(protocols, ablation=ablation)
    risks = {name: metrics.quality(item) for name, item in results.items()}
    anchor_risk = metrics.quality(baseline) if baseline is not None else None
    data = {name: indexed(result) for name, result in results.items()}
    anchor = indexed(baseline) if baseline is not None else None
    keys = (anchor or next(iter(data.values()))).keys()
    for name, rows in data.items():
        if rows.keys() != keys:
            raise ValueError(f"{name}: validation (source, id) set differs; cannot pair")

    def table(selection):
        rows = []
        for name, values in data.items():
            row = {"variant": name, "n": len(selection)}
            row["warning"] = risks[name]["warning"] or (anchor_risk or {}).get("warning", "")
            row.update(metrics.mean_metrics([values[k] for k in selection]))
            if ablation:
                row["diagnostic_only"] = True
                row["ablation"] = results[name].get("ablation", {})
                row["kernels"] = results[name].get("kernels", {})
            for field in PRIMARY:
                if anchor and not row["warning"]:
                    diffs = [values[k][field] - anchor[k][field] for k in selection]
                    row[f"paired_{field}"] = paired(diffs)
            rows.append(row)
        # Don't impose an arbitrary exchange rate between flips and KL. A BF16
        # self-control is a diagnostic, never a candidate on the frontier.
        candidates = [
            r
            for r in rows
            if not ablation and not r["warning"] and not results[r["variant"]].get("bf16_control")
        ]
        for row in rows:
            row["frontier"] = row in candidates and not any(
                all(other[m] <= row[m] for m in PRIMARY)
                and any(other[m] < row[m] for m in PRIMARY)
                for other in candidates
            )
        return rows

    return {
        **({"ablation_axis": axis} if ablation else {}),
        "overall": table(list(keys)),
        "by_source": {
            source: table([key for key in keys if key[0] == source])
            for source in sorted({key[0] for key in keys})
        },
    }


def routed_layers(names, config_dir, group, *, allow_missing=False):
    """Use the same router as export, including ignores and group precedence."""
    import yaml

    from tools.autoquant.quant import genconfig

    indices, layers = {}, {}
    for name in names:
        path = config_dir / f"{variant_name(name)}.yaml"
        if not path.is_file():
            if allow_missing:
                continue  # e.g. the BF16 control in an ordinary report
            raise ValueError(f"missing candidate YAML for {name}")
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        model = Path(cfg["model"]["model_path"])
        if model not in indices:
            indices[model] = genconfig.model_keys(model)
        index = indices[model]
        # A hand-edited template may not contain the derived hook filter or
        # the checkpoint's draft exclusions. Match preflight without reading calibration data.
        adapter = genconfig.profile(model, index)
        adapter.prepare(cfg, index)
        genconfig.configure_collection(cfg, adapter, template=True)
        hits = genconfig.verify(cfg, index)[0]
        layers[name] = None
        if group in hits:
            layers[name] = sorted(
                {i for key in hits[group] if (i := adapter.trunk_layer(key)) is not None}
            )
    if not any(ids is not None for ids in layers.values()):
        raise ValueError(f"no candidate YAML with group {group!r} in {config_dir}")
    return layers


def layer_changes(layers, anchor):
    """A disabled group has no routed layers. A missing YAML is not a disabled group."""
    base = set(layers[anchor] or ())
    return {
        name: sorted(base.symmetric_difference(ids or ()))
        for name, ids in layers.items()
        if name != anchor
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
    """Import display-only Markdown tables, never KL samples."""
    tables = []
    title = header = None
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


def write_sensitivity(comparison, base, candidates, out, changes):
    """Use the report's verified pairings and routing, excluding the anchor and BF16."""
    name = base["name"]
    axis = comparison.get("ablation_axis")
    scan = re.compile(rf"(?:{re.escape(name)}_skip_l|spl2_l)(\d+)")
    tables = defaultdict(list)
    for source, rows in comparison["by_source"].items():
        groups = defaultdict(list)
        for row in rows:
            variant = row["variant"]
            if variant not in candidates:
                continue
            if row.get("warning"):
                raise ValueError(f"{variant}: {row['warning']}; cannot rank layers")
            cells = []
            for metric in PRIMARY:
                diff = row[f"paired_{metric}"]
                cells.append({"val": diff["delta"], "t": diff["t"]})
            if axis:
                key = "moe_ablation" if axis.startswith("moe_") else "linear_ablation"
                groups[key].append([variant, row["n"], row["fkl"], *cells])
                continue
            layers = changes.get(variant)
            single = scan.fullmatch(variant)
            if single:
                layer = int(single[1])
                if layers is not None and layers != [layer]:
                    raise ValueError(f"{variant}: scan label disagrees with routed layer change")
                groups["per_layer"].append([layer, row["n"], *cells])
                continue
            groups["variants"].append([variant, row["n"], *cells])
            interval = re.fullmatch(r"(?:skip|block)(\d+)_(\d+)", variant)
            if layers or (layers is None and interval):
                label = ",".join(map(str, layers)) if layers else f"{interval[1]}-{interval[2]}"
                groups["block4"].append([variant, label, row["n"], row["fkl"], *cells])
        for key, values in groups.items():
            x = "layer" if key == "per_layer" else "variant"
            columns = [x, "layers", "n"] if key == "block4" else [x, "n"]
            if key == "block4" or axis:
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
        write_json(
            out / f"sens_{key}.json",
            {
                "title": f"Sensitivity vs {name}: {key}",
                "note": "Candidate minus anchor; negative means lower error. t is paired.",
                "reference_id": base.get("reference_id"),
                "diagnostic_only": bool(axis),
                "ablation_axis": axis,
                "layer_group": comparison.get("layer_group"),
                "tables": entries,
            },
        )


def render(tables, baseline=None, per_source=True, sort="fkl"):
    lines = [
        "# Validation KL",
        "",
        "Lower is better. Frontier = non-dominated on both metrics, excluding BF16 controls.",
        "Use within-source pairs; aggregate values depend on the validation mix.",
    ]
    if any(r.get("diagnostic_only") for r in tables["overall"]):
        lines.append(
            f"\n**Runtime ablation ({tables['ablation_axis']}): paired diagnostics only, "
            "no promotions or frontier.**"
        )
        for row in tables["overall"]:
            lines.append(f"- `{row['variant']}`: {row['kernels']} {row['ablation']}")
    if baseline is not None:
        lines += [
            "",
            f"Anchor: `{baseline}`. Δ = candidate − anchor. |t| < 2 is a tie; "
            "n/a means insufficient pairs or zero variance.",
        ]
    for row in tables["overall"]:
        if row["warning"]:
            lines.append(f"\n**WARNING ({row['variant']}):** {row['warning']}")
    sections = [("All samples", tables["overall"])]
    if per_source:
        sections.extend(tables["by_source"].items())
    for title, rows in sections:
        header = ["variant", "n", *PRIMARY, "frontier"]
        if "layer_group" in tables:
            header.append(f"layers ({tables['layer_group']})")
        if baseline is not None:
            header += ["Δfkl", "t (fkl)", "Δent_w_top1_flip", "t (flip)"]
        lines += ["", f"## {title}", "", " | ".join(header), " | ".join(["---"] * len(header))]
        ordered = sorted(rows, key=lambda r: (bool(r["warning"]), 0 if r["warning"] else r[sort]))
        for row in ordered:
            cells = [row["variant"], str(row["n"]), *(f"{row[m]:.7g}" for m in PRIMARY)]
            cells.append("diagnostic only" if row["warning"] else "yes" if row["frontier"] else "")
            if "layer_group" in tables:
                cells.append(",".join(map(str, row["layers"])) if row["layers"] else "n/a")
            if baseline is not None:
                for metric in PRIMARY:
                    if row["warning"]:
                        cells.extend(["n/a", "n/a"])
                        continue
                    diff = row[f"paired_{metric}"]
                    t = diff["t"]
                    cells.extend([f"{diff['delta']:+.7g}", f"{t:.2f}" if t is not None else "n/a"])
            lines.append(" | ".join(cells))
        for fields in DIAGNOSTICS:
            if not any(field in r for r in rows for field in fields):
                continue
            lines += [
                "",
                " | ".join(("variant", *fields)),
                " | ".join(["---"] * (1 + len(fields))),
            ]
            for row in ordered:
                cells = ["n/a" if row.get(f) is None else f"{row[f]:.7g}" for f in fields]
                lines.append(" | ".join([row["variant"], *cells]))
    lines += [
        "",
        "PPL = exp(mean NLL). Uncovered targets use uniform tail mass. "
        "Covered metrics use joint top-k hits only; dnll = nll_cov − nll_ref_cov. "
        "n/a is not a zero score.",
    ]
    return "\n".join(lines) + "\n"


def _report(args):
    results = collect(args.kl_dir)
    base = None
    if args.baseline:
        path = Path(args.baseline)
        name = path.stem.removeprefix("kl_")
        if path.is_file():
            local = args.kl_dir / f"kl_{name}.json"
            base = results[name] if name in results and local.samefile(path) else read_json(path)
        else:
            name = args.baseline if args.baseline in results else name
            base = results.get(name)
        if not base:
            raise ValueError(f"unknown KL anchor: {args.baseline}")
        base = dict(base, name=base.get("name") or name)
    tables = compare(results, base, ablation=args.ablation)
    changes = {}
    if args.sensitivity_dir:
        candidates = {
            k for k, r in results.items() if k != base["name"] and not r.get("bf16_control")
        }
        if not candidates:
            raise ValueError("no ablations to compare with the anchor")
    if args.layers_of:
        names = [base["name"], *sorted(candidates)] if args.sensitivity_dir else results
        layers = routed_layers(
            names, args.layers_of, args.group, allow_missing=not args.sensitivity_dir
        )
        tables["layer_group"] = args.group
        for rows in (tables["overall"], *tables["by_source"].values()):
            for row in rows:
                row["layers"] = layers.get(row["variant"])
        if args.sensitivity_dir:
            changes = layer_changes(layers, base["name"])
    if args.sensitivity_dir:
        write_sensitivity(tables, base, candidates, args.sensitivity_dir, changes)
    text = render(tables, args.baseline, args.per_source, args.sort)
    if args.out:
        with atomic_output(args.out) as stream:
            stream.write(text.encode())
    else:
        print(text, end="")
    if args.json_out:
        write_json(args.json_out, tables)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kl-dir", type=Path, help="directory of kl_*.json results")
    parser.add_argument("--baseline", help="anchor variant name or path to its kl_*.json")
    parser.add_argument("--per-source", action="store_true", help="include per-topic tables")
    parser.add_argument("--layers-of", type=Path, help="directory of generated candidate YAMLs")
    parser.add_argument("--group", help="show trunk layers routed to this group")
    parser.add_argument("--ablation", action="store_true", help="same-weight diagnostic contrast")
    parser.add_argument("--sort", choices=PRIMARY, default="fkl")
    parser.add_argument("--out", type=Path, help="Markdown; defaults to stdout")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--sensitivity-dir", type=Path, help="write per-source sens_*.json tables")
    parser.add_argument("--sensitivity-md", type=Path, help="import display-only Linear tables")
    args = parser.parse_args(argv)
    if bool(args.layers_of) != bool(args.group):
        parser.error("use --layers-of and --group together")
    if args.sensitivity_md and not args.sensitivity_dir:
        parser.error("--sensitivity-md requires --sensitivity-dir")
    if not args.kl_dir and (
        not args.sensitivity_md or args.baseline or args.layers_of or args.out or args.json_out
    ):
        parser.error("provide --kl-dir for KL comparisons")
    if args.kl_dir and args.sensitivity_dir and not args.baseline:
        parser.error("sensitivity tables require --baseline")
    if args.ablation and (args.layers_of or args.sensitivity_md):
        parser.error("keep runtime ablations separate from recipe scans and Markdown imports")
    try:
        imported = import_linear_tables(args.sensitivity_md) if args.sensitivity_md else None
        if args.kl_dir:
            _report(args)
        if imported:
            write_json(args.sensitivity_dir / "sens_linear_ablation.json", imported)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
