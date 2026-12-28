# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a BF16 reference, verify it with `score --bf16`, then score local checkpoints."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
import zipfile
from pathlib import Path

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluation import vllm_options  # noqa: E402
from evaluation.data_utils import (  # noqa: E402
    atomic_output,
    digest,
    linear_transforms,
    model_id,
    read_json,
    write_json,
)
from tools.autoquant.expctl import variant_name  # noqa: E402
from tools.autoquant.judger import engine, execution, metrics  # noqa: E402
from tools.autoquant.judger.build_val_set import load_validation  # noqa: E402
from tools.autoquant.judger.emulation import has_mxfp8_linear  # noqa: E402
from tools.autoquant.judger.emulation.ablation import (  # noqa: E402
    check_projection_support,
    projections,
)

# The reference stores raw top-k arrays; only completed candidate scores depend
# on the likelihood alignment and the projection rounding implementation.
SCORE_VERSION = 2


def check_completed(path, expected, samples, online=None):
    """A queue restart can skip a verified measurement, never just an existing file."""
    result = read_json(path)
    if not isinstance(result, dict) or not isinstance(result.get("samples"), list):
        raise ValueError(f"{path}: incomplete score file")
    changed = [key for key, value in expected.items() if result.get(key) != value]
    if changed:
        raise ValueError(f"{path}: stale score ({', '.join(changed)}); use a new result name")
    actual = result["execution"]
    execution.validate(actual)
    if len(actual["workers"]) != expected["protocol"]["options"]["tensor_parallel_size"]:
        raise ValueError(f"{path}: incomplete worker evidence")
    if online and any(
        worker.get("linear_transforms") != len(online["targets"]) for worker in actual["workers"]
    ):
        raise ValueError(f"{path}: incomplete online transform evidence")
    if execution.is_diagnostic(result) != expected["diagnostic_only"]:
        raise ValueError(f"{path}: unexpected diagnostic mode")
    if expected["diagnostic_only"]:
        execution.check_candidates([result], ablation=True)
    rows = result["samples"]
    for row, sample in zip(rows, samples, strict=True):
        if (
            row["id"] != sample["id"]
            or row["source"] != sample["source"]
            or row["positions"] != len(sample["input_ids"]) - 1
            or not all(
                type(row[field]) in (int, float) and np.isfinite(row[field])
                for field in (*metrics.PRIMARY, "nll", "coverage", "fkl_stable")
            )
        ):
            raise ValueError(f"{path}: incomplete or misaligned sample")
    if metrics.quality(result) != result.get("quality") or any(
        result.get(key) != value for key, value in metrics.summarize(rows).items()
    ):
        raise ValueError(f"{path}: inconsistent score summary")


def write_reference(path, metadata, rows):
    # NPZ is a zip of NPY arrays. Stream into it rather than materializing the
    # entire validation set's top-k tensors in RAM (often several GB).
    with atomic_output(path) as target, zipfile.ZipFile(
        target, "w", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        count = 0
        for i, row in enumerate(rows):
            for key, array in row.items():
                with archive.open(f"{i}_{key}.npy", "w", force_zip64=True) as member:
                    np.save(member, array, allow_pickle=False)
            count += 1
        if count != metadata["count"]:
            raise ValueError("incomplete reference pass")
        # The iterator only has the workers' effective backend after inference.
        execution.validate(metadata["execution"])
        with archive.open("meta.npy", "w") as member:
            np.save(member, np.array(json.dumps(metadata)), allow_pickle=False)


def run(args):
    samples = load_validation(args.val, args.limit)
    longest = max(len(s["input_ids"]) for s in samples)
    if args.max_model_len is None:
        args.max_model_len = longest + 1
    if args.max_model_len <= longest:
        raise ValueError(f"--max-model-len must allow {longest} prompt tokens plus one output")
    model = args.model.expanduser().resolve()
    identity = model_id(model)
    config = read_json(model / "config.json")
    text = config.get("text_config") or config
    quant = config.get("quantization_config") or text.get("quantization_config")
    online = linear_transforms(config)
    probe = {}
    if args.routed_expert_mxfp8:
        probe["routed_expert_mxfp8"] = args.routed_expert_mxfp8
    if args.moe_ablate_proj or args.moe_mxfp4_proj:
        if quant:
            raise ValueError(
                "expert projection probes require the unquantized reference checkpoint"
            )
        check_projection_support(config, "mxfp4" if args.moe_mxfp4_proj else "nvfp4")
        if args.moe_mxfp4_proj:
            probe["moe_mxfp4_proj"] = args.moe_mxfp4_proj
        else:
            probe["moe_ablate_proj"] = args.moe_ablate_proj
    if args.moe_weight_only and not quant:
        raise ValueError("--moe-weight-only requires a packed expert checkpoint")
    if args.linear_act_probe and not has_mxfp8_linear(model):
        raise ValueError("activation probe requires exported MXFP8 Linear targets")
    ablation = dict(probe)
    if args.moe_weight_only:
        ablation["moe_weight_only"] = args.moe_weight_only
    if args.linear_act_probe:
        ablation["linear_act"] = True
    if (args.mode == "ref" or args.bf16) and (quant or online):
        raise ValueError("the reference must be an unquantized BF16 checkpoint")
    vocab = text.get("vocab_size") or config.get("vocab_size")
    if type(vocab) is not int or not 2 <= args.k <= vocab:
        raise ValueError("expected 2 <= --k <= vocabulary size")
    if any(max(s["input_ids"]) >= vocab for s in samples):
        raise ValueError("validation token outside the checkpoint vocabulary")
    engine.check_architecture(config)
    options = engine.engine_options(args)
    reference_options = engine.reference_options(args)
    protocol = {
        "validation": digest(samples),
        "k": args.k,
        "vocab_size": vocab,
        "options": options,
        "runtime": vllm_options.runtime(),
        "tie_break": metrics.TIE_BREAK,
        "max_tail": args.max_tail,
    }
    if reference_options:
        protocol["bf16_options"] = reference_options
    cache = args.cache / "ref.npz"
    check = args.cache / "self_check.json"
    observed = {}

    def predict(tokenizer, kernels):
        predictions = engine.prefill(
            str(model),
            tokenizer,
            samples,
            args.k,
            {**options, **kernels},
            observed=observed,
            linear_qdq=args.mode == "score" and not args.bf16 and args.mxfp8_linear_qdq,
            ablation=probe,
        )
        for row in predictions:
            yield metrics.topk_arrays(row, args.k)

    if args.mode == "ref":
        meta = {
            "id": uuid.uuid4().hex,
            "model": str(model),
            "model_id": identity,
            "protocol": protocol,
            "count": len(samples),
            "execution": observed,
        }
        write_reference(cache, meta, predict(str(model), reference_options))
        check.unlink(missing_ok=True)
        print(f"Saved {len(samples)} references to {cache}. Next: score --bf16.")
        return cache

    default = model.parent.name if model.name == "out" else model.name
    name = variant_name(args.name or ("bf16" if args.bf16 else default))
    target = args.out / f"kl_{name}.json"
    if not args.bf16 and name == "bf16":
        raise ValueError("bf16 is reserved for the self-control")
    if ablation and target.exists() and not args.skip_done:
        raise ValueError(f"diagnostic already exists: {target}; choose a new name")
    with np.load(cache, allow_pickle=False) as refs:
        meta = json.loads(str(refs["meta"]))
        changed = [key for key in protocol if protocol[key] != meta["protocol"].get(key)]
        if changed or meta["protocol"] != protocol:
            raise ValueError(f"reference protocol changed ({', '.join(changed)}); rebuild ref")
        if model_id(meta["model"]) != meta["model_id"]:
            raise ValueError("reference checkpoint changed; rebuild ref and repeat the control")
        identity_fields = {
            "score_version": SCORE_VERSION,
            "name": name,
            "model": str(model),
            "model_id": identity,
            "reference_id": meta["id"],
            "reference_model_id": meta["model_id"],
            "protocol": protocol,
            "kernels": {} if args.bf16 else engine.requested_kernels(args),
            "bf16_control": args.bf16,
            "diagnostic_only": bool(ablation),
            "ablation": ablation,
        }
        if args.bf16:
            if identity != meta["model_id"]:
                raise ValueError("--bf16 must use the exact reference model")
            # A failed repeat must invalidate an earlier control, too.
            check.unlink(missing_ok=True)
            kernels = reference_options
        else:
            control = read_json(check) if check.exists() else {}
            execution.check_control(
                control,
                reference_id=meta["id"],
                model_id=meta["model_id"],
                protocol=protocol,
                actual=meta.get("execution"),
            )
            if args.skip_done and target.is_file():
                check_completed(target, identity_fields, samples, online)
                print(f"Reusing verified score: {target}")
                return target
            if probe and not quant:
                if identity != meta["model_id"]:
                    raise ValueError("runtime BF16 ablations must use the exact reference")
                if (
                    args.linear_backend != "auto"
                    or args.moe_backend != "auto"
                    or args.mxfp8_linear_qdq
                ):
                    raise ValueError("BF16 ablation must keep the reference kernels")
                kernels = reference_options
            elif identity == meta["model_id"]:
                raise ValueError("use --bf16 to score the reference checkpoint")
            else:
                kernels = engine.kernel_options(args)
        rows = []
        for i, candidate in enumerate(predict(meta["model"], kernels)):
            sample = samples[i]
            ref = {key: refs[f"{i}_{key}"] for key in ("ids", "logp", "tail")}
            scores = metrics.score_sample(ref, candidate, targets=sample["input_ids"], vocab=vocab)
            rows.append({"id": sample["id"], "source": sample["source"], **scores})
        if len(rows) != meta["count"]:
            raise ValueError("incomplete scoring pass")
    summary = {
        **identity_fields,
        "execution": observed,
        "quality": metrics.tail_check(rows, args.max_tail),
        "samples": rows,
        **metrics.summarize(rows),
    }
    if summary["quality"]["warning"]:
        print("WARNING: " + summary["quality"]["warning"], file=sys.stderr)
    if args.bf16:
        execution.require_same(meta.get("execution"), observed, "BF16 repeat")
        if any(row["fkl"] != 0.0 or row["top1_flip"] != 0.0 for row in rows):
            raise ValueError(f"nonzero BF16 control; do not rank candidates: {summary['mean']}")
        write_json(
            check,
            {
                "reference_id": meta["id"],
                "mean": summary["mean"],
                "execution": observed,
                "protocol": protocol,
                "model_id": identity,
            },
        )
    write_json(target, summary)
    print(f"{target}: {json.dumps(summary['mean'])}")
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("ref", "score"))
    parser.add_argument("--model", type=Path, required=True, help="local HF checkpoint")
    parser.add_argument("--val", type=Path, required=True, help="tokenized JSONL or its directory")
    parser.add_argument("--cache", type=Path, help="default: <run-dir>/baseline/ref")
    parser.add_argument("--out", type=Path, help="KL output directory; default: <run-dir>/kl")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--name", "--variant", help="output name kl_<name>.json")
    parser.add_argument(
        "--bf16", action="store_true", help="verify the reference in a second pass"
    )
    parser.add_argument("--k", type=int, default=128)
    parser.add_argument(
        "--max-tail",
        type=float,
        default=metrics.DEFAULT_MAX_TAIL,
        help="maximum per-sample mean missing mass for ranking (default 0.10)",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--skip-done", action="store_true", help="reuse only a matching score")
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument("--linear-act-probe", action="store_true", help="diagnostic Linear QDQ")
    probes.add_argument("--routed-expert-mxfp8", choices=("w", "wa"), help="probe latent linears")
    probes.add_argument(
        "--moe-ablate-proj",
        "--moe-nvfp4-proj",
        type=projections,
        help="NVFP4 weight-only probe of BF16 gate,up,down or all",
    )
    probes.add_argument(
        "--moe-mxfp4-proj",
        type=projections,
        help="MXFP4 weight-only probe of BF16 gate,up,down or all",
    )
    probes.add_argument(
        "--moe-weight-only", choices=("mxfp8", "nvfp4", "all"), help="skip expert activation QDQ"
    )
    engine.add_engine_args(parser)
    args = parser.parse_args(argv)
    diagnostic = (
        args.routed_expert_mxfp8
        or args.moe_ablate_proj
        or args.moe_mxfp4_proj
        or args.moe_weight_only
        or args.linear_act_probe
    )
    if diagnostic and (args.mode != "score" or args.bf16 or not args.name):
        parser.error("runtime diagnostics require score --name NAME, never ref or --bf16")
    if args.linear_act_probe:
        if args.linear_backend not in ("auto", "emulation"):
            parser.error("--linear-act-probe requires the emulation Linear backend")
        args.linear_backend = "emulation"
        args.mxfp8_linear_qdq = True
    if args.mode == "ref" or args.bf16:
        if (
            args.skip_done
            or args.linear_backend != "auto"
            or args.moe_backend != "auto"
            or args.mxfp8_linear_qdq
        ):
            parser.error("references and BF16 self-controls must run without candidate overrides")
    if args.run_dir:
        args.cache = args.cache or args.run_dir / "baseline" / "ref"
        args.out = args.out or args.run_dir / ("diagnostics" if diagnostic else "kl")
    if not args.cache or (args.mode == "score" and not args.out):
        parser.error("provide --run-dir or explicit --cache and --out directories")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 <= args.max_tail < 1:
        parser.error("--max-tail must be in [0, 1)")
    if args.mode == "ref" and args.bf16:
        parser.error("--bf16 is used with score, not ref")
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        return run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
