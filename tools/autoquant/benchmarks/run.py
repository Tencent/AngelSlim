# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure an AutoQuant baseline or candidate with the same engine policy as KL scoring."""

from __future__ import annotations

import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from evaluation import local_lmeval as tasks  # noqa: E402
from evaluation import vllm_options  # noqa: E402
from evaluation.data_utils import model_id, read_json, write_json  # noqa: E402
from tools.autoquant.expctl import variant_name  # noqa: E402
from tools.autoquant.judger import engine  # noqa: E402


def evaluate(args):
    specs = tasks.task_specs(args.config)
    protocol = tasks.task_protocol(specs, args)
    model = args.model.resolve()
    identity = model_id(model)
    config = read_json(model / "config.json")
    text = config.get("text_config") or config
    if args.baseline and (config.get("quantization_config") or text.get("quantization_config")):
        raise ValueError("--baseline requires an unquantized checkpoint")
    name = "baseline" if args.baseline else variant_name(args.variant)
    output = args.run_dir / "baseline" if args.baseline else args.run_dir / "eval" / name
    backend, finish = args.backend, None
    if args.backend == "vllm":
        from lm_eval.models.vllm_causallms import VLLM

        engine.check_architecture(config)
        options = engine.engine_options(args)
        reference_options = engine.reference_options(args)
        if reference_options:
            protocol["bf16_options"] = reference_options
        runtime = vllm_options.runtime()
        kernels = reference_options if args.baseline else engine.kernel_options(args)
        overrides = {**options, **kernels}
        if "add_bos_token" in protocol:
            overrides["add_bos_token"] = protocol["add_bos_token"]
        backend = VLLM(pretrained=str(model), batch_size=args.batch_size, **overrides)
        tasks.check_rendered(specs, args, backend)
        finish = engine.observe(
            backend.model, model, overrides, linear_qdq=not args.baseline and args.mxfp8_linear_qdq
        )
        model_args = None
    else:
        if (
            args.tp != 1
            or args.attention_backend
            or args.moe_backend != "auto"
            or args.linear_backend != "auto"
            or args.mxfp8_linear_qdq
            or args.hy4_text_only
            or args.bf16_expert_offload_gb
            or args.no_async_scheduling
        ):
            raise ValueError("TP and kernel overrides require --backend vllm")
        # Recent Transformers releases otherwise fetch optional Hub kernels for local models.
        options = {
            "dtype": "bfloat16",
            "trust_remote_code": args.trust_remote_code,
            "use_kernels": False,
        }
        if args.max_model_len:
            options["max_length"] = args.max_model_len
        runtime = {"transformers": version("transformers"), "torch": version("torch")}
        model_args = {"pretrained": str(model), **options}
    protocol.update(backend=args.backend, runtime=runtime, options=options)
    scores = tasks.evaluate(protocol, backend, model_args)
    result = {
        "name": name,
        "baseline": args.baseline,
        "model": str(model),
        "model_id": identity,
        "protocol": protocol,
        "kernels": {} if args.baseline else engine.requested_kernels(args),
        "execution": finish() if finish else {"engine": "hf"},
        "tasks": scores,
    }
    path = output / "metrics.json"
    write_json(path, result)
    print(f"{path}: " + ", ".join(f"{k}={v['score']:.6g}" for k, v in result["tasks"].items()))
    return path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "generate":
        from evaluation import generate_answers as generate

        return generate.main(argv[1:], engine=engine)
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use 'run.py generate --help' for generation-only packs with AutoQuant kernels.",
    )
    parser.add_argument("--model", type=Path, required=True, help="local HF checkpoint")
    parser.add_argument("--config", type=Path, required=True, help="benchmark task YAML")
    parser.add_argument("--run-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--baseline", action="store_true", help="write baseline/metrics.json")
    mode.add_argument("--variant", "--name", help="write eval/<variant>/metrics.json")
    parser.add_argument("--backend", choices=("hf", "vllm"), default="vllm")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--num-fewshot", type=int, default=0)
    parser.add_argument("--apply-chat-template", action="store_true")
    parser.add_argument("--allow-downloads", action="store_true", help="allow uncached HF tasks")
    engine.add_engine_args(parser)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_fewshot < 0 or (args.limit is not None and args.limit < 1):
        parser.error("invalid batch size, few-shot count or sample limit")
    if not args.allow_downloads:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    try:
        return evaluate(args)
    except (ImportError, KeyError, OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
