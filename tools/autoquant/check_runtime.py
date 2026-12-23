#!/usr/bin/env python3
# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline vLLM preflight. Inspect real configs without allocating any model weights."""

import argparse
import importlib
import json
import os
import sys
from importlib.metadata import version
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def inspect_config(model, supported, get_config, *, hy4_text_only=False):
    """Registry and checkpoint parser support are distinct requirements."""
    model = model.resolve(strict=True)
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    arch = config.get("architectures") or []
    if not isinstance(arch, list) or not all(isinstance(name, str) for name in arch):
        raise ValueError(f"invalid architectures in {model}")
    info = {
        "path": str(model),
        "architectures": arch,
        "model_type": config.get("model_type"),
        "registered": sorted(set(arch).intersection(supported)),
    }
    try:
        kwargs = {}
        if hy4_text_only:
            from tools.autoquant.quant.adapters.hy4 import text_options

            info["hy4_text_options"] = text_options(model)
            kwargs["hf_overrides_kw"] = info["hy4_text_options"]["hf_overrides"]
        parsed = get_config(str(model), trust_remote_code=False, **kwargs)
        if hy4_text_only:
            text = config["text_config"]
            resolved = getattr(parsed, "text_config", None)
            if (
                getattr(parsed, "architectures", None) != arch
                or getattr(parsed, "model_type", None) != kwargs["hf_overrides_kw"]["model_type"]
                or any(
                    getattr(resolved, key, None) != text[key]
                    for key in (
                        "num_hidden_layers",
                        "hidden_size",
                        "n_routed_experts",
                        "num_experts_per_tok",
                        "index_topk",
                        "mlp_layer_types",
                        "indexer_types",
                        "learnable_sink",
                        "swiglu_limit",
                        "enable_ihc",
                        "enable_lm_head_fp32",
                    )
                    if text.get(key) is not None
                )
            ):
                raise ValueError("HY4 text config changed during resolution")
            info["resolved_model_type"] = parsed.model_type
        info["parsed_config"] = type(parsed).__name__
    except (KeyError, OSError, TypeError, ValueError, ImportError, RuntimeError) as exc:
        info["config_error"] = f"{type(exc).__name__}: {exc}"
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, action="append", default=[], help="local HF directory"
    )
    parser.add_argument("--cuda", action="store_true", help="also run one BF16 matmul on CUDA:0")
    parser.add_argument("--hy4-text-only", action="store_true", help="opt into HY V4 VL text mode")
    parser.add_argument("--expert-emulation", action="store_true", help="check worker imports")
    args = parser.parse_args(argv)
    if args.hy4_text_only and not args.model:
        parser.error("--hy4-text-only requires --model")
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
    result = {
        "python": sys.executable,
        "venv": sys.base_prefix != sys.prefix,
        "packages": {},
        "models": [],
        "weights_loaded": False,
    }
    try:
        for distribution, module in (
            ("torch", "torch"),
            ("vllm", "vllm"),
            ("transformers", "transformers"),
            ("compressed-tensors", "compressed_tensors"),
            ("lm_eval", "lm_eval"),
            ("triton", "triton"),
        ):
            result["packages"][distribution] = {
                "version": version(distribution),
                "path": importlib.import_module(module).__file__,
            }
        import torch
        from vllm import ModelRegistry, envs
        from vllm.transformers_utils.config import get_config

        result["cuda_build"] = torch.version.cuda
        result["batch_invariant_supported"] = "VLLM_BATCH_INVARIANT" in envs.environment_variables
        supported = ModelRegistry.get_supported_archs()
        for model in args.model:
            result["models"].append(
                inspect_config(model, supported, get_config, hy4_text_only=args.hy4_text_only)
            )
        if args.cuda:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable")
            x = torch.ones((128, 128), device="cuda:0", dtype=torch.bfloat16)
            if not (x @ x == 128).all().item():
                raise RuntimeError("BF16 matmul failed")
            result["gpu"] = torch.cuda.get_device_name(0)
        importlib.import_module("lm_eval.models.vllm_causallms")
        importlib.import_module("angelslim.compressor.quant.vllm_calib.hessian")
        if args.expert_emulation:
            from tools.autoquant.judger.emulation import probe_expert_worker

            result["per_token_experts"] = probe_expert_worker()
    except (ImportError, AttributeError, ValueError, KeyError, OSError, RuntimeError) as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    ok = "error" not in result and all(
        model["registered"] and "parsed_config" in model for model in result["models"]
    )
    print(json.dumps({**result, "preflight_ok": ok}, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
