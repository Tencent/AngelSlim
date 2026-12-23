# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native vLLM options and context overrides shared by evaluation front ends."""

import json
import os
from importlib.metadata import version


def runtime():
    return {
        "vllm": version("vllm"),
        "torch": version("torch"),
        "transformers": version("transformers"),
        "compressed_tensors": version("compressed-tensors"),
        **determinism(),
    }


def determinism():
    settings = {
        "bitwise": os.environ.get("VLLM_BITWISE"),
        "batch_invariant": os.environ.get("VLLM_BATCH_INVARIANT"),
        "precision_mode": os.environ.get("VLLM_PRECISION_MODE"),
        "tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
        "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    # Runner selection can change prefill numerics even with identical seeds
    # and attention backends. Keep default-runner cache keys backward compatible.
    if "VLLM_USE_V2_MODEL_RUNNER" in os.environ:
        settings["v2_model_runner"] = os.environ["VLLM_USE_V2_MODEL_RUNNER"]
    if "VLLM_ENABLE_V1_MULTIPROCESSING" in os.environ:
        settings["engine_multiprocessing"] = os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"]
    return settings


def add_engine_args(parser):
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--attention-backend", help="explicit vLLM attention backend, if needed")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-async-scheduling", action="store_true")
    parser.add_argument("--moe-backend", default="auto", help="vLLM MoE kernel")
    parser.add_argument("--linear-backend", default="auto", help="vLLM linear kernel")


def engine_options(args):
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")
    sizes = {
        "tensor_parallel_size": args.tp,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "block_size": args.block_size,
    }
    if any(value is not None and value <= 0 for value in sizes.values()):
        raise ValueError("context, batching, block size and TP must be positive")
    options = {key: value for key, value in sizes.items() if value is not None}
    if args.attention_backend:
        options["attention_backend"] = args.attention_backend
    if args.no_async_scheduling:
        options["async_scheduling"] = False
    return dict(
        **options,
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
        seed=args.seed,
    )


def kernel_options(moe, linear):
    if moe == linear == "auto":
        return {}
    from vllm.config import KernelConfig

    options = {"moe_backend": moe, "linear_backend": linear}
    KernelConfig(**options)  # Validate explicit overrides before spawning any workers.
    return {"kernel_config": options}


def qwen3_yarn(model):
    """Opt-in static scaling from the Qwen3 card, only for unscaled 32K Qwen3."""
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    params = config.get("rope_parameters") or {}
    if (
        config.get("model_type") not in ("qwen3", "qwen3_moe")
        or config.get("max_position_embeddings") not in (32768, 40960)
        or config.get("rope_scaling")
        or params.get("rope_type", "default") != "default"
        or params.get("rope_theta", config.get("rope_theta")) != 1000000
    ):
        raise ValueError("--qwen3-yarn requires a compatible unscaled Qwen3 checkpoint")
    return {
        "rope_type": "yarn",
        "original_max_position_embeddings": 32768,
        "factor": 4.0,
        "rope_theta": 1000000,
    }


def yarn_overrides(rope):
    # Newer vLLM treats YaRN's position limit as already scaled. Keep the
    # original window in rope_parameters for computing the rotary frequencies.
    return {
        "rope_parameters": rope,
        "max_position_embeddings": int(rope["original_max_position_embeddings"] * rope["factor"]),
    }
