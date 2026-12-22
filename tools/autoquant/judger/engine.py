# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public vLLM options used by both the KL and the benchmark runners."""

from __future__ import annotations

import sys
from importlib.metadata import version
from pathlib import Path

if __package__:
    from . import emulation, execution
else:
    import emulation
    import execution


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
    parser.add_argument(
        "--hy4-text-only", action="store_true", help="upstream HY V4 VL text path without vision"
    )
    parser.add_argument(
        "--bf16-expert-offload-gb",
        type=float,
        default=0,
        help="HY4 expert CPU budget in GiB per GPU for the BF16 reference only",
    )
    parser.add_argument(
        "--moe-backend",
        default="auto",
        help="vLLM MoE kernel or compatible expert emulation / emulation_pertoken",
    )
    parser.add_argument("--linear-backend", default="auto", help="vLLM linear kernel")
    parser.add_argument(
        "--mxfp8-linear-qdq",
        action="store_true",
        help="also round MXFP8 linear activations (requires --linear-backend emulation)",
    )


def engine_options(args):
    if not 0 < args.gpu_memory_utilization <= 1:
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")
    kwargs = {
        "tensor_parallel_size": args.tp,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
        "block_size": args.block_size,
    }
    if any(value is not None and value <= 0 for value in kwargs.values()):
        raise ValueError("context, batching, block size and TP must be positive")
    if args.attention_backend:
        kwargs["attention_backend"] = args.attention_backend
    root = str(Path(__file__).resolve().parents[3])
    if root not in sys.path:
        sys.path.insert(0, root)
    if getattr(args, "no_async_scheduling", False):
        kwargs["async_scheduling"] = False
    if getattr(args, "hy4_text_only", False):
        from angelslim.compressor.quant.vllm_calib.hy4_text import text_options

        if args.trust_remote_code:
            raise ValueError("HY4 text mode requires the built-in vLLM implementation")
        kwargs.update(text_options(args.model))
    elif getattr(args, "bf16_expert_offload_gb", 0):
        raise ValueError("--bf16-expert-offload-gb requires --hy4-text-only")
    return dict(
        **{key: value for key, value in kwargs.items() if value is not None},
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=args.trust_remote_code,
        seed=args.seed,
        worker_extension_cls="tools.autoquant.judger.emulation.LinearQDQWorker",
    )


def reference_options(args):
    """Record the same policy in both protocols but never offload packed candidate weights."""
    if not getattr(args, "hy4_text_only", False):
        return {}
    from angelslim.compressor.quant.vllm_calib.hy4_text import expert_offload

    return {
        "kernel_config": {"moe_backend": "triton"},
        **expert_offload(args.bf16_expert_offload_gb),
    }


def requested_kernels(args):
    requested = {
        "moe_backend": args.moe_backend,
        "linear_backend": args.linear_backend,
        "mxfp8_linear_qdq": args.mxfp8_linear_qdq,
    }
    if getattr(args, "moe_weight_only", None):
        requested["moe_weight_only"] = args.moe_weight_only
    return requested


def kernel_options(args):
    if args.mxfp8_linear_qdq and args.linear_backend != "emulation":
        raise ValueError("--mxfp8-linear-qdq requires --linear-backend emulation")
    weight_only = getattr(args, "moe_weight_only", None)
    if weight_only and args.moe_backend not in ("emulation", "emulation_pertoken"):
        raise ValueError("--moe-weight-only requires an explicit emulation backend")
    if args.moe_backend == args.linear_backend == "auto":
        return {}
    from vllm.config import KernelConfig

    moe = args.moe_backend
    kwargs = {}
    if moe in ("emulation", "emulation_pertoken"):
        worker = emulation.expert_worker(args.model, moe, weight_only)
        if worker:
            # A global override would break unquantized experts in mixed MoEs.
            kwargs["worker_cls"] = worker
            moe = "auto"
    options = {"moe_backend": moe, "linear_backend": args.linear_backend}
    KernelConfig(**options)  # Validate explicitly, including in TP worker configurations.
    kwargs["kernel_config"] = options
    return kwargs


def runtime():
    return {
        "vllm": version("vllm"),
        "torch": version("torch"),
        "transformers": version("transformers"),
        "compressed_tensors": version("compressed-tensors"),
        **execution.determinism(),
    }


def check_architecture(config):
    """A HY4 model name is not proof that a build supports its exact architecture."""
    architectures = config.get("architectures") or []
    if not any(arch.lower().startswith(("hyv4", "hy4")) for arch in architectures):
        return
    from vllm import ModelRegistry

    if not set(architectures).intersection(ModelRegistry.get_supported_archs()):
        raise ValueError(
            f"vLLM {version('vllm')} has no registered implementation for {architectures}. "
            "Install a compatible vLLM build or model plugin; do not rename the architecture."
        )


def observe(llm, model, options, *, linear_qdq, ablation=None):
    hy4 = None
    if options.get("language_model_only"):
        hy4 = llm.collective_rpc("autoquant_hy4_text_profile")
        if len(hy4) != options["tensor_parallel_size"]:
            raise ValueError("missing HY4 text worker evidence")
    counts = emulation.install(llm, model) if linear_qdq else None
    if ablation:
        llm.collective_rpc("autoquant_install_ablation", args=(ablation,))

    def finish():
        if counts is not None:
            emulation.verify(llm, counts)
        actual = execution.capture(
            llm, options["tensor_parallel_size"], quantized=emulation.is_quantized(model)
        )
        if hy4 is not None:
            for rank, evidence in zip(actual["workers"], hy4, strict=True):
                rank["hy4_text"] = evidence
        if "worker_cls" in options:
            emulation.verify_expert_worker(actual, options["worker_cls"], model)
        if ablation:
            for worker in actual["workers"]:
                probe = worker.get("ablation", {})
                if probe.get("modes") != ablation or not probe.get("modules"):
                    raise ValueError("missing runtime QDQ evidence on a TP rank")
        return actual

    return finish


def prefill(model, tokenizer, samples, k, options, *, observed, linear_qdq=False, ablation=None):
    """Yield one request at a time; keep at most one generation batch of logprobs."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, tokenizer=tokenizer, max_logprobs=max(k, 20), **options)
    finish = observe(llm, model, options, linear_qdq=linear_qdq, ablation=ablation)
    params = SamplingParams(prompt_logprobs=k, temperature=0, max_tokens=1, detokenize=False)
    batch_size = options["max_num_seqs"]
    for start in range(0, len(samples), batch_size):
        batch = samples[start : start + batch_size]
        prompts = [{"prompt_token_ids": row["input_ids"]} for row in batch]
        outputs = llm.generate(prompts, params, use_tqdm=False)
        if len(batch) != len(outputs):
            raise ValueError("vLLM returned a different number of requests")
        for sample, output in zip(batch, outputs):
            tokens = sample["input_ids"]
            if (
                list(output.prompt_token_ids) != tokens
                or not output.prompt_logprobs
                or len(output.prompt_logprobs) != len(tokens)
            ):
                key = f"{sample['source']}/{sample['id']}"
                raise ValueError(f"unaligned prompt logprobs for {key}")
            yield output.prompt_logprobs
    observed.update(finish())
