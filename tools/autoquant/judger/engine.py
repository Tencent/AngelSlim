# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""AutoQuant engine overrides and evidence shared by KL and downstream comparisons."""

from __future__ import annotations

from importlib.metadata import version

from evaluation import vllm_options as model_options

from . import emulation, execution


def add_engine_args(parser):
    model_options.add_engine_args(parser)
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
        "--mxfp8-linear-qdq",
        action="store_true",
        help="also round MXFP8 linear activations (requires --linear-backend emulation)",
    )


def engine_options(args):
    kwargs = model_options.engine_options(args)
    kwargs["worker_extension_cls"] = "tools.autoquant.judger.emulation.LinearQDQWorker"
    if getattr(args, "hy4_text_only", False):
        from tools.autoquant.quant.adapters.hy4 import text_options

        if args.trust_remote_code:
            raise ValueError("HY4 text mode requires the built-in vLLM implementation")
        kwargs.update(text_options(args.model))
    elif getattr(args, "bf16_expert_offload_gb", 0):
        raise ValueError("--bf16-expert-offload-gb requires --hy4-text-only")
    return kwargs


def reference_options(args):
    """Record the same policy in both protocols but never offload packed candidate weights."""
    if not getattr(args, "hy4_text_only", False):
        return {}
    from tools.autoquant.quant.adapters.hy4 import expert_offload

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
    moe = args.moe_backend
    kwargs = {}
    if moe in ("emulation", "emulation_pertoken"):
        scales = emulation.expert_scales(emulation.expert_formats(args.model), moe, weight_only)
        if scales:
            # A global override would break unquantized experts in mixed MoEs.
            kwargs["worker_cls"] = "tools.autoquant.judger.emulation.experts.EmulationWorker"
            kwargs["additional_config"] = {"autoquant_experts": scales}
            moe = "auto"
    kwargs.update(model_options.kernel_options(moe, args.linear_backend))
    return kwargs


def generation_kernels(args):
    """Generation-only packs have no explicit baseline/variant switch."""
    if args.hy4_text_only and not emulation.is_quantized(args.model):
        if args.mxfp8_linear_qdq or args.moe_backend != "auto" or args.linear_backend != "auto":
            raise ValueError("do not request candidate kernels for text-only BF16 generation")
        return reference_options(args)
    return kernel_options(args)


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
    if linear_qdq:
        emulation.install_linear_qdq(llm, model)
    scales = options.get("additional_config", {}).get("autoquant_experts")
    if ablation:
        llm.collective_rpc("autoquant_install_ablation", args=(ablation,))

    def finish():
        actual = execution.capture(
            llm, options["tensor_parallel_size"], quantized=emulation.is_quantized(model)
        )
        for rank, worker in enumerate(actual["workers"]):
            if hy4 is not None:
                worker["hy4_text"] = hy4[rank]
            if scales:
                execution.check_expert_scales(worker, scales)
            if ablation:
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
