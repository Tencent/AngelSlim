# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""AutoQuant engine overrides and evidence shared by KL and downstream comparisons."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

from evaluation import vllm_options as model_options
from evaluation.data_utils import linear_transforms, original_config, read_json
from tools.autoquant.quant.adapters import hy4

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


def _text_options(args, config=None):
    if getattr(args, "hy4_text_only", False):
        if args.trust_remote_code:
            raise ValueError("HY4 text mode requires the built-in vLLM implementation")
        if config is None:
            config = read_json(Path(args.model) / "config.json")
        return hy4.text_options(args.model, config=original_config(config))
    if getattr(args, "bf16_expert_offload_gb", 0):
        raise ValueError("--bf16-expert-offload-gb requires --hy4-text-only")
    return {}


def engine_options(args):
    kwargs = model_options.engine_options(args)
    kwargs["worker_extension_cls"] = "tools.autoquant.judger.emulation.LinearQDQWorker"
    kwargs.update(_text_options(args))
    return kwargs


def reference_options(args):
    """Record the same policy in both protocols but never offload packed candidate weights."""
    if not getattr(args, "hy4_text_only", False):
        return {}
    return {
        "kernel_config": {"moe_backend": "triton"},
        **hy4.expert_offload(args.bf16_expert_offload_gb),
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
    moe = args.moe_backend
    scales = {}
    if moe in ("emulation", "emulation_pertoken"):
        formats = emulation.expert_formats(args.model)
        scales = emulation.expert_scales(formats - {"FP8"}, moe, weight_only)
        if "FP8" in formats and not scales:
            # Match the native FP8 selection used alongside emulated experts.
            moe = "auto"
    elif weight_only:
        raise ValueError("--moe-weight-only requires an explicit emulation backend")
    kwargs = {}
    path = Path(args.model) / "config.json"
    config = read_json(path) if path.is_file() else {}
    if args.linear_backend == "emulation":
        text = config.get("text_config") or config
        quant = config.get("quantization_config") or text.get("quantization_config") or {}
        # Let the hook own activation rounding; never requantize the packed weights.
        targets = {name: {"activation": None} for name, _ in emulation.mxfp4_linears(quant)}
        if targets:
            kwargs["quantization_config"] = {"targets": targets}
    if online := linear_transforms(config):
        from angelslim.compressor.transform.smooth.struct import learned_layout

        layout = learned_layout(online["model_name"])
        if any(layout.describe(name)[0] == "moe" for name in online["targets"]):
            if moe in ("auto", "triton"):
                moe = "triton"
            elif scales != {"MXFP8": "block"}:
                raise ValueError(
                    "online MoE transforms require modular Triton experts or MXFP8 block emulation"
                )
        # Architecture recovery is checkpoint-specific, not part of the BF16 protocol.
        kwargs["hf_overrides"] = {
            **_text_options(args, config).get("hf_overrides", {}),
            "architectures": hy4.runtime_architectures(original_config(config)),
        }
    if scales:
        # A global override would break unquantized experts in mixed MoEs.
        kwargs["worker_cls"] = "tools.autoquant.judger.emulation.experts.EmulationWorker"
        kwargs["additional_config"] = {"autoquant_experts": scales}
        moe = "auto"
    kwargs.update(model_options.kernel_options(moe, args.linear_backend))
    return kwargs


def generation_kernels(args):
    """Generation-only packs have no explicit baseline/variant switch."""
    if (
        args.hy4_text_only
        and not emulation.is_quantized(args.model)
        and not linear_transforms(read_json(args.model / "config.json"))
    ):
        if args.mxfp8_linear_qdq or args.moe_backend != "auto" or args.linear_backend != "auto":
            raise ValueError("do not request candidate kernels for text-only BF16 generation")
        return reference_options(args)
    return kernel_options(args)


def check_architecture(config):
    """A HY4 model name is not proof that a build supports its exact architecture."""
    architectures = hy4.runtime_architectures(original_config(config))
    if not any(arch.lower().startswith(("hyv4", "hy4")) for arch in architectures):
        return
    from vllm import ModelRegistry

    if not set(architectures).intersection(ModelRegistry.get_supported_archs()):
        raise ValueError(
            f"vLLM {version('vllm')} has no registered implementation for {architectures}. "
            "Install a compatible vLLM build or model plugin; do not rename the architecture."
        )


def _install_transforms(llm, model, options):
    config = read_json(Path(model) / "config.json")
    online = linear_transforms(config)
    if not online:
        return None
    if not options.get("enforce_eager"):
        raise ValueError("online activation transforms require eager execution")
    expected = hy4.runtime_architectures(original_config(config))
    if options.get("hf_overrides", {}).get("architectures") != expected:
        raise ValueError("online activation transforms require the original architecture")
    targets = online["targets"]
    counts = llm.collective_rpc(
        "autoquant_install_transforms", args=(str(model), targets, online["model_name"])
    )
    if (
        not counts
        or len(counts) != options["tensor_parallel_size"]
        or any(type(n) is not int or n != len(targets) for n in counts)
    ):
        raise ValueError(f"expected {len(targets)} online transforms per TP rank, got {counts}")
    return counts


def observe(llm, model, options, *, linear_qdq, ablation=None):
    # Compensation must precede activation rounding on the same Linear.
    counts = _install_transforms(llm, model, options)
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
            if counts:
                worker["linear_transforms"] = counts[rank]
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
