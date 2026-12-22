# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local, opt-in QDQ for activations and projection-level sensitivity probes."""

from __future__ import annotations

from .artifacts import digest


def mxfp8_qdq(x):
    """Round 32-wide E4M3 blocks with E8M0 scales. Keep the downstream GEMM dtype."""
    import torch

    if x.ndim < 1 or x.shape[-1] % 32 or not x.is_floating_point():
        raise ValueError("MXFP8 requires floating inputs with width divisible by 32")
    if not x.numel():
        return x
    flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16).contiguous()
    if flat.is_cuda:
        from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
            dequant_mxfp8_to_bf16,
            mxfp8_e4m3_quantize,
        )

        values, scales = mxfp8_e4m3_quantize(flat)
        out = dequant_mxfp8_to_bf16(values, scales)
    else:
        blocks = flat.float().reshape(-1, 32)
        amax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
        scale = torch.exp2(torch.ceil(torch.log2(amax / 448)).clamp(-127, 127))
        out = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).bfloat16()
    return out.reshape_as(x).to(x.dtype)


def projections(value):
    """Canonicalize aliases before logging, selecting weights or comparing protocols."""
    selected = {item.strip() for item in value.split(",")}
    if not selected <= {"gate", "up", "down", "gate_up", "all"}:
        raise ValueError("expected comma-separated gate, up, down, gate_up or all")
    if "all" in selected:
        return ["gate", "up", "down"]
    if "gate_up" in selected:
        selected.update(("gate", "up"))
    return [name for name in ("gate", "up", "down") if name in selected]


def check_projection_support(config):
    """A runtime probe must respect the same model format policy as an export."""
    from tools.autoquant.quant.adapters import FAMILIES

    for cfg in (config, config.get("text_config") or {}):
        types = [cfg.get("model_type"), *(cfg.get("architectures") or [])]
        for family in FAMILIES:
            if family.allowed_formats and any(family.matches(t) for t in types if t):
                if "nvfp4" not in family.allowed_formats:
                    raise ValueError("projection probe is not supported for this architecture")


def _round_experts(weights):
    """One global scale per selected expert matrix, NOT one per output channel."""
    from .emulation import per_token_nvfp4

    # Flatten the selected matrix into one row. The 16-wide blocks still
    # partition input channels exactly. Bound scratch to a few experts at a time.
    step = max(1, 2**21 // weights[0].numel())
    for batch in weights.split(step):
        rounded = per_token_nvfp4(batch.reshape(len(batch), -1))
        batch.copy_(rounded.view_as(batch))


def round_projections(w13, w2, selected):
    """RTN weight-only probe of the unshuffled [gate; up] and down expert matrices."""
    import torch

    if (
        w13.ndim != 3
        or w2.ndim != 3
        or not w13.numel()
        or w13.shape != (w2.shape[0], 2 * w2.shape[2], w2.shape[1])
        or any(w.dtype != torch.bfloat16 or w.shape[-1] % 16 for w in (w13, w2))
    ):
        raise ValueError("expected BF16 [E,2I,H] and [E,H,I] with aligned input dimensions")
    with torch.no_grad():
        if "gate" in selected and "up" in selected:
            _round_experts(w13)  # the fused pair shares its global scale
        elif "gate" in selected:
            _round_experts(w13.chunk(2, dim=1)[0])
        elif "up" in selected:
            _round_experts(w13.chunk(2, dim=1)[1])
        if "down" in selected:
            _round_experts(w2)


def install(model, modes):
    """Alter only the fresh scoring worker's in-memory tensors, never a saved checkpoint."""
    import torch

    routed = modes.get("routed_expert_mxfp8")
    selected = modes.get("moe_ablate_proj")
    hits, fired = [], set()
    suffixes = ("routed_expert_down_proj", "routed_expert_up_proj")

    def before(layer, inputs):
        x = inputs[0]
        if x.numel():
            fired.add(id(layer))
            if routed == "wa":
                return (mxfp8_qdq(x), *inputs[1:])

    with torch.inference_mode():
        for name, layer in model.named_modules():
            method = getattr(layer, "quant_method", None)
            prefix = getattr(layer, "prefix", None) or name
            if routed and prefix.rsplit(".", 1)[-1] in suffixes:
                if (
                    not any(c.__name__ == "UnquantizedLinearMethod" for c in type(method).__mro__)
                    or layer.weight.dtype != torch.bfloat16
                ):
                    raise ValueError(f"{name}: routed projection must be unquantized BF16")
                layer.weight.copy_(mxfp8_qdq(layer.weight))
                layer.register_forward_pre_hook(before)
                hits.append(prefix)
            if selected and "w13_weight" in getattr(layer, "_parameters", {}):
                if not name.endswith((".experts", ".experts.routed_experts")):
                    continue
                # A shuffled or interleaved layout cannot be split at the midpoint.
                backend = getattr(method, "unquantized_backend", None)
                if (
                    getattr(backend, "name", backend) != "TRITON"
                    or getattr(layer.moe_config, "use_ep", False)
                    or not layer.moe_config.is_act_and_mul
                    or "uninterleave" in str(layer.activation).lower()
                ):
                    raise ValueError(f"{name}: need unquantized Triton gated experts without EP")
                round_projections(layer.w13_weight, layer.w2_weight, selected)
                hits.append(name)
    if not hits:
        raise ValueError("requested runtime QDQ matched no modules")
    if routed:
        pairs = [{n.rpartition(".")[0] for n in hits if n.endswith(s)} for s in suffixes]
        if pairs[0] != pairs[1] or len(hits) != 2 * len(pairs[0]):
            raise ValueError("missing or duplicate routed up/down projection")

    def evidence():
        if routed and len(fired) != len(hits):
            raise ValueError(f"routed projection coverage mismatch: {len(fired)} of {len(hits)}")
        return {"modes": modes, "modules": len(hits), "layout": digest(sorted(hits))}

    return evidence
