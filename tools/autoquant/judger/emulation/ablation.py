# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select, validate and record opt-in probes of unquantized projections."""

from evaluation.data_utils import digest

from . import mxfp4, nvfp4
from .mxfp8 import mxfp8_qdq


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


def check_projection_support(config, fmt="nvfp4"):
    """A runtime probe must respect the same model format policy as an export."""
    from tools.autoquant.quant.adapters import FAMILIES

    for cfg in (config, config.get("text_config") or {}):
        types = [cfg.get("model_type"), *(cfg.get("architectures") or [])]
        for family in FAMILIES:
            if family.allowed_formats and any(family.matches(t) for t in types if t):
                if fmt not in family.allowed_formats:
                    raise ValueError("projection probe is not supported for this architecture")


def round_projections(w13, w2, selected, fmt="nvfp4"):
    """Apply a weight-only diagnostic to an unshuffled [gate; up] and down pair."""
    import torch

    if not selected or not set(selected) <= {"gate", "up", "down"}:
        raise ValueError("expected normalized projection names")
    if fmt not in ("mxfp4", "nvfp4"):
        raise ValueError(f"unsupported expert probe format: {fmt}")
    width = 32 if fmt == "mxfp4" else 16
    if (
        w13.ndim != 3
        or w2.ndim != 3
        or not w13.numel()
        or w13.shape != (w2.shape[0], 2 * w2.shape[2], w2.shape[1])
        or any(w.dtype != torch.bfloat16 or w.shape[-1] % width for w in (w13, w2))
    ):
        raise ValueError("expected BF16 [E,2I,H] and [E,H,I] with aligned input dimensions")
    apply = mxfp4.round_experts if fmt == "mxfp4" else nvfp4.round_experts
    with torch.no_grad():
        if "gate" in selected and "up" in selected:
            apply(w13)  # Keep the fused matrix together for formats with a global scale.
        elif "gate" in selected:
            apply(w13.chunk(2, dim=1)[0])
        elif "up" in selected:
            apply(w13.chunk(2, dim=1)[1])
        if "down" in selected:
            apply(w2)


def install(model, modes):
    """Alter only the fresh scoring worker's in-memory tensors, never a saved checkpoint."""
    import torch

    routed = modes.get("routed_expert_mxfp8")
    selected = modes.get("moe_ablate_proj") or modes.get("moe_mxfp4_proj")
    if len(modes) != 1 or not (routed or selected) or routed not in (None, "w", "wa"):
        raise ValueError("select one valid QDQ probe")
    fmt = "mxfp4" if "moe_mxfp4_proj" in modes else "nvfp4"
    hits, fired = {}, set()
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
                if prefix in hits:
                    raise ValueError("duplicate routed projection")
                hits[prefix] = layer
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
                hits[name] = layer
    if not hits:
        raise ValueError("requested runtime QDQ matched no modules")
    if routed:
        pairs = [{n.rpartition(".")[0] for n in hits if n.endswith(s)} for s in suffixes]
        if pairs[0] != pairs[1] or len(hits) != 2 * len(pairs[0]):
            raise ValueError("missing or duplicate routed up/down projection")

    # Don't edit any weight until every layer and the projection pairs have been checked.
    with torch.inference_mode():
        for layer in hits.values():
            if routed:
                layer.weight.copy_(mxfp8_qdq(layer.weight))
                layer.register_forward_pre_hook(before)
            else:
                round_projections(layer.w13_weight, layer.w2_weight, selected, fmt)

    def evidence():
        if routed and len(fired) != len(hits):
            raise ValueError(f"routed projection coverage mismatch: {len(fired)} of {len(hits)}")
        return {
            "modes": modes,
            "modules": len(hits),
            "layout": digest(sorted(hits)),
            "algorithm": (
                "block_mxfp8" if routed else ("block_mxfp4" if fmt == "mxfp4" else "matrix_rtn_v2")
            ),
        }

    return evidence
