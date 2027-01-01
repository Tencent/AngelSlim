# SPDX-License-Identifier: Apache-2.0
"""Replay frozen vLLM subblocks using the original checkpoint and aligned tokens."""

from collections import defaultdict
from functools import partial

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .reconstruction import Projection, fit_nmse
from .smooth.struct import input_name, learned_layout


def block_groups(reader, specs, *, joint_mlp=True):
    """Group by physical input, never by the order of checkpoint shards."""
    layout = learned_layout(reader.model_name)
    layers = defaultdict(dict)
    for spec in specs:
        if spec["method"] == "flatquant":
            _, source = layout.describe(spec["name"])
            leaf = source.split(".", 3)[-1]
            layers[source.removesuffix(leaf)][leaf] = spec
    for prefix, entries in layers.items():
        blocks = {}
        for kind, leaves in layout.reconstruction_blocks.items():
            if not entries.keys() & set(leaves):
                continue
            if missing := set(leaves) - entries.keys():
                raise ValueError(
                    f"{prefix}{kind}: incomplete FlatQuant block, missing {sorted(missing)}"
                )
            for leaf in leaves:
                expected = layout.fused_members(prefix + leaf)
                if expected and expected != {input_name(k) for k in entries[leaf]["targets"]}:
                    raise ValueError(f"{prefix}{leaf}: incomplete fused FlatQuant block")
            blocks[kind] = [entries[leaf] for leaf in leaves]
        if joint_mlp and "routed_moe" in blocks and "shared_mlp" in blocks:
            if reader.config.get("routed_expert_hidden_size") is not None:
                raise ValueError(
                    f"{prefix}latent experts do not share the MLP input; use subblock replay"
                )
            blocks["mlp"] = blocks.pop("routed_moe") + blocks.pop("shared_mlp")
        yield from blocks.items()


def _swiglu(value, limit=0):
    gate, up = value.chunk(2, dim=-1)
    if limit > 0:
        gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    return F.silu(gate) * up


def routed_replay(reader, specs, x, ids, weights):
    """Reproduce output routing (the supported vLLM kernels), not HF input weighting."""
    first, second = specs
    count, rows, width = first["expert_shape"]
    if width != x.size(1) or rows % 2 or second["expert_shape"] != (count, width, rows // 2):
        raise ValueError(f"{first['name']}: invalid routed block weight shapes")
    if (
        ids.ndim != 2
        or ids.shape != weights.shape
        or ids.size(0) != x.size(0)
        or ids.dtype not in (torch.int32, torch.int64)
        or not weights.is_floating_point()
        or not torch.isfinite(weights).all()
        or (ids >= count).any()
        or not (ids >= 0).any(dim=1).all()
    ):
        raise ValueError(f"{first['name']}: invalid topk_ids / topk_weights")
    active = ids[ids >= 0].unique().tolist()
    routes = []
    for expert, w1, w2 in zip(
        active, reader.expert_weights(first, active), reader.expert_weights(second, active)
    ):
        tokens, slots = torch.where(ids == expert)
        scores = weights[tokens, slots].to(device=x.device, dtype=x.dtype).unsqueeze(1)
        routes.append((tokens.to(x.device), scores, w1, w2))
    limit = float(reader.config.get("swiglu_limit") or 0)

    def replay(gate_up, down):
        def run(inputs, w1, w2):
            hidden = gate_up(inputs, w1.to(x))
            return down(_swiglu(hidden, limit), w2.to(x))

        output = torch.zeros_like(x)
        for tokens, scores, w1, w2 in routes:
            inputs = x.index_select(0, tokens)
            if torch.is_grad_enabled():
                # Recompute expert intermediates during backward. The saved weights
                # stay BF16 on CPU; only one expert's QDQ workspace is needed.
                values = checkpoint(
                    run, inputs, w1, w2, use_reentrant=False, preserve_rng_state=False
                )
            else:
                values = run(inputs, w1, w2)
            output.index_add_(0, tokens, values * scores)
        return output

    return replay


def _replay(reader, samples, kind, specs, device, span):
    first, second = specs[:2]
    name = first["name"]
    rows = samples.get_tensor(name)
    if rows.ndim != 2 or not rows.numel():
        raise ValueError(f"{name}: expected nonempty token rows")
    # The reservoir is already a uniform sample. Slice every aligned field identically.
    x = rows[span].to(device=device, dtype=torch.float32, copy=True)

    def aligned(key):
        if key not in samples.keys():
            raise ValueError(
                f"missing {key}; recollect aligned vLLM samples for block reconstruction"
            )
        value = samples.get_tensor(key)
        if value.size(0) != rows.size(0):
            raise ValueError(f"{key}: expected aligned token rows")
        return value[span].clone()

    if kind in ("routed_moe", "mlp"):
        routed = routed_replay(
            reader, specs[:2], x, aligned(name + ".topk_ids"), aligned(name + ".topk_weights")
        )
        if kind == "routed_moe":
            return routed, x.size(0)
    if kind in ("shared_mlp", "mlp"):
        shared_in, shared_out = specs[-2:]
        if kind == "shared_mlp" and any(
            not torch.equal(rows, samples.get_tensor(input_name(k))) for k in shared_in["targets"]
        ):
            raise ValueError(f"{name}: fused projections have inconsistent inputs")
        gate_up = reader.reconstruction_weight(shared_in).to(x)
        down = reader.reconstruction_weight(shared_out).to(x)

        def shared(fc1, fc2):
            return fc2(_swiglu(fc1(x, gate_up)), down)

        if kind == "shared_mlp":
            return shared, x.size(0)

        def replay(fc1, fc2, shared_fc1, shared_fc2):
            # Both branches consume the *same* pre-router hidden state. Never
            # combine independently sampled shared and routed outputs.
            return routed(fc1, fc2) + shared(shared_fc1, shared_fc2)

    elif kind == "gated_attention":
        attn = aligned(second["name"] + ".pre_gate").to(x)
        gate = reader.reconstruction_weight(first).to(x)
        out = reader.reconstruction_weight(second).to(x)
        if attn.ndim != 2 or attn.size(1) != out.size(1) or attn.size(1) % gate.size(0):
            raise ValueError(f"{name}: incompatible attention/gate widths")
        # Headwise and elementwise gates differ only in the repeat factor.
        repeat = attn.size(1) // gate.size(0)

        def replay(linear_gate, o_proj):
            scores = linear_gate(x, gate).sigmoid().repeat_interleave(repeat, dim=1)
            return o_proj(attn * scores, out)

    else:
        raise ValueError(f"unsupported FlatQuant block: {kind}")
    return replay, x.size(0)


@torch.inference_mode(False)
@torch.enable_grad()
def solve_block(
    reader,
    samples,
    kind,
    specs,
    device,
    *,
    block_tokens=8,
    block_size=128,
    steps=20,
    lr=0.01,
    learnable_clipping=True,
    loss="nmse",
    minimum_gain=0.0,
):
    if type(block_tokens) is not int or block_tokens < 1:
        raise ValueError("block_tokens must be a positive integer")
    replay_for = partial(_replay, reader, samples, kind, specs, device)
    validation = None
    if kind in ("routed_moe", "mlp"):
        rows = samples.get_tensor(specs[0]["name"])
        if rows.ndim != 2 or rows.size(0) < 2:
            raise ValueError(
                "routed FlatQuant needs at least two tokens for fitting and validation"
            )
        block_tokens = min(block_tokens, rows.size(0) // 2)
        validation = partial(replay_for, slice(block_tokens, 2 * block_tokens))

    with torch.autocast(device_type=torch.device(device).type, enabled=False):
        replay, tokens = replay_for(slice(block_tokens))
        projections = [
            Projection(
                "flatquant",
                reader.shape(s["targets"][0])[-1],
                device,
                block_size,
                s["qdq"],
                learnable_clipping,
            )
            for s in specs
        ]
        results = fit_nmse(
            projections,
            replay,
            steps=steps,
            lr=lr,
            loss=loss,
            validation=validation,
            minimum_gain=minimum_gain,
        )
    for _, report in results:
        report.update(
            method="flatquant",
            reconstruction=kind,
            tokens=tokens,
            metric="block_rtn_relative_output_sse",
            selected="flatquant" if report["improved"] else "identity",
            members=[s["name"] for s in specs],
        )
    return results
