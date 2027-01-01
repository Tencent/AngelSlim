# Copyright 2025 Tencent Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Smooth statistics I/O and per-layer alpha grid search.

Combines:

* The smooth-stat data structure & JSON I/O — the single bridge between
  Phase 1 (vLLM online stat collection) and Phase 2 (offline weight
  conversion).  The JSON file written by ``get_smooth_stats`` is consumed
  by ``apply_qk_smooth`` / ``apply_vo_smooth`` / ``apply_down_proj_smooth``.
* The *pure-tensor* core of :class:`SmoothAlphaSearcher`: it takes
  already-collected ``x``, ``w``, ``act_absmax`` tensors (typically on a
  single TP shard) and returns the best alpha + smooth_weight by
  minimising fake-quant MSE.  No distributed primitives, no module
  discovery, no FusedMoE awareness — those concerns live in
  ``smooth/vllm/searcher_dist.py``.
"""

import json
import math
import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Tuple

import torch

from ...flatquant_replay import block_groups, solve_block
from ...linear_transforms import ONLINE, validate_blocks
from ...reconstruction import group_sizes, solve
from ..struct import input_name, layer_prefix, learned_layout
from .tensor_math import (
    awq_scale,
    bf16_equivalence_error,
    channel_importance,
    consumer_error,
    norm_scale,
    power_of_two_smooth_scale,
    producer_equivalence_error,
    smooth_default,
    smooth_per_tensor_act_first,
    smooth_qdq_act,
    smooth_qdq_weight,
)

__all__ = [
    "TensorReader",
    "offline_group_specs",
    "build_plan",
    "load_smooth_plan",
    "search_offline_scales",
    "search_offline_plan",
    # smooth_stats
    "SmoothStats",
    "load_smooth_stats",
    "save_smooth_stats",
    "load_alpha_search_results",
    "save_alpha_search_results",
    # searcher
    "smooth_alpha_search_layer",
]


# ===========================================================================
# Smooth-stat data structure & JSON I/O
# ===========================================================================


@dataclass
class SmoothStats:
    """A single layer's smooth statistics."""

    absmax: Optional[torch.Tensor]  # [C] per-channel absmax
    ema: Optional[torch.Tensor]  # [C] per-channel EMA
    call_count: int = 0


def load_smooth_stats(json_path: str, use_ema: bool = False) -> dict:
    """Load smooth stats from JSON file and convert lists back to tensors.

    The original ``smooth_stats.json`` schema is::

        {
          "<layer_key>": {
            "absmax": [float, ...],
            "ema":    [float, ...],
            "call_count": int
          },
          ...
        }

    Args:
        json_path: path to smooth_stats.json.
        use_ema: if True, use the EMA field as the per-channel scale;
            otherwise use absmax.

    Returns:
        ``dict[layer_key, {"scale": Tensor[C], "call_count": int}]``.
    """
    with open(json_path, "r") as f:
        raw = json.load(f)

    field = "ema" if use_ema else "absmax"
    out = {}
    for key, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        vals = entry.get(field)
        if vals is None:
            continue
        out[key] = {
            "scale": torch.tensor(vals, dtype=torch.float32),
            "call_count": int(entry.get("call_count", 0)),
        }
    return out


def save_smooth_stats(stats: dict, json_path: str) -> None:
    """Serialise ``model._smooth_stats``-shaped data to JSON.

    Args:
        stats: the dict returned by ``get_smooth_stats(model)`` — already
            JSON-serialisable (lists, ints).
        json_path: target file path.
    """
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(stats, f, indent=2)


def load_alpha_search_results(json_path: str) -> dict:
    """Load smooth_alpha_search.json.

    Returns the inner ``"results"`` dict if present, otherwise the whole
    payload (for forwards compat with older / flatter formats)::

        {
          "<layer_key>": {
            "alpha": [float, ...],     # per-rank list under TP
            "smooth_weight": [float],  # full [intermediate_size]
            "loss": float
          },
          ...
        }
    """
    with open(json_path, "r") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "results" in raw:
        return raw["results"]
    return raw


def save_alpha_search_results(payload: dict, json_path: str) -> None:
    """Save alpha search payload (config + results) to JSON."""
    os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)


# ===========================================================================
# Per-layer alpha grid search
# ===========================================================================


def smooth_alpha_search_layer(
    x: torch.Tensor,
    w: torch.Tensor,
    act_absmax: torch.Tensor,
    config,
) -> Tuple[float, torch.Tensor, float]:
    """Run the per-layer grid search.

    Args:
        x: ``[N, in_features]`` raw activation (float, on the search device).
        w: ``[out_features, in_features]`` weight tensor (float, on device).
        act_absmax: ``[in_features]`` per-channel activation absmax/EMA.
        config: ``SmoothAlphaSearchConfig`` instance.

    Returns:
        Tuple of ``(best_alpha_or_mul, best_smooth_weight, best_loss)``.
        For ``smooth_search_mode="per-tensor-act-first"`` the first
        element is the optimal multiplier; for ``"default"`` it is the
        optimal ``alpha``.
    """
    cfg = config
    device = x.device
    act_absmax = act_absmax.float().to(device).clamp(min=1e-8)
    weight_absmax = w.abs().max(dim=0).values.clamp(min=1e-8)

    # Reference output (computed once)
    y_ref = x @ w.T  # [N, out_feat]

    if cfg.smooth_search_mode == "default":
        alphas = torch.linspace(cfg.alpha_min, cfg.alpha_max, cfg.alpha_steps).tolist()
        losses = torch.empty(len(alphas), device=device)
        for i, alpha in enumerate(alphas):
            smooth = smooth_default(
                act_absmax,
                weight_absmax,
                alpha=alpha,
                smooth_min=cfg.smooth_min,
                smooth_max=cfg.smooth_max,
            )
            x_smoothed = x / smooth.unsqueeze(0)
            w_smoothed = w * smooth.unsqueeze(0)
            x_q = smooth_qdq_act(
                x_smoothed,
                method=cfg.act_quant_method,
                quant_type=cfg.act_quant_type,
                bits=cfg.weight_quant_bits,
            )
            w_q = smooth_qdq_weight(
                w_smoothed,
                method=cfg.weight_quant_method,
                quant_type=cfg.weight_quant_type,
                bits=cfg.weight_quant_bits,
                group_size=cfg.weight_group_size,
                block_size=cfg.block_size,
            )
            y_q = x_q @ w_q.T
            losses[i] = ((y_ref - y_q) ** 2).mean()

        best_idx = int(losses.argmin().item())
        best_alpha = alphas[best_idx]
        best_smooth = smooth_default(
            act_absmax,
            weight_absmax,
            alpha=best_alpha,
            smooth_min=cfg.smooth_min,
            smooth_max=cfg.smooth_max,
        )
        return best_alpha, best_smooth, losses[best_idx].item()

    elif cfg.smooth_search_mode == "per-tensor-act-first":
        muls = torch.linspace(cfg.act_mul_min, cfg.act_mul_max, cfg.alpha_steps).tolist()
        losses = torch.empty(len(muls), device=device)
        for i, mul in enumerate(muls):
            smooth = smooth_per_tensor_act_first(
                act_absmax,
                mul=mul,
                smooth_min=cfg.smooth_min,
                smooth_max=cfg.smooth_max,
            )
            x_smoothed = x / smooth.unsqueeze(0)
            w_smoothed = w * smooth.unsqueeze(0)
            x_q = smooth_qdq_act(
                x_smoothed,
                method=cfg.act_quant_method,
                quant_type=cfg.act_quant_type,
                bits=cfg.weight_quant_bits,
            )
            w_q = smooth_qdq_weight(
                w_smoothed,
                method=cfg.weight_quant_method,
                quant_type=cfg.weight_quant_type,
                bits=cfg.weight_quant_bits,
                group_size=cfg.weight_group_size,
                block_size=cfg.block_size,
            )
            y_q = x_q @ w_q.T
            losses[i] = ((y_ref - y_q) ** 2).mean()

        best_idx = int(losses.argmin().item())
        best_mul = muls[best_idx]
        best_smooth = smooth_per_tensor_act_first(
            act_absmax,
            mul=best_mul,
            smooth_min=cfg.smooth_min,
            smooth_max=cfg.smooth_max,
        )
        return best_mul, best_smooth, losses[best_idx].item()

    else:
        raise ValueError(f"Unknown smooth_search_mode: {cfg.smooth_search_mode}")


# Offline Smooth.
class TensorReader:
    """Read BF16 checkpoint tensors on demand."""

    def __init__(self, root, model_name=""):
        from safetensors import safe_open

        from ..struct import resolve_model_name

        self.root = Path(root).resolve()
        config = json.loads((self.root / "config.json").read_text())
        self.config = config.get("text_config") or config
        self.model_name = resolve_model_name(model_name)
        if any(c.get("quantization_config") is not None for c in (config, self.config)):
            raise ValueError("Offline Smooth requires original BF16 input")
        index = self.root / "model.safetensors.index.json"
        if index.is_file():
            self.weight_map = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.root / "model.safetensors", framework="pt") as handle:
                self.weight_map = {key: "model.safetensors" for key in handle.keys()}
        self.layer_prefix = layer_prefix(self.weight_map)
        self._shapes = {}

    def has(self, key):
        return key in self.weight_map

    def shape(self, key):
        from safetensors import safe_open

        if key not in self._shapes:
            with safe_open(self.root / self.weight_map[key], framework="pt") as handle:
                self._shapes.update(
                    (k, tuple(handle.get_slice(k).get_shape())) for k in handle.keys()
                )
        return self._shapes[key]

    def get(self, key):
        from safetensors import safe_open

        with safe_open(self.root / self.weight_map[key], framework="pt", device="cpu") as handle:
            tensor = handle.get_tensor(key)
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"Offline Smooth requires original BF16 tensor: {key}")
        return tensor

    def expert_layout(self, name, targets):
        """Validate one complete routed projection and order its keys by expert, then gate/up."""
        shape = self.shape(targets[0])
        count = self.config.get("num_experts") or self.config.get("n_routed_experts")
        if (
            len(shape) == 3
            and len(targets) == 1
            and (count is None or count == shape[0])
            and not re.search(r"\.experts\.\d+\.", targets[0])
        ):
            return shape, targets
        if len(shape) != 2 or not count:
            raise ValueError(f"{name}: invalid expert layout or missing expert count")
        prefix = targets[0].rsplit(".", 3)[0]
        parts = ("down",) if name.endswith(".down_proj") else ("gate", "up")
        ordered = [f"{prefix}.{i}.{part}_proj.weight" for i in range(count) for part in parts]
        if set(targets) != set(ordered) or any(self.shape(k) != shape for k in targets):
            raise ValueError(f"{name}: expected complete split experts with matching shapes")
        return (count, len(parts) * shape[0], shape[1]), ordered

    def expert_weights(self, spec, active):
        """Load only the experts used by this replay, in routing order."""
        from safetensors import safe_open

        keys = spec["targets"]
        if len(self.shape(keys[0])) == 2:
            parts = len(keys) // spec["expert_shape"][0]
            for i in active:
                weights = [self.get(k) for k in keys[i * parts : (i + 1) * parts]]
                yield weights[0] if parts == 1 else torch.cat(weights)
            return
        (key,) = keys
        with safe_open(self.root / self.weight_map[key], framework="pt") as handle:
            source = handle.get_slice(key)
            if source.get_dtype() != "BF16":
                raise ValueError(f"expected BF16 expert weights: {key}")
            for i in active:
                yield source[i]

    def reconstruction_weight(self, spec):
        """Sample across experts without loading a multi-GB stack on the search device."""
        if spec["kind"] != "moe":
            weights = [self.get(k) for k in spec["targets"]]
            return weights[0] if len(weights) == 1 else torch.cat(weights)
        experts, rows, _ = spec["expert_shape"]
        active = [i * (experts - 1) // 3 for i in range(4)]
        tiles = []
        for i, weight in enumerate(self.expert_weights(spec, active)):
            start = (i * ((rows - 1) // 128) // 3) * 128
            tiles.append(weight[start : start + 128])
        return torch.cat(tiles)


def _learned_specs(reader, groups):
    layout = learned_layout(reader.model_name)
    by_input = {}
    for key, group in sorted(groups.items()):
        method, fmt = group.transform, group.fmt
        name = input_name(key)
        kind, source = layout.describe(name, int(reader.config["num_hidden_layers"]))
        qdq = dict(format_name=fmt.name, group_size=fmt.group, act=getattr(fmt, "act", None))
        spec = by_input.setdefault(
            source, dict(name=name, kind=kind, method=method, qdq=qdq, targets=[])
        )
        if spec["method"] != method or spec["qdq"] != qdq:
            raise ValueError(f"{source}: fused projections need the same transform and format")
        shape = reader.shape(key)
        if not shape or min(shape) <= 0 or (kind != "moe" and len(shape) != 2):
            raise ValueError(f"{key}: invalid {kind} projection shape {shape}")
        spec["targets"].append(key)
    for source, spec in by_input.items():
        if spec["kind"] == "moe":
            spec["expert_shape"], spec["targets"] = reader.expert_layout(source, spec["targets"])
        spec["consumers"] = spec["targets"]
        siblings = layout.fused_members(source)
        if siblings and siblings != {input_name(k) for k in spec["targets"]}:
            raise ValueError(f"{source}: select all fused projections for the same transform")
    return list(by_input.values())


def offline_group_specs(
    reader,
    modules=None,
    config_groups=None,
    algorithm="rtn",
    gptq=None,
    ignore=(),
):
    """Select supported targets; all consumers of their input must be compensated."""
    from ....quant.ckpt_convert.convert import (
        Router,
        build_groups,
        compile_pattern,
        module_name,
    )
    from ..struct import DEFAULT_MODULES, get_smooth_pairs

    if modules is None and config_groups is None:
        modules = DEFAULT_MODULES
    patterns = [modules] if isinstance(modules, str) else modules
    if patterns is not None and (
        not isinstance(patterns, list) or not all(isinstance(p, str) for p in patterns)
    ):
        raise ValueError("smooth.modules must be a regex or a list of regexes")
    matchers = [re.compile(p.removeprefix("re:")) for p in patterns or []]
    router = Router(build_groups(config_groups, algorithm, gptq)) if config_groups else None
    ignored = [compile_pattern(p) for p in ignore]
    requested, learned = {}, {}
    required = (
        {g.name for g in router.groups if g.needs_plan and not g.smooth} if router else set()
    )
    for key in reader.weight_map:
        name = module_name(key)
        if any(m(name) for m in ignored):
            continue
        group = router.route(name) if router else None
        if router and (group is None or not group.needs_plan):
            continue
        # Legacy smooth.modules in a template can be narrower than the learned groups.
        if group and group.transform in ONLINE:
            learned[key] = group
        elif patterns is not None and not any(m.search(input_name(key)) for m in matchers):
            if group and not group.smooth:
                raise ValueError(
                    f"{name}: smooth.modules excludes a requested {group.transform} target"
                )
            continue
        requested[key] = group.transform if group else "smooth"
        if group:
            required.discard(group.name)
    if required:
        raise ValueError(f"transform groups matched no weights: {sorted(required)}")
    specs = _learned_specs(reader, learned) if learned else []
    supported = set(learned)
    if supported == requested.keys():
        return specs
    for spec in get_smooth_pairs(reader.model_name, reader):
        targets = [key for key in spec["consumers"] if key in requested and key not in supported]
        if targets:
            methods = {requested[k] for k in spec["consumers"] if k in requested}
            if len(methods) > 1:
                raise ValueError(
                    f'{spec["name"]}: consumers sharing an input need the same transform'
                )
            spec["method"] = methods.pop()
            spec["targets"] = targets
            supported.update(targets)
            specs.append(spec)
    unsupported = requested.keys() - supported
    if any(requested[k] != "smooth" for k in unsupported):
        raise ValueError(f"unsupported transform targets: {sorted(unsupported)[:5]}")
    if unsupported:
        warnings.warn(
            f"Offline Smooth skips {len(unsupported)} unsupported targets: "
            f"{sorted(unsupported)[:5]}",
            stacklevel=2,
        )
    return specs


def smooth_selection(options):
    keys = ("modules", "config_groups", "algorithm", "gptq", "ignore")
    return {key: options[key] for key in keys if key in options}


def target_absmax(spec, stats, device="cpu"):
    return torch.stack(
        [
            torch.as_tensor(stats[input_name(key)]["absmax"], dtype=torch.float32, device=device)
            for key in spec["targets"]
        ]
    ).amax(0)


def _merge_operations(target, operations):
    for key, ops in operations.items():
        target.setdefault(key, []).extend(ops)


def weight_input_absmax(reader, keys):
    maximum = None
    for key in keys:
        weight = reader.get(key)
        if weight.ndim != 2 or not weight.numel():
            raise ValueError(f"expected nonempty matrix: {key}")
        current = weight.float().abs().amax(0)
        if maximum is not None and current.shape != maximum.shape:
            raise ValueError(f"consumer input dimension mismatch: {key}")
        maximum = current if maximum is None else torch.maximum(maximum, current)
    if maximum is None:
        raise ValueError("no Smooth target weights")
    return maximum


def _offline_operations(spec):
    """Map a Smooth group to per-tensor compensation operations."""
    name = spec["name"]
    if spec.get("method") in ONLINE:
        return {key: [dict(op="inverse_transpose", axis=1, scale=name)] for key in spec["targets"]}
    scale = name + (".actual" if "norm" in spec else ".scale")
    operations = {key: [dict(op="mul", axis=1, scale=scale)] for key in spec["consumers"]}
    if "norm" in spec:
        operations[spec["norm"]] = [dict(op="replace", axis=0, scale=name + ".norm_replacement")]
    else:
        operations[spec["producer"]] = [
            dict(op="div", axis=0, scale=scale, selector=spec.get("selector"))
        ]
    return operations


def _validate_offline_plan(reader, operations, scales):
    """Check scales and compensation shapes against shard headers."""
    validated = set()
    for key, ops in operations.items():
        shape = reader.shape(key)
        for op in ops:
            value = scales[op["scale"]]
            if op["op"] == "inverse_transpose":
                basis = (op["scale"], shape[-1])
                if basis not in validated:
                    validate_blocks(value, shape[-1])
                    validated.add(basis)
                continue
            if value.ndim != 1 or not value.numel() or not torch.isfinite(value).all():
                raise ValueError(f"invalid Smooth scale: {op['scale']}")
            if op["op"] == "replace":
                valid = shape == tuple(value.shape)
            else:
                if (value <= 0).any() or not torch.equal(value.log2(), value.log2().round()):
                    raise ValueError(
                        f"Smooth scale must be a positive power of two: {op['scale']}"
                    )
                selector = op.get("selector")
                if selector:
                    valid = (
                        len(shape) == 2
                        and shape[0] == selector["heads"] * selector["head_width"]
                        and value.numel() == selector["heads"] * selector["length"]
                        and 0 <= selector["offset"]
                        and selector["offset"] + selector["length"] <= selector["head_width"]
                    )
                else:
                    valid = len(shape) == 2 and shape[op["axis"]] == value.numel()
            if not valid:
                raise ValueError(f"Smooth compensation shape mismatch: {key}")


def _scale_policy(groups):
    policies = {"block_matrix" if g["method"] in ONLINE else "power_of_two" for g in groups}
    return "mixed" if len(policies) > 1 else next(iter(policies), "power_of_two")


def _plan_signature(groups):
    return {g["name"]: (g["targets"], g.get("method", "smooth"), g.get("qdq")) for g in groups}


def _validate_clipping(reader, groups):
    for group in groups:
        if "clipping" not in group:
            continue
        clip = group["clipping"]
        width = reader.shape(group["targets"][0])[-1]
        if (
            group["method"] != "flatquant"
            or not isinstance(clip, dict)
            or set(clip) != {"activation", "weight", "activation_group", "weight_group"}
            or any(
                type(clip[k]) not in (float, int) or not 0 < clip[k] <= 1
                for k in ("activation", "weight")
            )
            or any(
                type(clip[k]) is not int or clip[k] != size
                for k, size in group_sizes(width, **group["qdq"]).items()
            )
        ):
            raise ValueError(f"{group['name']}: invalid FlatQuant clipping settings")


def load_smooth_plan(path, selection=None, model_name=""):
    """Load and validate (operations, scales, manifest)."""
    from safetensors import safe_open

    from ..struct import resolve_model_name

    path = Path(path)
    manifest = json.loads(path.read_text())
    plan_model = resolve_model_name(
        manifest.get("model_name") or model_name, profile=manifest.get("profile")
    )
    if model_name and resolve_model_name(model_name) != plan_model:
        raise ValueError("Smooth plan belongs to a different model.name")
    reader = TensorReader(manifest["model_path"], plan_model)
    expected = {}
    specs = offline_group_specs(
        reader, **(selection if selection is not None else manifest.get("selection", {}))
    )
    for spec in specs:
        _merge_operations(expected, _offline_operations(spec))
    if (
        manifest.get("scale_policy") != _scale_policy(specs)
        or manifest.get("fp8_scale_dtype") != "float32"
        or manifest["operations"] != expected
        or _plan_signature(manifest["groups"]) != _plan_signature(specs)
    ):
        raise ValueError(
            "plan differs from the required projection, transform or quantization format"
        )
    with safe_open(path.parent / manifest["scale_file"], framework="pt", device="cpu") as handle:
        scales = {key: handle.get_tensor(key).float() for key in handle.keys()}
    _validate_offline_plan(reader, expected, scales)
    _validate_clipping(reader, manifest["groups"])
    return manifest["operations"], scales, manifest


def build_plan(
    model_path,
    stats,
    selected_alpha,
    lower=1 / 12,
    upper=2,
    selection=None,
    model_name="",
    fitted=None,
    fit_metrics=None,
):
    """Build the shared conversion plan from selected scales and fitted matrices."""
    reader = TensorReader(model_path, model_name)
    stats = stats.get("stats", stats)
    operations, scales, groups = {}, {}, []
    for spec in offline_group_specs(reader, **(selection or {})):
        name, method = spec["name"], spec["method"]
        _merge_operations(operations, _offline_operations(spec))
        if method in ONLINE:
            scales[name] = fitted[name]
            group = dict(
                name=name,
                method=method,
                scale=name,
                targets=spec["targets"],
                qdq=spec["qdq"],
                kind=spec["kind"],
            )
            metrics = (fit_metrics or {}).get(name, {})
            for field in ("loss", "reconstruction", "members", "clipping"):
                if field in metrics:
                    group[field] = metrics[field]
            groups.append(group)
            continue
        alpha = float(selected_alpha[name])
        if method == "awq":
            requested = fitted[name]
        else:
            requested = power_of_two_smooth_scale(
                target_absmax(spec, stats),
                weight_input_absmax(reader, spec["targets"]),
                alpha,
                lower,
                upper,
            )
        scale_key = name + (".actual" if "norm" in spec else ".scale")
        if "norm" in spec:
            replacement, actual = norm_scale(reader.get(spec["norm"]), requested)
            scales[name + ".norm_replacement"] = replacement
            scales[scale_key] = actual
        else:
            scales[scale_key] = requested
        groups.append(
            dict(name=name, method=method, alpha=alpha, scale=scale_key, targets=spec["targets"])
        )
    _validate_offline_plan(reader, operations, scales)
    _validate_clipping(reader, groups)
    return (
        dict(
            model_path=str(reader.root),
            model_name=reader.model_name,
            scale_policy=_scale_policy(groups),
            fp8_scale_dtype="float32",
            objective=(
                "local_rtn_qdq_without_gptq_hessian"
                if any("qdq" in g for g in groups)
                else "local_fp8_rtn_qdq_without_gptq_hessian"
            ),
            scale_file="smooth_scales.safetensors",
            groups=groups,
            operations=operations,
            selection=selection or {},
        ),
        scales,
    )


def search_offline_scales(args, fitted=None):
    """Search Smooth/AWQ scales or fit matrices with each group's RTN quantizer."""
    from safetensors import safe_open

    alphas = sorted(set(float(x) for x in args.alphas))
    if not alphas or alphas[0] != 0 or any(not 0 <= x <= 1 for x in alphas):
        raise ValueError("alpha grid must include identity 0 and stay in [0,1]")
    if not 0 <= args.minimum_gain < 1:
        raise ValueError("minimum_gain must be in [0,1)")
    reader = TensorReader(args.model_path, getattr(args, "model_name", ""))
    raw = json.loads(Path(args.stats).read_text())
    stats = raw.get("stats", raw)
    errors, selected = {}, {}
    if fitted is None:
        fitted = {}
    with safe_open(args.samples, framework="pt", device="cpu") as sample_file:
        specs = offline_group_specs(reader, **smooth_selection(vars(args)))
        flat = dict(getattr(args, "flatquant", {}))
        mode = flat.pop("reconstruction", "linear")
        if mode not in ("linear", "block", "subblock"):
            raise ValueError("flatquant.reconstruction must be linear, block or subblock")
        block_tokens = flat.pop("block_tokens", 8)

        def record(spec, matrix, metrics):
            name, method = spec["name"], spec["method"]
            fitted[name] = matrix.detach().float().cpu().contiguous()
            errors[name] = dict(metrics, method=method, targets=spec["targets"])
            print(f"[{method}] {name} error={metrics['best']:.6g}", flush=True)

        if mode != "linear":
            flat.setdefault("learnable_clipping", True)
            for kind, members in block_groups(reader, specs, joint_mlp=mode == "block"):
                results = solve_block(
                    reader,
                    sample_file,
                    kind,
                    members,
                    args.device,
                    block_tokens=block_tokens,
                    minimum_gain=args.minimum_gain,
                    **flat,
                )
                for member, (matrix, metrics) in zip(members, results):
                    record(member, matrix, metrics)

        for spec in specs:
            name = spec["name"]
            if name in errors:
                continue
            inputs = [
                sample_file.get_tensor(source).to(args.device).float()
                for source in dict.fromkeys(map(input_name, spec["targets"]))
            ]
            method = spec["method"]
            if method in ONLINE:
                if any(not torch.equal(x, inputs[0]) for x in inputs[1:]):
                    raise ValueError(f"{name}: fused projections have inconsistent inputs")
                matrix, metrics = solve(
                    method,
                    inputs[0],
                    reader.reconstruction_weight(spec).to(args.device),
                    **spec["qdq"],
                    **(flat if method == "flatquant" else getattr(args, method, {})),
                )
                if method == "flatquant" and mode != "linear":
                    metrics["reconstruction"] = "linear"
                record(spec, matrix, metrics)
                continue
            act = target_absmax(spec, stats, args.device)
            if any(x.ndim != 2 or not x.numel() or x.shape[1:] != act.shape for x in inputs):
                raise ValueError(f"{name}: activation sample/statistic shape mismatch")
            weights = {k: reader.get(k).to(args.device) for k in spec["consumers"]}
            targets = [weights[k] for k in spec["targets"]]
            if method == "awq":
                act = channel_importance(inputs)
                maximum = None
            else:
                maximum = torch.stack([w.float().abs().amax(0) for w in targets]).amax(0)
            norm = reader.get(spec["norm"]).to(args.device) if "norm" in spec else None
            baseline = consumer_error(inputs, targets, torch.ones_like(act), args.device)
            if not math.isfinite(baseline):
                raise ValueError(f"{name}: nonfinite baseline error")
            best_error, best_alpha, best_scale = baseline, 0.0, torch.ones_like(act)
            cache, candidates = {}, {}
            for alpha in alphas:
                if method == "awq":
                    scale = awq_scale(act, alpha, args.smooth_min, args.smooth_max)
                else:
                    scale = power_of_two_smooth_scale(
                        act, maximum, alpha, args.smooth_min, args.smooth_max
                    )
                actual = norm_scale(norm, scale)[1] if norm is not None else scale
                key = actual.cpu().numpy().tobytes()
                if key not in cache:
                    cache[key] = consumer_error(inputs, targets, actual, args.device)
                error = cache[key]
                if not math.isfinite(error):
                    raise ValueError(f"{name}: nonfinite candidate error")
                candidates[str(alpha)] = error
                if error < best_error and error < baseline * (1 - args.minimum_gain):
                    best_error, best_alpha, best_scale = error, alpha, scale
            eq = max(
                bf16_equivalence_error(x, list(weights.values()), best_scale, norm) for x in inputs
            )
            producer_error = 0.0
            if "producer" in spec:
                selector = spec.get("selector")
                producer_error = producer_equivalence_error(
                    sample_file.get_tensor(input_name(spec["producer"])).to(args.device),
                    reader.get(spec["producer"]),
                    best_scale,
                    (
                        tuple(selector[k] for k in ("heads", "head_width", "offset", "length"))
                        if selector
                        else None
                    ),
                )
            if (
                not math.isfinite(eq)
                or not math.isfinite(producer_error)
                or max(eq, producer_error) > 1e-6
            ):
                raise RuntimeError(f"{name}: non-exact BF16 compensation {eq}, {producer_error}")
            selected[name] = best_alpha
            if method == "awq":
                fitted[name] = best_scale.cpu()
            errors[name] = dict(
                method=method,
                baseline=baseline,
                smooth=best_error,
                candidates=candidates,
                compensation=max(eq, producer_error),
                targets=spec["targets"],
            )
            print(f"[{method}] {name} alpha={best_alpha} error={best_error:.6g}", flush=True)
            del weights, targets, maximum, inputs
    learned = any(entry["method"] in ONLINE for entry in errors.values())
    report = dict(
        selected_alpha=selected,
        errors=errors,
        objective=(
            "local_rtn_qdq_without_gptq_hessian"
            if learned
            else "local_fp8_rtn_qdq_without_gptq_hessian"
        ),
        fp8_scale_dtype="float32",
        activation_quantization="per_group" if learned else "dynamic_per_token_group_128_fp8_e4m3",
    )
    save_alpha_search_results(report, args.output)
    return report


def search_offline_plan(config):
    """Fit a plan from <run_root>/smooth/{stats.json,samples.safetensors} and return its path."""
    from safetensors.torch import save_file

    root = Path(config["run_root"]) / "smooth"
    args = SimpleNamespace(**config)
    args.stats = root / "stats.json"
    args.samples = root / "samples.safetensors"
    args.output = root / "search.json"
    fitted = {}
    report = search_offline_scales(args, fitted=fitted)
    plan, scales = build_plan(
        args.model_path,
        json.loads(args.stats.read_text())["stats"],
        report["selected_alpha"],
        args.smooth_min,
        args.smooth_max,
        selection=smooth_selection(config),
        model_name=args.model_name,
        fitted=fitted,
        fit_metrics=report["errors"],
    )
    plan_dir = root / "plan"
    plan_dir.mkdir(parents=True, exist_ok=True)
    save_file(scales, str(plan_dir / plan["scale_file"]))
    path = plan_dir / "smooth_plan.json"
    save_smooth_stats(plan, path)
    print(f"[smooth] plan: {path}", flush=True)
    return str(path)
