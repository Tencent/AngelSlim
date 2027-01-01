# SPDX-License-Identifier: Apache-2.0
"""Block matrix operations and online compensation for OstQuant/FlatQuant.

Matrices act on row vectors: x' = x P, W' = W P^{-T}, H' = P^T H P.
The activation half cannot cross the elementwise MLA gate or a residual branch.
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ONLINE = ("ostquant", "flatquant")
SIDECAR = "angelslim/linear_transforms.safetensors"
_CLIPPING = "activation_clipping"


def right_blocks(x, blocks):
    """Right-multiply by a block diagonal matrix without materializing it."""
    n, b, _ = blocks.shape
    if x.shape[-1] != n * b:
        raise ValueError(f"input width {x.shape[-1]} does not match {n} blocks of {b}")
    rows = x.reshape(-1, n, b).transpose(0, 1)
    return torch.bmm(rows, blocks).transpose(0, 1).reshape_as(x)


def validate_blocks(blocks, width):
    if blocks.ndim != 3 or not blocks.numel() or not torch.isfinite(blocks).all():
        raise ValueError("expected finite nonempty linear transform blocks")
    n, b, k = blocks.shape
    if b != k or n * b != width:
        raise ValueError(f"invalid linear transform shape {blocks.shape} for input {width}")


def validate_clipping(matrices, clipping):
    """Sidecar metadata is sparse and keyed by logical target, just like the matrices."""
    if not isinstance(clipping, dict) or clipping.keys() - matrices.keys():
        raise ValueError("invalid activation clipping targets")
    for name, spec in clipping.items():
        if not isinstance(spec, dict) or set(spec) != {"ratio", "group_size"}:
            raise ValueError(f"{name}: invalid activation clipping configuration")
        ratio, size = spec["ratio"], spec["group_size"]
        if type(ratio) not in (float, int) or not 0 < ratio <= 1:
            raise ValueError(f"{name}: activation clipping ratio must be in (0, 1]")
        blocks = matrices[name]
        if (
            type(size) is not int
            or size <= 0
            or blocks.ndim != 3
            or blocks.size(0) * blocks.size(1) % size
        ):
            raise ValueError(f"{name}: activation clipping group must divide the input width")
    return {name: spec for name, spec in clipping.items() if spec["ratio"] < 1}


def partition_blocks(name, blocks, local, rank, clipping):
    """Shard only at boundaries common to both the matrix and activation groups."""
    width = blocks.size(0) * blocks.size(1)
    if local <= 0 or width % local or not 0 <= rank < width // local:
        raise ValueError(f"{name}: invalid TP split or rank")
    if local % blocks.size(1):
        raise ValueError(f"{name}: TP split cuts through a transform block")
    if clipping and local % clipping["group_size"]:
        raise ValueError(f"{name}: TP split cuts through an activation clipping group")
    count = local // blocks.size(1)
    return blocks.narrow(0, rank * count, count)


def transform_input(x, blocks, clipping):
    value = right_blocks(x.float(), blocks)
    if clipping:
        value = clip_groups(value, **clipping)
    return value.to(x.dtype)


def clip_groups(value, ratio, group_size):
    """Symmetric per-row, per-input-group clipping before QDQ or the runtime cast."""
    if not isinstance(ratio, torch.Tensor) and ratio == 1.0:
        return value
    if type(group_size) is not int or group_size <= 0 or value.size(-1) % group_size:
        raise ValueError("clipping group must be a positive divisor of the input width")
    groups = value.unflatten(-1, (-1, group_size))
    # Keep the threshold's gradient path independent of the (detached) RTN kernel.
    limit = groups.detach().abs().amax(-1, keepdim=True) * ratio
    return groups.clamp(-limit, limit).reshape_as(value)


def export_online(spec, config):
    from .smooth.core.stats_search import load_smooth_plan
    from .smooth.struct import input_name, learned_layout

    selection = dict(
        modules=spec.smooth_modules,
        config_groups=spec.config_groups,
        algorithm=spec.algorithm,
        gptq=spec.gptq,
        ignore=spec.ignore,
    )
    ops, scales, manifest = load_smooth_plan(spec.smooth_plan, selection, spec.model_name)
    if Path(manifest["model_path"]).resolve() != Path(spec.model_path).resolve():
        raise ValueError("linear transform plan belongs to another checkpoint")
    matrices, clipping = {}, {}
    by_scale = {g["name"]: g["clipping"] for g in manifest["groups"] if "clipping" in g}
    for key, entries in ops.items():
        for op in entries:
            if op["op"] == "inverse_transpose":
                # Separate gate/up checkpoint keys may share a single calibrated basis.
                name = input_name(key)
                if name in matrices:
                    continue
                matrix = scales[op["scale"]].contiguous()
                matrices[name] = matrix if op["scale"] == name else matrix.clone()
                if op["scale"] in by_scale:
                    spec_clip = by_scale[op["scale"]]
                    if not isinstance(spec_clip, dict):
                        raise ValueError(f"{name}: invalid activation clipping configuration")
                    clipping[name] = {
                        "ratio": spec_clip.get("activation"),
                        "group_size": spec_clip.get("activation_group"),
                    }
    if not matrices:
        raise ValueError("no activation transforms found for learned Linear groups")
    clipping = validate_clipping(matrices, clipping)
    metadata = {_CLIPPING: json.dumps(clipping, sort_keys=True)} if clipping else None
    path = Path(spec.save_path) / SIDECAR
    path.parent.mkdir(exist_ok=True)
    save_file(matrices, str(path), metadata=metadata)
    # Fail closed: a stock loader must not run only the inverse half of the pair.
    config["angelslim_linear_transforms"] = {
        "file": SIDECAR,
        "model_name": manifest["model_name"],
        "targets": sorted(matrices),
        "architectures": config["architectures"],
    }
    config["architectures"] = [learned_layout(manifest["model_name"]).architecture]
    print(f"WARNING: {path} requires the AngelSlim activation hooks; not a stock vLLM model")


def install_online(model, *, checkpoint, targets, model_name):
    """Install one transform per physical boundary, counting logical checkpoint targets."""
    from .smooth.struct import get_hook_sources, learned_layout

    with safe_open(Path(checkpoint) / SIDECAR, framework="pt", device="cpu") as handle:
        matrices = {key: handle.get_tensor(key) for key in handle.keys()}
        metadata = handle.metadata() or {}
    if set(targets) != set(matrices) or len(targets) != len(matrices):
        raise ValueError("activation sidecar and checkpoint targets disagree")
    clipping = validate_clipping(matrices, json.loads(metadata.get(_CLIPPING, "{}")))
    layout = learned_layout(model_name)
    moe = {k: m for k, m in matrices.items() if layout.describe(k)[0] == "moe"}
    modules, sources = get_hook_sources(model_name, model, None, set(matrices) - moe.keys())
    hooks = {}
    for name, (source, output, mode) in sources.items():
        _, fused = layout.describe(name)
        if output or source not in (name, fused):
            raise ValueError(f"{name} needs a callable Linear input boundary, got {source}")
        if source != name:
            siblings = layout.fused_members(source)
            if not siblings.issubset(matrices) or any(
                not torch.equal(matrices[name], matrices[k])
                or clipping.get(name) != clipping.get(k)
                for k in siblings
            ):
                raise ValueError(
                    f"{source} requires one shared transform and clipping for fused projections"
                )
            if source in hooks:
                continue
        layer = modules[source]
        if hasattr(layer, "_angelslim_transform"):
            raise RuntimeError(f"{name} already has an activation transform")
        blocks = matrices[name]
        clip = clipping.get(name)
        width = getattr(layer, "input_size", getattr(layer, "in_features", None))
        validate_blocks(blocks, width)
        if mode == "concat":
            local = layer.input_size_per_partition
            rank = getattr(layer, "tp_rank", None)
            if rank is None:
                from vllm.distributed import get_tensor_model_parallel_rank

                rank = get_tensor_model_parallel_rank()
            blocks = partition_blocks(name, blocks, local, rank, clip)
        device = next(layer.parameters()).device
        hooks[source] = (layer, blocks.to(device), clip)

    def transform(layer, args, kwargs):
        key = "x" if "x" in kwargs else "hidden_states"
        x = args[0] if args else kwargs[key]
        value = transform_input(x, layer._angelslim_transform, layer._angelslim_clipping)
        if args:
            return (value, *args[1:]), kwargs
        return args, {**kwargs, key: value}

    if moe:
        from .moe_transforms import install_moe

        moe_clipping = {name: clipping[name] for name in moe.keys() & clipping.keys()}
        if install_moe(model, moe, clipping=moe_clipping) != len(moe):
            raise RuntimeError("incomplete MoE transform coverage")
    for layer, matrix, clip in hooks.values():
        layer.register_buffer("_angelslim_transform", matrix, persistent=False)
        layer._angelslim_clipping = clip
        layer.register_forward_pre_hook(transform, with_kwargs=True)
    return len(sources) + len(moe)
