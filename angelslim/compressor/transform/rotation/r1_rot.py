# SPDX-License-Identifier: Apache-2.0
"""Offline blockwise residual rotation."""

import torch
from safetensors import safe_open

from .hadamard_utils import is_pow2, matmul_hadU

_CHUNK_ELEMENTS = 8 * 1024 * 1024


def make_r1(spec, groups):
    """A selected group enables one change of basis for the entire residual stream."""
    requested = {g.name for g in groups if g.transform == "r1_rot"}
    if not requested:
        if spec.disable_mtp:
            raise ValueError("disable_mtp requires r1_rot")
        return None
    if spec.smooth_plan or any(g.transform not in (None, "r1_rot") for g in groups):
        raise ValueError("r1_rot cannot be combined with Smooth or another transform")

    from ....models import R1_MODELS
    from ...quant.ckpt_convert.convert import Router

    planner = R1_MODELS.get((spec.model_name or "").lower())
    if planner is None:
        raise ValueError(f"r1_rot is not supported for model.name={spec.model_name!r}")
    plan = planner(
        spec.model_path, spec.mtp_file, block_size=spec.r1_block_size, disable_mtp=spec.disable_mtp
    )
    router = Router(groups, spec.ignore)
    matched = {g.name for name in plan.trunk_modules if (g := router.route(name)) is not None}
    missing = requested - matched
    if missing:
        raise ValueError(f"Each r1_rot group must match a trunk module: {sorted(missing)}")
    return plan


def hadamard_blocks(width, size):
    """Return an expanded view of the normalized diagonal blocks on CPU."""
    if type(size) is not int or size < 2 or not is_pow2(size) or width <= 0 or width % size:
        raise ValueError(f"R1 block_size must be a power of two >= 2 dividing {width}, got {size}")
    block = matmul_hadU(torch.eye(size, dtype=torch.float32, device="cpu"))
    return block.expand(width // size, -1, -1)


@torch.no_grad()
def rotate_weight(tensor, block, device, *, left=False, right=False, scale=None):
    """Fold the input scale, then apply R.T @ W and/or W @ R without modifying the source."""
    if tensor.ndim == 1:
        rows, cols = tensor.numel(), 1
    elif tensor.ndim == 4 and tensor.shape[2:] == (1, 1):
        rows, cols = tensor.shape[:2]
    elif tensor.ndim in (2, 3):
        rows, cols = tensor.shape[-2:]
    else:
        raise ValueError(f"Unsupported R1 weight shape: {tuple(tensor.shape)}")
    if block.ndim != 2 or not block.numel() or block.shape[0] != block.shape[1]:
        raise ValueError("R1 requires a nonempty square block")
    b = block.shape[0]
    # A left block must never straddle two experts.
    if (left and rows % b) or (right and cols % b):
        raise ValueError(f"R1 block {b} does not divide the rotated axis of {tensor.shape}")
    block = block.to(device=device, dtype=torch.float32)
    if scale is not None:
        if scale.shape != (cols,):
            raise ValueError(f"Expected R1 input scale of width {cols}")
        scale = scale.to(device=device, dtype=torch.float32)
    align = b if left else 1
    chunk = max(1, _CHUNK_ELEMENTS // (cols * align)) * align
    result = torch.empty_like(tensor, memory_format=torch.contiguous_format)
    src, dst = tensor.reshape(-1, cols), result.view(-1, cols)
    for i in range(0, src.size(0), chunk):
        x = src[i : i + chunk].to(device=device, dtype=torch.float32)
        if scale is not None:
            # Match a separately folded checkpoint's rounding.
            x = (x * scale).to(tensor.dtype).float()
        if right:
            x = (x.reshape(-1, b) @ block).view_as(x)
        if left:
            x = (block.T @ x.reshape(-1, b, cols)).view_as(x)
        dst[i : i + chunk].copy_(x.to(tensor.dtype))
    return result


class R1Plan:
    """Plan residual edges from tensor headers, retaining only RMSNorm scales."""

    def __init__(self, hidden_size, block_size):
        self.hidden_size = hidden_size
        self._block = hadamard_blocks(hidden_size, block_size)[0]
        self.block_size = block_size
        self._shapes, self._norms, self._inputs = {}, {}, {}
        self._outputs, self._ones, self.trunk_modules = set(), set(), set()

    def _name(self, key):
        return key.removesuffix(".weight")

    def _load_headers(self, shards, norm_suffixes):
        for path, keys in shards.items():
            with safe_open(path, framework="pt", device="cpu") as f:
                present = set(f.keys())
                for key in keys:
                    name = self._name(key)
                    if key not in present:
                        raise ValueError(f"Missing indexed tensor: {key}")
                    if name in self._shapes:
                        raise ValueError(f"Duplicate R1 name: {name}")
                    meta = f.get_slice(key)
                    shape = self._shapes[name] = tuple(meta.get_shape())
                    if name.startswith("vit.") and not name.startswith("vit.perceive."):
                        continue
                    if meta.get_dtype() not in ("BF16", "F16", "F32"):
                        raise ValueError(f"R1 requires floating source weights: {key}")
                    if name.startswith("model.layers.") and len(shape) >= 2:
                        self.trunk_modules.add(key.removesuffix(".weight"))
                    if name == "model.norm" or key.endswith(norm_suffixes):
                        self._expect(name, (self.hidden_size,))
                        self._norms[name] = f.get_tensor(key).float().clone()

    def _expect(self, name, shape):
        actual = self._shapes.get(name)
        if actual is None:
            raise ValueError(f"Missing R1 target: {name}")
        if len(actual) != len(shape) or any(
            a <= 0 or (b is not None and a != b) for a, b in zip(actual, shape)
        ):
            raise ValueError(f"{name}: expected shape {shape}, got {actual}")
        return actual

    def _norm(self, name, fold=True):
        if name not in self._norms:
            raise ValueError(f"Missing R1 norm weight: {name}.weight")
        scale = self._norms[name]
        if not torch.isfinite(scale).all():
            raise ValueError(f"Non-finite R1 norm: {name}")
        if fold:
            self._ones.add(name)
        return scale

    def _input(self, name, scale, shape=None):
        actual = self._expect(name, shape or (None, self.hidden_size))
        self._inputs[name] = scale
        return actual

    def _output(self, name, shape=None):
        actual = self._expect(name, shape or (self.hidden_size, None))
        self._outputs.add(name)
        return actual

    def _mlp(self, prefix, scale, width=None):
        h = self.hidden_size
        width, _ = self._input(prefix + "gate_proj", scale, (width, h))
        self._input(prefix + "up_proj", scale, (width, h))
        self._output(prefix + "down_proj", (h, width))
        return width

    def _experts(self, mlp, scale, count, width):
        h = self.hidden_size
        count, _ = self._input(mlp + "gate", scale, (count, h))
        experts = mlp + "experts."
        if experts + "0.gate_proj" in self._shapes:
            for i in range(count):
                width = self._mlp(f"{experts}{i}.", scale, width)
        else:
            _, _, width = self._output(experts + "down_proj", (count, h, width))
            self._input(experts + "gate_up_proj", scale, (count, 2 * width, h))

    @property
    def input_modules(self):
        return frozenset(self._inputs)

    def input_transform(self, key):
        """Return (CPU scale, block size) for X' = (X / scale) @ R, or None."""
        name = self._name(key)
        if name not in self._inputs:
            return None
        scale = self._inputs[name]
        if scale is None:
            scale = torch.ones(self._shapes[name][-1], dtype=torch.float32, device="cpu")
        return scale, self.block_size

    def apply(self, key, tensor, device):
        """Fold one source tensor, preserving its device and dtype."""
        name = self._name(key)
        right = name in self._inputs or name == "model.embed_tokens"
        left = name in self._outputs
        if not (right or left or name in self._ones):
            return tensor
        if tensor.shape != self._shapes[name]:
            raise ValueError(f"{key}: unexpected shape {tuple(tensor.shape)}")
        if name in self._ones:
            return torch.ones_like(tensor)
        return rotate_weight(
            tensor, self._block, device, left=left, right=right, scale=self._inputs.get(name)
        )
