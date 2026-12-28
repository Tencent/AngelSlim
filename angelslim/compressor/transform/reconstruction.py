# SPDX-License-Identifier: Apache-2.0
"""Output NMSE reconstruction for OstQuant and FlatQuant."""
import math
from functools import partial

import torch

from .linear_transforms import ONLINE, clip_groups, right_blocks


def bounded(value, radius):
    """Bound the Frobenius norm of each block independently."""
    value = value.tanh()
    norm = torch.linalg.vector_norm(value, dim=(-2, -1), keepdim=True)
    return value / (norm / radius).clamp_min(1)


class ScaledTransform(torch.nn.Module):
    """Shared diagonal factor D in M = D @ R, with scales in [1/2, 2]."""

    def __init__(self, count, size, device):
        super().__init__()
        self.log_scale = torch.nn.Parameter(
            torch.zeros(count, size, device=device, dtype=torch.float32)
        )

    def matrix_parameter(self, size):
        return torch.nn.Parameter(self.log_scale.new_zeros(self.log_scale.size(0), size, size))

    def scaled_pair(self, mix, dual):
        """Given R and R^-T, return M and M^-T."""
        scale = (math.log(2) * self.log_scale.tanh()).exp().unsqueeze(-1)
        return scale * mix, dual / scale


class OstQuant(ScaledTransform):
    def __init__(self, count, size, device):
        super().__init__(count, size, device)
        self.rotation = self.matrix_parameter(size)

    def forward(self):
        raw = bounded(self.rotation, 1.0)
        skew = raw - raw.mT
        identity = torch.eye(raw.size(-1), device=raw.device, dtype=raw.dtype)
        # Cayley: sigma_min(I + skew) >= 1, R^-T = R.
        mix = torch.linalg.solve(identity + skew, identity - skew)
        return self.scaled_pair(mix, mix)


def _kron(a, b):
    return torch.einsum("bij,bkl->bikjl", a, b).flatten(3, 4).flatten(1, 2)


def _factor(raw):
    # ||delta||_2 <= ||delta||_F <= 1/4 keeps singular values in [0.75, 1.25].
    return torch.eye(raw.size(-1), device=raw.device, dtype=raw.dtype) + bounded(raw, 0.25)


class FlatQuant(ScaledTransform):
    def __init__(self, count, size, device):
        super().__init__(count, size, device)
        left = math.isqrt(size)
        while size % left:
            left -= 1
        self.left = self.matrix_parameter(left)
        self.right = self.matrix_parameter(size // left)

    def forward(self):
        a, b = _factor(self.left), _factor(self.right)
        # Invert only the small factors (8 and 16 for a block of 128).
        dual = _kron(torch.linalg.inv(a).mT, torch.linalg.inv(b).mT)
        return self.scaled_pair(_kron(a, b), dual)


def group_sizes(width, format_name, group_size=128, **_):
    # Use TP-local groups even for INT4's token-wise FP8 activation quantizer.
    size = {"mxfp8": 32, "fp8_block": 128, "int4_group": group_size}[format_name]
    size = math.gcd(size, width)
    return dict(activation_group=size, weight_group=size)


class LearnableClipping(torch.nn.Module):
    """One sigmoid ratio per projection and operand; amax is dynamic per group."""

    def __init__(self, device, *, weight=True, activation=True, init_ratio=0.99):
        super().__init__()
        if type(weight) is not bool or type(activation) is not bool:
            raise ValueError("weight and activation clipping switches must be booleans")
        if not 0 < init_ratio < 1:
            raise ValueError("clipping init_ratio must be in (0, 1)")
        initial = math.log(init_ratio / (1 - init_ratio))
        for name, enabled in (("weight", weight), ("activation", activation)):
            if enabled:
                self.register_parameter(
                    name,
                    torch.nn.Parameter(torch.tensor(initial, dtype=torch.float32, device=device)),
                )

    def forward(self):
        ratios = dict(activation=1.0, weight=1.0)
        ratios.update({name: param.sigmoid() for name, param in self.named_parameters()})
        return ratios


def _mxfp8(value):
    from ..quant.ckpt_convert.formats import MXFP8

    fmt = MXFP8()
    codes, exponents = fmt.rtn(value)
    scales = torch.exp2(exponents.float() - 127)
    # RTN pads a partial last group but trims the codes back to the input width.
    return codes.float() * scales.repeat_interleave(fmt.group, dim=-1)[:, : value.size(1)]


def _int4_weight(weight, group_size):
    from ..quant.ckpt_convert.formats.int4 import QMAX, QMIN, INT4Group

    # Match INT4Group.rtn's BF16 scales without packing/unpacking int32 words.
    blocks = weight.reshape(weight.size(0), -1, group_size)
    scales = INT4Group._scale(blocks).float().unsqueeze(-1)
    codes = (blocks / scales).round().clamp(QMIN, QMAX)
    return (codes * scales).reshape_as(weight)


def reconstruction_qdq(format_name, group_size, act, width):
    from .smooth.core.tensor_math import fp8_block_qdq_weight, fp8_group_qdq_act

    if format_name == "int4_group":
        if act != "fp8":
            raise ValueError("int4_group reconstruction requires act='fp8'")
        if type(group_size) is not int or group_size <= 0 or width % group_size:
            raise ValueError("int4_group group_size must be a positive divisor of K")
        # W4A8 activations share one dynamic scale across the entire token.
        return (
            partial(fp8_group_qdq_act, group_size=width),
            partial(_int4_weight, group_size=group_size),
            "int4_group_fp8",
        )
    if act is not None:
        raise ValueError("act is only configurable for int4_group reconstruction")
    if format_name == "fp8_block":
        return fp8_group_qdq_act, fp8_block_qdq_weight, "fp8"
    if format_name == "mxfp8":
        return _mxfp8, _mxfp8, "mxfp8"
    raise ValueError(f"unsupported reconstruction format: {format_name}")


def _sample(x, w):
    # Slice before casting. Never merge rows from different FP8 tiles.
    if x.size(0) > 128:
        indices = torch.arange(128, device=x.device) * (x.size(0) - 1) // 127
        x = x.index_select(0, indices)
    if w.size(0) > 512:
        last = (w.size(0) - 1) // 128
        starts = [128 * (i * last // 3) for i in range(4)]
        w = torch.cat([w[start : start + 128] for start in starts])
    # Calibration may have created inference tensors; autograd needs normal copies.
    return x.to(torch.float32, copy=True), w.to(torch.float32, copy=True)


def _fake_quant(value, qdq):
    # Format-specific RTN forward, identity straight-through derivative.
    return qdq(value.detach()) + (value - value.detach())


class Projection(torch.nn.Module):
    """One trainable input basis, shared across fused consumers or routed experts."""

    def __init__(self, method, width, device, block_size, qdq, learnable_clipping):
        super().__init__()
        if type(block_size) is not int or block_size <= 0 or width % block_size:
            raise ValueError("block_size must be a positive divisor of K")
        self.qx, self.qw, self.metric = reconstruction_qdq(width=width, **qdq)
        self.groups = group_sizes(width, **qdq)
        cls = OstQuant if method == "ostquant" else FlatQuant
        self.transform = cls(width // block_size, block_size, device)
        self.clip = None
        if learnable_clipping is not None and learnable_clipping is not False:
            if method != "flatquant":
                raise ValueError("learnable_clipping requires flatquant")
            options = {} if learnable_clipping is True else learnable_clipping
            self.clip = LearnableClipping(device, **options)

    def forward(self):
        matrix, dual = self.transform()
        ratios = self.clip() if self.clip is not None else {}
        return matrix, dual, ratios

    def linear(self, matrix, dual, ratios, *, bf16=False):
        def apply(x, w):
            xt, wt = right_blocks(x, matrix), right_blocks(w, dual)
            if ratios:
                xt = clip_groups(xt, ratios["activation"], self.groups["activation_group"])
                wt = clip_groups(wt, ratios["weight"], self.groups["weight_group"])
            if bf16:
                # Export and online compensation both round to BF16 before QDQ.
                xt, wt = xt.bfloat16().float(), wt.bfloat16().float()
                return (self.qx(xt).bfloat16() @ self.qw(wt).bfloat16().T).float()
            return _fake_quant(xt, self.qx) @ _fake_quant(wt, self.qw).T

        return apply


def _objective(projections, replay, *, bf16=False):
    with torch.no_grad():
        reference = replay(*([torch.nn.functional.linear] * len(projections)))
        energy = reference.square().mean().clamp_min(1e-30)
        if not torch.isfinite(energy):
            raise ValueError("nonfinite calibration output or energy")

    def error(states):
        output = replay(*(p.linear(*state, bf16=bf16) for p, state in zip(projections, states)))
        return (output - reference).square().mean() / energy

    return error


def fit_nmse(projections, replay, *, steps, lr, loss="nmse", validation=None, minimum_gain=0.0):
    """Optimize one output objective, selecting or reverting all operands together."""
    if loss != "nmse":
        raise ValueError("only output NMSE is supported (loss: nmse)")
    if type(steps) is not int or steps < 0 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("expected nonnegative steps and finite positive lr")
    error = _objective(projections, replay)
    with torch.no_grad():
        # Both transforms initialize to identity. No clipping on the baseline or fallback.
        identity = [(m, dual, {}) for m, dual, _ in (p() for p in projections)]
        baseline = error(identity).item()
        if not math.isfinite(baseline):
            raise ValueError("nonfinite identity quantization error")
    best, best_error, best_step = identity, baseline, 0
    params = list(torch.nn.ModuleList(projections).parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    for step in range(steps + 1):
        if baseline == 0 or steps == 0:
            break
        if step and not torch.stack([p.isfinite().all() for p in params]).all():
            break
        states = [p() for p in projections]
        objective = error(states)
        score = objective.detach().item()
        if step and score < best_error:
            best = [
                (
                    m.detach(),
                    None,
                    {k: float(v.detach()) if torch.is_tensor(v) else v for k, v in ratios.items()},
                )
                for m, _, ratios in states
            ]
            best_error, best_step = score, step
        if step == steps or not math.isfinite(score) or score == 0:
            break
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()

    if best_step:
        # Inverse rounding at quantization boundaries can change the selected score.
        with torch.no_grad():
            best = [(m, torch.linalg.inv(m).mT, ratios) for m, _, ratios in best]
            best_error = error(best).item()
        if not math.isfinite(best_error) or best_error >= baseline:
            best, best_error, best_step = identity, baseline, 0
    report = {}
    if best_step and validation is not None:
        # Load held-out experts only once, after selecting a candidate on the fit rows.
        with torch.no_grad():
            held_out, tokens = validation()
            evaluate = _objective(projections, held_out, bf16=True)
            base, candidate = evaluate(identity).item(), evaluate(best).item()
        report["validation"] = dict(
            tokens=tokens,
            baseline=base if math.isfinite(base) else None,
            candidate=candidate if math.isfinite(candidate) else None,
            train_step=best_step,
            train_error=best_error,
        )
        if (
            not math.isfinite(base)
            or not math.isfinite(candidate)
            or candidate >= base * (1 - minimum_gain)
        ):
            report["fallback"] = "insufficient_validation_gain"
            best, best_error, best_step = identity, baseline, 0
    report.update(
        loss="nmse",
        baseline=baseline,
        best=best_error,
        best_step=best_step,
        improved=best_step > 0,
    )
    results = []
    for p, (matrix, _, ratios) in zip(projections, best):
        metrics = report.copy()
        if p.clip is not None:
            metrics["clipping"] = dict(p.groups, activation=1.0, weight=1.0)
            metrics["clipping"].update(ratios)
        results.append((matrix.contiguous(), metrics))
    return results


@torch.inference_mode(False)
@torch.enable_grad()
def solve(
    method,
    x,
    w,
    *,
    block_size=128,
    steps=20,
    lr=0.01,
    format_name="fp8_block",
    group_size=128,
    act=None,
    learnable_clipping=None,
    loss="nmse",
):
    """Fit X @ M, W @ M^-T on sampled RTN outputs, retaining identity unless improved."""
    if method not in ONLINE:
        raise ValueError("expected ostquant or flatquant")
    if (
        x.ndim != 2
        or w.ndim != 2
        or not x.numel()
        or not w.numel()
        or x.size(1) != w.size(1)
        or x.device != w.device
    ):
        raise ValueError("expected nonempty (tokens, K), (N, K) on the same device")
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, w = _sample(x.detach(), w.detach())
        qdq = dict(format_name=format_name, group_size=group_size, act=act)
        projection = Projection(method, x.size(1), x.device, block_size, qdq, learnable_clipping)
        ((best, report),) = fit_nmse(
            [projection], lambda linear: linear(x, w), steps=steps, lr=lr, loss=loss
        )
    return best, {
        **report,
        "method": method,
        "metric": f"{projection.metric}_rtn_relative_output_sse",
        "tokens": x.size(0),
        "weight_rows": w.size(0),
        "selected": method if report["improved"] else "identity",
    }
