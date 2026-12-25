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

"""All-in-one DeepSpeed ZeRO-3 helpers for AngelSlim QAT.

This module concentrates everything ZeRO-3-specific so that the rest of the
codebase touches only a few thin call-sites:

  * ZeRO-3 detection / parameter gathering helpers.
  * Empty model construction under ``deepspeed.zero.Init`` plus a generic
    "linearize fused MoE experts" pass that builds *empty* per-expert
    ``nn.Linear`` modules (no copy from the old fused tensor required —
    weights are filled later from the safetensors checkpoint).
  * Streaming weight loader: walks the safetensors shards once, on rank 0
    only, and broadcasts each tensor into the (possibly sharded) target
    parameter via ``GatheredParameters(modifier_rank=0)``. Handles fused
    MoE keys (``...experts.gate_up_proj``, ``...experts.down_proj``) by
    slicing per expert into the linearized targets.
  * Streaming scale loader for QAT warm-start: reads ``*.weight_scale``,
    ``*.input_scale``, ``*.k_cache.scale``, ``*.v_cache.scale`` keys from a
    PTQ "real" checkpoint and writes them into the freshly-created
    ``QuantLinear`` quantizer parameters.
  * Saving: gather a sharded model into a rank-0 CPU state_dict and call
    the model-specific save_func by patching ``state_dict``.
  * Optimizer-side patches needed because QAT scale parameters are tied
    across multiple modules in a layer.

By design, **nothing in this file mutates the model when ZeRO-3 is not
enabled** (each helper is a no-op or behaves identically to the
non-distributed path). Importing this module is therefore safe in any
configuration.
"""

from __future__ import annotations

import gc
import glob
import json
import math
import os
from contextlib import contextmanager, nullcontext
from typing import Optional

import torch
import torch.nn as nn

from .lazy_imports import deepspeed
from .utils import find_parent_layer_and_sub_name, print_info

ZERO3_PARAM_ATTRS = ("ds_id", "ds_status", "ds_numel", "ds_tensor")


# ---------------------------------------------------------------------------
# Basic detection / context helpers
# ---------------------------------------------------------------------------


def is_deepspeed_zero3_enabled() -> bool:
    """True iff HuggingFace's ``HfTrainerDeepSpeedConfig`` is registered with
    ZeRO stage 3. Returns False if ``transformers``/``deepspeed`` is not
    importable."""
    try:
        from transformers.integrations.deepspeed import (
            is_deepspeed_zero3_enabled as _hf,
        )

        return bool(_hf())
    except Exception:  # noqa: BLE001
        return False


def is_zero3_param(x) -> bool:
    """True iff ``x`` is a ZeRO-3 sharded parameter (``deepspeed.zero.Init``
    has injected its bookkeeping attributes)."""
    if not isinstance(x, torch.nn.Parameter):
        return False
    return any(hasattr(x, attr) for attr in ZERO3_PARAM_ATTRS)


@contextmanager
def gathered_param_if_zero3(x, modifier_rank: Optional[int] = None):
    """All-gather a ZeRO-3 shard for the lifetime of the block.

    Pure no-op (yields ``x`` unchanged) when ``x`` is not a ZeRO-3 shard, so
    callers can always wrap their critical sections without branching.
    """
    if is_zero3_param(x):
        ctx = deepspeed.zero.GatheredParameters([x], modifier_rank=modifier_rank)
    else:
        ctx = nullcontext()
    with ctx:
        yield x


@contextmanager
def gathered_params_if_zero3(params, modifier_rank: Optional[int] = None):
    """Batched variant of :func:`gathered_param_if_zero3`."""
    params = [p for p in params if p is not None]
    z3 = [p for p in params if is_zero3_param(p)]
    if z3:
        ctx = deepspeed.zero.GatheredParameters(z3, modifier_rank=modifier_rank)
    else:
        ctx = nullcontext()
    with ctx:
        yield params


def model_has_zero3_params(model) -> bool:
    return any(is_zero3_param(p) for p in model.parameters())


def _dist_active() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def _rank() -> int:
    if _dist_active():
        return torch.distributed.get_rank()
    return 0


def _collective_device(fallback: Optional[torch.device] = None) -> torch.device:
    """Return a tensor device compatible with the active process group backend."""
    if _dist_active():
        try:
            backend = str(torch.distributed.get_backend()).lower()
        except Exception:  # noqa: BLE001
            backend = ""
        backends = {part.split(":", 1)[-1].strip() for part in backend.split(",") if part.strip()}
        if backends == {"nccl"} and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if backends == {"gloo"}:
            return torch.device("cpu")
    if fallback is not None and fallback.type != "meta":
        return fallback
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _broadcast_int(value: int, fallback_device: Optional[torch.device] = None) -> int:
    """Broadcast a rank 0 int32 status code so every rank takes the same branch."""
    if not _dist_active():
        return int(value)
    device = _collective_device(fallback_device)
    code = torch.tensor([int(value)], dtype=torch.int32, device=device)
    torch.distributed.broadcast(code, src=0)
    return int(code.item())


def _broadcast_flag(value: bool, fallback_device: Optional[torch.device] = None) -> bool:
    """Broadcast rank 0 boolean status so every rank takes the same branch."""
    return bool(_broadcast_int(int(bool(value)), fallback_device))


def _raise_rank0_error(error: Optional[BaseException], context: str) -> None:
    """Re-raise rank 0's original error on rank 0 or fail fast on peer ranks."""
    if error is not None:
        raise error
    raise RuntimeError(f"Rank 0 failed while {context}; see rank 0 traceback for details.")


def _read_tensor_rank0(reader, key: str):
    """Read ``key`` on rank 0, capturing errors so peer ranks can be unblocked."""
    if _rank() != 0:
        return None, None
    try:
        return reader.get_tensor(key), None
    except BaseException as exc:  # noqa: BLE001
        if not _dist_active():
            raise
        return None, exc


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Empty MoE linearization
# ---------------------------------------------------------------------------


class LinearizedMoeExperts(nn.Module):
    """Empty per-expert ``nn.Linear`` container for fused MoE experts.

    This module mirrors the ``forward`` of HuggingFace's fused experts but
    holds parameters as ``num_experts`` triplets of ``(gate_proj, up_proj,
    down_proj)`` ``nn.Linear`` modules. Construction is **purely structural**
    — no weight copy from the old fused tensor — so it is safe to instantiate
    under ``deepspeed.zero.Init`` and let the streaming loader fill in the
    weights afterwards.
    """

    _angelslim_linearized_moe = True

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn,
        dtype=torch.bfloat16,
        device=None,
        config=None,
    ):
        super().__init__()
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn = act_fn
        if config is not None:
            self.config = config

        if device is None or (isinstance(device, torch.device) and device.type == "meta"):
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for expert_idx in range(self.num_experts):
            expert = nn.ModuleDict(
                {
                    "gate_proj": nn.Linear(
                        self.hidden_dim,
                        self.intermediate_dim,
                        bias=False,
                        dtype=dtype,
                        device=device,
                    ),
                    "up_proj": nn.Linear(
                        self.hidden_dim,
                        self.intermediate_dim,
                        bias=False,
                        dtype=dtype,
                        device=device,
                    ),
                    "down_proj": nn.Linear(
                        self.intermediate_dim,
                        self.hidden_dim,
                        bias=False,
                        dtype=dtype,
                        device=device,
                    ),
                }
            )
            setattr(self, str(expert_idx), expert)

    def __getitem__(self, idx):
        return getattr(self, str(idx))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit_mask = torch.greater(expert_mask.sum(dim=(-1, -2)), 0)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                # ZeRO-3 gathers parameters when a Linear is entered. All ranks must
                # enter the same experts in the same order even when their local
                # batches route to different experts, otherwise collectives deadlock.
                expert_hit_int = expert_hit_mask.to(torch.int32)
                torch.distributed.all_reduce(
                    expert_hit_int,
                    op=torch.distributed.ReduceOp.MAX,
                )
                expert_hit_mask = expert_hit_int.to(torch.bool)
            expert_hit = expert_hit_mask.nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            expert_layer = getattr(self, str(int(expert_idx.item())))
            gate = expert_layer["gate_proj"](current_state)
            up = expert_layer["up_proj"](current_state)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = expert_layer["down_proj"](current_hidden_states)
            current_hidden_states = (
                current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            )
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )

        return final_hidden_states


def _is_fused_moe_experts(module) -> bool:
    """Heuristic: matches HF Qwen3MoeExperts / HYV3Experts / similar.

    They all expose ``gate_up_proj`` / ``down_proj`` as ``nn.Parameter``
    plus ``num_experts``, ``hidden_dim``, ``intermediate_dim``, ``act_fn``."""
    if isinstance(module, LinearizedMoeExperts):
        return False
    required = (
        "gate_up_proj",
        "down_proj",
        "num_experts",
        "hidden_dim",
        "intermediate_dim",
        "act_fn",
    )
    return all(hasattr(module, a) for a in required)


def _ds_full_shape(param):
    """Full shape of a parameter, accounting for ZeRO-3 sharding."""
    shape = getattr(param, "ds_shape", None)
    if shape is None:
        shape = param.shape
    return tuple(int(x) for x in shape)


def linearize_moe_experts_empty(model, dtype=torch.bfloat16) -> int:
    """Replace every fused MoE experts module in ``model`` with an empty
    :class:`LinearizedMoeExperts`.

    Under ZeRO-3 the new ``nn.Linear`` parameters are created inside a
    ``deepspeed.zero.Init`` context so they get partitioned immediately.
    Weights are NOT copied from the old fused tensors — the streaming
    safetensors loader is responsible for that. The old module is dropped
    afterwards.
    """
    targets = []
    for name, module in model.named_modules():
        if _is_fused_moe_experts(module):
            targets.append(name)

    if not targets:
        return 0

    z3 = is_deepspeed_zero3_enabled()
    replaced = 0
    for name in targets:
        parent, sub_name = find_parent_layer_and_sub_name(model, name)
        old = getattr(parent, sub_name)

        # Resolve dimensions from the (possibly sharded) old tensors.
        gate_up_shape = _ds_full_shape(old.gate_up_proj)
        down_shape = _ds_full_shape(old.down_proj)
        num_experts = int(old.num_experts)
        hidden_dim = int(old.hidden_dim)
        # gate_up_proj: [num_experts, 2*intermediate_dim, hidden_dim]
        if len(gate_up_shape) >= 3 and gate_up_shape[-2] % 2 == 0:
            intermediate_dim = gate_up_shape[-2] // 2
        elif len(down_shape) >= 3:
            intermediate_dim = int(down_shape[-1])
        else:
            intermediate_dim = int(old.intermediate_dim)

        old_dtype = old.gate_up_proj.dtype if hasattr(old.gate_up_proj, "dtype") else dtype
        config = getattr(old, "config", None)
        act_fn = old.act_fn

        ctx = deepspeed.zero.Init() if z3 else nullcontext()
        with ctx:
            new_module = LinearizedMoeExperts(
                num_experts=num_experts,
                hidden_dim=hidden_dim,
                intermediate_dim=intermediate_dim,
                act_fn=act_fn,
                dtype=old_dtype,
                device=None,  # let LinearizedMoeExperts pick cuda
                config=config,
            )

        setattr(parent, sub_name, new_module)
        del old
        replaced += 1
        _cleanup()

    print_info(f"[zero3] linearize_moe_experts_empty: replaced {replaced} fused module(s).")
    return replaced


# ---------------------------------------------------------------------------
# Empty model construction + streaming weight loader
# ---------------------------------------------------------------------------


def _resolve_dtype(torch_dtype, config):
    if isinstance(torch_dtype, torch.dtype):
        return torch_dtype
    if isinstance(torch_dtype, str) and torch_dtype != "auto":
        return getattr(torch, torch_dtype)
    resolved = getattr(config, "torch_dtype", None) or torch.float32
    if isinstance(resolved, str):
        return getattr(torch, resolved)
    return resolved


def zero3_empty_model_from_pretrained(
    model_path,
    torch_dtype="auto",
    trust_remote_code=True,
    use_cache=False,
    attn_implementation="default",
    log_prefix="[zero3]",
):
    """Build an EMPTY ZeRO-3 sharded model from a HuggingFace ``model_path``.

    Linearizes all fused MoE experts immediately so subsequent QuantLinear
    insertion can iterate flat ``nn.Linear`` modules. Does NOT load
    weights — caller must invoke :func:`stream_load_weights`.
    """
    from transformers import AutoConfig, AutoModelForCausalLM
    from transformers.integrations.deepspeed import HfDeepSpeedConfig  # noqa: F401

    # ``no_init_weights`` / ``no_tie_weights`` moved across transformers
    # versions: newest (>=5.x) expose them under ``transformers.initialization``;
    # older releases kept them in ``modeling_utils`` or the top-level package.
    no_init_weights = None
    no_tie_weights = None
    for mod in ("transformers.initialization", "transformers.modeling_utils", "transformers"):
        try:
            m = __import__(mod, fromlist=["no_init_weights"])
            if hasattr(m, "no_init_weights"):
                no_init_weights = m.no_init_weights
            if hasattr(m, "no_tie_weights"):
                no_tie_weights = m.no_tie_weights
        except Exception:  # noqa: BLE001
            continue
        if no_init_weights is not None and no_tie_weights is not None:
            break
    if no_init_weights is None:
        no_init_weights = nullcontext  # type: ignore
    if no_tie_weights is None:
        no_tie_weights = nullcontext  # type: ignore

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if attn_implementation != "default":
        config._attn_implementation = attn_implementation
    if use_cache is not None:
        config.use_cache = use_cache

    resolved = _resolve_dtype(torch_dtype, config)
    print_info(
        f"{log_prefix} build empty ZeRO-3 model dtype={resolved} from config "
        f"{getattr(config, 'model_type', '?')}"
    )

    # ``from_config`` triggers ``deepspeed.zero.Init`` automatically when
    # ``HfTrainerDeepSpeedConfig`` is registered (i.e. when
    # is_deepspeed_zero3_enabled() returns True).
    with no_init_weights(), no_tie_weights():
        model = AutoModelForCausalLM.from_config(
            config,
            torch_dtype=resolved,
            trust_remote_code=trust_remote_code,
        )

    # Linearize fused MoE experts BEFORE weight loading so the loader can
    # write per-expert slices directly into the new Linear targets.
    linearize_moe_experts_empty(model, dtype=resolved)

    return model


def resolve_safetensors_model_path(model_path):
    """Resolve a local model directory or Hugging Face Hub repository ID.

    The ZeRO-3 streaming loader operates on local safetensors files. Standard
    ``from_pretrained`` accepts Hub IDs as well, so mirror that behavior by
    materializing only the safetensors files in the Hugging Face cache.
    """
    local_path = os.path.expanduser(os.fspath(model_path))
    if os.path.isdir(local_path):
        return local_path
    if os.path.exists(local_path) or os.path.isabs(local_path) or local_path.startswith("."):
        raise FileNotFoundError(f"Model path is not a directory: {local_path}")

    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(
            repo_id=local_path,
            allow_patterns=["*.safetensors", "*.safetensors.index.json"],
        )
    except Exception as exc:  # noqa: BLE001
        raise FileNotFoundError(
            f"Could not resolve {local_path!r} as a local model directory "
            "or Hugging Face Hub repository containing safetensors."
        ) from exc


def iter_safetensors_shards(model_path):
    """Yield ``(shard_path, [keys])`` for every local or Hub safetensors shard."""
    from safetensors import safe_open

    model_path = resolve_safetensors_model_path(model_path)
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r") as f:
            weight_map = json.load(f)["weight_map"]
        per_shard = {}
        for key, shard in weight_map.items():
            per_shard.setdefault(shard, []).append(key)
        for shard in sorted(per_shard):
            yield os.path.join(model_path, shard), sorted(per_shard[shard])
        return

    paths = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not paths:
        raise FileNotFoundError(f"No safetensors found under {model_path}")
    for shard_path in paths:
        with safe_open(shard_path, framework="pt") as r:
            yield shard_path, sorted(r.keys())


def _broadcast_into_target(src, target, *, is_buffer=False, key=None, rank0_error=None):
    """Copy ``src`` (rank0 only, or None on other ranks) into ``target``.

    Handles three cases:
      * ZeRO-3 sharded ``Parameter``: gather, rank0 writes (catching errors so
        all ranks exit the gather symmetrically), then broadcast status.
      * Regular distributed ``Parameter`` / replicated buffer: rank0 validates
        and stages on the collective device, broadcasts a 3-state status
        (``1=ok, 0=skip, -1=error``), then broadcasts the tensor payload.
      * Single-process: validate shape and direct copy.
    """
    dist_active = _dist_active()
    rank = _rank()
    label = f"loading tensor {key!r}" if key else "loading tensor"

    if not dist_active and rank0_error is not None:
        raise rank0_error

    if is_zero3_param(target):
        status = -1 if rank0_error is not None else 0
        error = rank0_error
        with gathered_param_if_zero3(target, modifier_rank=0):
            if rank == 0 and error is None and src is not None and src.shape == target.shape:
                try:
                    target.data.copy_(src.to(device=target.device, dtype=target.dtype))
                    status = 1
                except BaseException as exc:  # noqa: B036, BLE001
                    error = exc
                    status = -1
        status = _broadcast_int(status, target.device)
        if status < 0:
            _raise_rank0_error(error, label)
        return status == 1

    if not dist_active:
        if src is None or src.shape != target.shape:
            return False
        target.data.copy_(src.to(device=target.device, dtype=target.dtype))
        return True

    # Regular distributed tensor (parameter or buffer).
    comm_device = _collective_device(target.device)
    status = 0
    error = rank0_error
    tmp = None
    if rank == 0:
        if error is not None:
            status = -1
        elif src is not None and src.shape == target.shape:
            try:
                tmp = src.to(device=comm_device, dtype=target.dtype).contiguous()
                status = 1
            except BaseException as exc:  # noqa: B036, BLE001
                error = exc
                status = -1

    status = _broadcast_int(status, comm_device)
    if status < 0:
        _raise_rank0_error(error, label)
    if status == 0:
        return False

    if rank != 0:
        tmp = torch.empty(target.shape, dtype=target.dtype, device=comm_device)
    torch.distributed.broadcast(tmp, src=0)
    target.data.copy_(tmp)
    return True


def stream_load_weights(model, model_path, log_prefix="[zero3]"):
    """Stream a HF safetensors checkpoint into ``model``.

    Recognises fused MoE keys ``*.experts.gate_up_proj`` and
    ``*.experts.down_proj`` and dispatches the per-expert slices into the
    matching :class:`LinearizedMoeExperts` children. All other keys are
    matched against ``model.named_parameters()`` / ``named_buffers()``.

    rank0 reads the bytes; ZeRO-3 sharded targets are filled inside
    ``GatheredParameters(modifier_rank=0)``; replicated tensors are
    broadcast.
    """
    from safetensors import safe_open

    name_to_param = dict(model.named_parameters())
    name_to_buffer = dict(model.named_buffers())

    loaded = 0
    skipped = 0
    seen_targets = set()

    for shard_path, keys in iter_safetensors_shards(model_path):
        with safe_open(shard_path, framework="pt") as reader:
            for key in keys:
                if key.endswith(".experts.gate_up_proj") and key not in name_to_param:
                    base = key[: -len(".gate_up_proj")]
                    n_exp = _infer_num_experts(base, name_to_param)
                    if n_exp == 0:
                        skipped += 1
                        continue
                    expert_pairs = []
                    for i in range(n_exp):
                        gkey = f"{base}.{i}.gate_proj.weight"
                        ukey = f"{base}.{i}.up_proj.weight"
                        gtgt = name_to_param.get(gkey)
                        utgt = name_to_param.get(ukey)
                        if gtgt is None or utgt is None:
                            skipped += 2
                        else:
                            expert_pairs.append((i, gkey, ukey, gtgt, utgt))
                    if not expert_pairs:
                        continue
                    src, read_error = _read_tensor_rank0(reader, key)
                    valid_src = (
                        src is not None
                        and src.ndim >= 3
                        and src.shape[-2] > 0
                        and src.shape[-2] % 2 == 0
                    )
                    for i, gkey, ukey, gtgt, utgt in expert_pairs:
                        if valid_src and i < src.shape[0]:
                            gsrc, usrc = src[i].chunk(2, dim=-2)
                        else:
                            gsrc, usrc = None, None
                        if _broadcast_into_target(gsrc, gtgt, key=gkey, rank0_error=read_error):
                            seen_targets.add(gkey)
                            loaded += 1
                        else:
                            skipped += 1
                        if _broadcast_into_target(usrc, utgt, key=ukey):
                            seen_targets.add(ukey)
                            loaded += 1
                        else:
                            skipped += 1
                    del src
                elif key.endswith(".experts.down_proj") and key not in name_to_param:
                    base = key[: -len(".down_proj")]
                    n_exp = _infer_num_experts(base, name_to_param)
                    if n_exp == 0:
                        skipped += 1
                        continue
                    expert_targets = []
                    for i in range(n_exp):
                        dkey = f"{base}.{i}.down_proj.weight"
                        dtgt = name_to_param.get(dkey)
                        if dtgt is None:
                            skipped += 1
                        else:
                            expert_targets.append((i, dkey, dtgt))
                    if not expert_targets:
                        continue
                    src, read_error = _read_tensor_rank0(reader, key)
                    valid_src = src is not None and src.ndim >= 3
                    for i, dkey, dtgt in expert_targets:
                        dsrc = src[i] if (valid_src and i < src.shape[0]) else None
                        if _broadcast_into_target(dsrc, dtgt, key=dkey, rank0_error=read_error):
                            seen_targets.add(dkey)
                            loaded += 1
                        else:
                            skipped += 1
                    del src
                else:
                    tgt = name_to_param.get(key)
                    is_buf = False
                    if tgt is None:
                        tgt = name_to_buffer.get(key)
                        is_buf = tgt is not None
                    if tgt is None:
                        skipped += 1
                        continue
                    src, read_error = _read_tensor_rank0(reader, key)
                    if _broadcast_into_target(
                        src, tgt, is_buffer=is_buf, key=key, rank0_error=read_error
                    ):
                        seen_targets.add(key)
                        loaded += 1
                    else:
                        skipped += 1
                    del src
        _cleanup()
        print_info(f"{log_prefix} loaded shard {os.path.basename(shard_path)}")

    all_targets = set(name_to_param) | set(name_to_buffer)
    missing = sorted(all_targets - seen_targets)
    print_info(
        f"{log_prefix} stream_load_weights done: "
        f"loaded={loaded} skipped={skipped} missing={len(missing)}"
    )
    if missing:
        print_info(f"{log_prefix} first missing keys: {missing[:10]}")

    try:
        model.tie_weights()
    except Exception as e:  # noqa: BLE001
        print_info(f"{log_prefix} tie_weights skipped: {e}")


def _infer_num_experts(base, name_to_param):
    prefix = f"{base}."
    ids = []
    for name in name_to_param:
        if not name.startswith(prefix):
            continue
        first = name[len(prefix) :].split(".", 1)[0]
        if first.isdigit():
            ids.append(int(first))
    return (max(ids) + 1) if ids else 0


# ---------------------------------------------------------------------------
# Streaming PTQ-scale loader for QAT warm-start
# ---------------------------------------------------------------------------


_SCALE_SUFFIX_RULES = [
    # (suffix_in_ckpt, quantizer_attr_on_QuantLinear, sub_attr, layer_name_rewrite)
    (".weight_zero_point", "weight_quantizer", "zero_point", None),
    (".input_zero_point", "act_quantizer", "zero_point", None),
    (".weight_scale", "weight_quantizer", "scale", None),
    (".input_scale", "act_quantizer", "scale", None),
    (".k_cache.scale", "qkv_quantizer", "scale", ".k_proj"),
    (".v_cache.scale", "qkv_quantizer", "scale", ".v_proj"),
]
# Longest first to avoid '.scale' winning over '.k_cache.scale'.
_SCALE_SUFFIX_RULES.sort(key=lambda r: len(r[0]), reverse=True)


def _parse_scale_key(key):
    for suffix, qname, sub, rewrite in _SCALE_SUFFIX_RULES:
        if key.endswith(suffix):
            base = key[: -len(suffix)]
            return (base + rewrite if rewrite else base), qname, sub
    return None


def _expand_scale_targets(layer_name, qname, sub, named_modules):
    """Expand a checkpoint key that targets a fused MoE expert tensor into the
    matching per-expert linears in the linearized model. For non-MoE keys
    returns ``[(layer_name, qname, sub)]`` unchanged."""
    if layer_name in named_modules:
        return [(layer_name, qname, sub)]

    # PTQ checkpoint may store scales for the fused expert matrix; map them
    # to every per-expert Linear we expanded into.
    if layer_name.endswith(".experts.gate_up_proj"):
        base = layer_name[: -len(".gate_up_proj")]
        return [
            (n, qname, sub)
            for n in named_modules
            if n.startswith(base + ".") and (n.endswith(".gate_proj") or n.endswith(".up_proj"))
        ]
    if layer_name.endswith(".experts.down_proj"):
        base = layer_name[: -len(".down_proj")]
        return [
            (n, qname, sub)
            for n in named_modules
            if n.startswith(base + ".") and n.endswith(".down_proj")
        ]
    return []


def _coerce_scale_tensor(
    src: Optional[torch.Tensor],
    target_shape: tuple[int, ...],
) -> Optional[torch.Tensor]:
    """Reshape or expand ``src`` to ``target_shape``, or return ``None`` if incompatible."""
    if src is None:
        return None
    if src.numel() == math.prod(target_shape):
        return src.reshape(target_shape)
    try:
        return src.expand(target_shape).contiguous()
    except RuntimeError:
        return None


def _copy_scale_into(src, target, *, key=None, rank0_error=None):
    """rank0-driven copy of a scale-like tensor into a (possibly ZeRO-3)
    Parameter, with shape coercion for scalar/per-tensor mismatch."""
    coerced = None
    if _rank() == 0 and rank0_error is None:
        try:
            coerced = _coerce_scale_tensor(src, _ds_full_shape(target))
        except BaseException as exc:  # noqa: BLE001
            if not _dist_active():
                raise
            rank0_error = exc
    return _broadcast_into_target(coerced, target, key=key, rank0_error=rank0_error)


def stream_load_scales(model, ckpt_dir, log_prefix="[zero3]"):
    """Read a PTQ "real" checkpoint and write its scale / zero_point /
    kv-cache scale tensors into the matching ``QuantLinear`` quantizer
    parameters of ``model``.

    Sets ``act_quantizer.init = True`` for every static activation
    quantizer that successfully receives a scale, so the lazy-init pass is
    skipped.
    """
    from safetensors import safe_open

    # Resolve nested layout (some PTQ exporters nest under final_quant_checkpoint/).
    if not glob.glob(os.path.join(ckpt_dir, "*.safetensors")):
        nested = os.path.join(ckpt_dir, "final_quant_checkpoint")
        if os.path.isdir(nested):
            ckpt_dir = nested

    files = sorted(glob.glob(os.path.join(ckpt_dir, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No *.safetensors in {ckpt_dir}")

    # Lazy import to avoid circular dependency: this module is imported by
    # angelslim.utils, which is imported very early.
    from ..compressor.qat.modules.quantizer import QuantLinear

    named_modules = dict(model.named_modules())
    loaded = 0
    skipped = 0

    for src_file in files:
        with safe_open(src_file, framework="pt") as reader:
            for key in sorted(reader.keys()):
                parsed = _parse_scale_key(key)
                if parsed is None:
                    continue
                layer_name, qname, sub = parsed
                targets = _expand_scale_targets(layer_name, qname, sub, named_modules)
                if not targets:
                    skipped += 1
                    continue
                resolved_targets = []
                for tgt_layer, tgt_qname, tgt_sub in targets:
                    module = named_modules.get(tgt_layer)
                    if not isinstance(module, QuantLinear):
                        skipped += 1
                        continue
                    quantizer = getattr(module, tgt_qname, None)
                    if quantizer is None:
                        skipped += 1
                        continue
                    target = getattr(quantizer, tgt_sub, None)
                    if not isinstance(target, torch.nn.Parameter):
                        skipped += 1
                        continue
                    resolved_targets.append((quantizer, tgt_qname, tgt_sub, target))
                if not resolved_targets:
                    continue
                src, read_error = _read_tensor_rank0(reader, key)
                for quantizer, tgt_qname, tgt_sub, target in resolved_targets:
                    if _copy_scale_into(src, target, key=key, rank0_error=read_error):
                        loaded += 1
                        if tgt_qname == "act_quantizer" and tgt_sub == "scale":
                            quantizer.init = True
                    else:
                        skipped += 1

    print_info(
        f"{log_prefix} stream_load_scales: loaded={loaded} skipped={skipped} from {ckpt_dir}"
    )


# ---------------------------------------------------------------------------
# Saving a sharded model via the model-specific save_func
# ---------------------------------------------------------------------------


def consolidated_state_dict(model):
    """rank-0 CPU state_dict for a possibly ZeRO-3 sharded ``model``.

    Other ranks see an empty dict (matching the contract of HF/Trainer
    save callbacks). Includes persistent buffers."""
    rank = _rank()
    sd = {}
    for name, param in model.named_parameters():
        with gathered_param_if_zero3(param):
            if rank == 0:
                sd[name] = param.detach().cpu().clone()
    if rank == 0:
        for module_name, module in model.named_modules():
            for buf_name, buf in module.named_buffers(recurse=False):
                if buf is None or buf_name in module._non_persistent_buffers_set:
                    continue
                full = f"{module_name}.{buf_name}" if module_name else buf_name
                sd[full] = buf.detach().cpu().clone()
    return sd


def save_via_model_save_func(
    quant_model,
    save_func,
    save_target_dir,
    prebuilt_state_dict=None,
):
    """Invoke ``save_func.save(...)`` with the model's ``state_dict`` patched
    to return a consolidated rank-0 dict.

    Parameters
    ----------
    prebuilt_state_dict : dict | None
        If provided (rank 0), use this dict directly and skip the per-param
        gather+clone pass over ``model``. This is the **recommended** path
        under ZeRO-3 because the caller (typically ``QAT.convert``) has
        already produced rank0's full state_dict layer-by-layer with bounded
        peak memory. Other ranks may pass ``None``.

        If ``None``, fall back to ``consolidated_state_dict(model)``, which
        gathers every parameter once more — avoid this when ``model``
        already holds large materialised tensors on rank 0 (it would double
        the peak).

    No-op (delegates straight to ``save_func.save``) when no parameters are
    sharded.
    """
    dist_active = _dist_active()
    has_z3 = model_has_zero3_params(quant_model.model)
    use_prebuilt = _broadcast_flag(prebuilt_state_dict is not None)
    if not has_z3 and not use_prebuilt:
        save_func.save(save_target_dir)
        return

    rank = _rank()
    if use_prebuilt:
        sd = prebuilt_state_dict if rank == 0 else {}
    else:
        sd = consolidated_state_dict(quant_model.model)

    hf_model = quant_model.get_model()
    original = hf_model.state_dict

    def _patched(*args, **kwargs):
        return sd if rank == 0 else {}

    save_error = None
    try:
        hf_model.state_dict = _patched  # type: ignore[method-assign]
        if rank == 0:
            try:
                save_func.save(save_target_dir)
            except BaseException as exc:  # noqa: BLE001
                if not dist_active:
                    raise
                save_error = exc
    finally:
        hf_model.state_dict = original  # type: ignore[method-assign]

    if dist_active:
        save_ok = _broadcast_flag(save_error is None)
        if not save_ok:
            _raise_rank0_error(save_error, f"saving checkpoint to {save_target_dir!r}")


# ---------------------------------------------------------------------------
# DeepSpeed engine: tolerate scale parameters that appear in multiple param
# groups (the scale tensor itself is unique, but our optimizer construction
# may pick it up from multiple QuantLinear children of a shared MoE expert).
# ---------------------------------------------------------------------------


def patch_deepspeed_duplicate_check():
    """No-op DeepSpeed's ``_check_for_duplicates`` so QAT scale parameters
    that share storage across modules don't crash optimizer init.

    Idempotent: only patches once per process.
    """
    try:
        from deepspeed.runtime.engine import DeepSpeedEngine
    except Exception as exc:  # noqa: BLE001
        print_info(f"[zero3] skip duplicate-check patch: {exc}")
        return
    if getattr(DeepSpeedEngine, "_angelslim_skip_dup_check", False):
        return

    def _noop(self, basic_optimizer):  # noqa: ARG001
        return

    DeepSpeedEngine._check_for_duplicates = _noop
    DeepSpeedEngine._angelslim_skip_dup_check = True
    print_info("[zero3] patched DeepSpeed _check_for_duplicates (idempotent).")
