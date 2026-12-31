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

"""CPU-only unit and multi-rank tests for QAT export, KV-scale, and fake-save safety."""

from __future__ import annotations

import ntpath
import os
import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file

from angelslim.compressor.qat import qat as qat_module
from angelslim.compressor.qat.modules.quantizer import QuantLinear


class _SimulatedDistWorld:
    """In-process multi-thread collective simulator with generation-safe deadlock detection."""

    def __init__(self, world_size: int = 2, backend: str = "gloo", timeout: float = 5.0):
        self.world_size = world_size
        self.backend = backend
        self._timeout = timeout
        self._cond = threading.Condition()
        self._arrived: dict[int, int] = {}
        self._aborted = False
        self._local = threading.local()
        self._bcast_payload = None
        self._bcast_meta = None

    def rank(self) -> int:
        return self._local.rank

    def _wait_step(self) -> None:
        step = self._local.step
        self._local.step = step + 1
        with self._cond:
            if self._aborted and self._arrived.get(step, 0) < self.world_size:
                raise threading.BrokenBarrierError(f"aborted at step {step}")
            count = self._arrived.get(step, 0) + 1
            self._arrived[step] = count
            if count == self.world_size:
                self._cond.notify_all()
                return
            completed = self._cond.wait_for(
                lambda: self._arrived.get(step, 0) >= self.world_size or self._aborted,
                timeout=self._timeout,
            )
            if self._arrived.get(step, 0) >= self.world_size:
                return
            if self._aborted:
                raise threading.BrokenBarrierError(f"aborted at step {step}")
            if not completed:
                raise threading.BrokenBarrierError(f"timed out at step {step}")

    def _abort(self) -> None:
        with self._cond:
            self._aborted = True
            self._cond.notify_all()

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> None:
        r = self.rank()
        meta = (tuple(tensor.shape), tensor.dtype, tensor.device)
        if r == src:
            self._bcast_payload = tensor.detach().clone()
            self._bcast_meta = meta
        self._wait_step()
        assert meta == self._bcast_meta, f"rank {r}: {meta} != {self._bcast_meta}"
        if r != src:
            tensor.copy_(self._bcast_payload.to(device=tensor.device, dtype=tensor.dtype))
        self._wait_step()

    @contextmanager
    def gathered_param(self, param, modifier_rank=None):
        self._wait_step()
        yield param
        self._wait_step()

    def run(self, monkeypatch, fn):
        monkeypatch.setattr(torch.distributed, "is_available", lambda: True, raising=False)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
        monkeypatch.setattr(torch.distributed, "get_rank", self.rank, raising=False)
        monkeypatch.setattr(torch.distributed, "get_backend", lambda: self.backend, raising=False)
        monkeypatch.setattr(torch.distributed, "broadcast", self.broadcast, raising=False)
        monkeypatch.setattr(qat_module, "gathered_param_if_zero3", self.gathered_param)

        results = {}
        errors = {}

        def _worker(rank: int) -> None:
            self._local.rank = rank
            self._local.step = 0
            try:
                results[rank] = fn(rank)
            except BaseException as exc:  # noqa: B036
                errors[rank] = exc
                self._abort()

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(self.world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results, errors


class _StubQuantLinear(QuantLinear):
    """Minimal ``QuantLinear`` subclass for deterministic CPU QAT export tests."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 16,
        scale_val: float = 0.5,
        add_persistent_buffer: bool = False,
        nvfp4_input_scale_2: torch.Tensor | None = None,
        nvfp4_weight_scale_2: torch.Tensor | None = None,
        max_scale: torch.Tensor | None = None,
        qkv_scale: torch.Tensor | None = None,
        omit_qkv_scale_attr: bool = False,
    ):
        nn.Module.__init__(self)
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.linspace(-1.0, 1.0, out_features * in_features).reshape(
                out_features, in_features
            )
        )
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.use_weight_quant = True
        self.use_act_quant = nvfp4_input_scale_2 is not None
        self.use_qkv_quant = qkv_scale is not None or omit_qkv_scale_attr

        wq = nn.Module()
        wq.group_size = group_size
        wq.is_w4a8_fp8 = False
        wq.use_subgroup_scale = False
        wq.num_sub = None
        wq.scale = nn.Parameter(torch.full((out_features, 1), scale_val))
        if max_scale is not None:
            wq.max_scale = nn.Parameter(max_scale.clone())
        if nvfp4_weight_scale_2 is not None:
            wq.register_buffer("scale_2", nvfp4_weight_scale_2.clone())
        if add_persistent_buffer:
            wq.register_buffer("internal_stats", torch.ones(2), persistent=True)
            self.register_buffer("quant_linear_buf", torch.ones(2), persistent=True)
        self.weight_quantizer = wq

        if nvfp4_input_scale_2 is not None:
            aq = nn.Module()
            aq.scale = None
            aq.register_buffer("scale_2", nvfp4_input_scale_2.clone())
            self.act_quantizer = aq

        if qkv_scale is not None or omit_qkv_scale_attr:
            kvq = nn.Module()
            if qkv_scale is not None:
                kvq.scale = nn.Parameter(qkv_scale.clone())
            self.qkv_quantizer = kvq


class _StubQDQModule(nn.Module):
    """Lightweight replacement for ``QDQModule`` to test QAT convert parity on CPU."""

    def __init__(self, quant_algo, weight, weight_scale, bias, group_size, input_scale):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone())
        self.weight_scale = nn.Parameter(weight_scale.detach().clone())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        self.register_buffer("qdq_meta", torch.tensor([group_size], dtype=torch.int32))
        self.register_buffer("scratch", torch.zeros(1), persistent=False)


class _ToyExportModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = _StubQuantLinear(8, 4, group_size=4, add_persistent_buffer=True)
        self.norm = nn.LayerNorm(4)
        self.norm.register_buffer("running_stat", torch.tensor([3.0, 4.0]), persistent=True)
        self.norm.register_buffer("ephemeral_buf", torch.tensor([9.0]), persistent=False)


def _make_qat(model, *, save_fmt="real", weight_qtype="int8", quant_algo="w8a8_int8"):
    qat = qat_module.QAT.__new__(qat_module.QAT)
    qat.quant_model = SimpleNamespace(model=model)
    qat.config = {}
    qat.save_fmt = save_fmt
    qat.plugin_config = {"quant_config": {"weight": {"qtype": weight_qtype}}}
    qat.quant_info = SimpleNamespace(quant_algo=quant_algo)
    qat._rank0_state_dict = None
    qat._rank0_kv_scales = None
    return qat


# ---------------------------------------------------------------------------
# 1. ZeRO-3 convert() buffer filtering, root keys & non-ZeRO-3 parity
# ---------------------------------------------------------------------------


def test_zero3_convert_excludes_consumed_quant_linear_buffers(monkeypatch):
    monkeypatch.setattr(qat_module, "QDQModule", _StubQDQModule)

    non_zero3_model = _ToyExportModel()
    qat_non_z3 = _make_qat(non_zero3_model, save_fmt="real")
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: False)
    qat_non_z3.convert()
    non_z3_keys = set(non_zero3_model.state_dict().keys())

    zero3_model = _ToyExportModel()
    qat_z3 = _make_qat(zero3_model, save_fmt="real")
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: True)
    qat_z3.convert()
    z3_keys = set(qat_z3._rank0_state_dict.keys())

    assert z3_keys == non_z3_keys
    assert "proj.quant_linear_buf" not in z3_keys
    assert "proj.weight_quantizer.internal_stats" not in z3_keys
    assert "norm.running_stat" in z3_keys
    assert "norm.ephemeral_buf" not in z3_keys


def test_zero3_convert_root_quant_linear_has_no_leading_dot_keys(monkeypatch):
    monkeypatch.setattr(qat_module, "QDQModule", _StubQDQModule)
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: True)
    root = _StubQuantLinear(8, 4, group_size=4, add_persistent_buffer=True)
    qat = _make_qat(root, save_fmt="real")

    qat.convert()

    keys = set(qat._rank0_state_dict.keys())
    assert keys == {"weight", "weight_scale", "bias", "qdq_meta"}
    assert all(not k.startswith(".") for k in keys)


# ---------------------------------------------------------------------------
# 2. Symmetric distributed NVFP4 / MXFP4 / ZeRO-3 convert error propagation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_field", "expected_msg"),
    [
        ("input_scale_2", "input_scale_2 must be scalar"),
        ("weight_scale_2", "weight_scale_2 must be scalar"),
        ("max_scale", "max_scale has"),
        ("nan_weight", "must contain only finite values"),
    ],
)
def test_nvfp4_convert_propagates_rank0_validation_errors_across_ranks(
    monkeypatch, bad_field, expected_msg
):
    world = _SimulatedDistWorld(world_size=2)

    def _build_two_layer_model():
        model = nn.Module()
        in_scale = (
            torch.tensor([1.0, 2.0]) if bad_field == "input_scale_2" else torch.tensor([1.0])
        )
        w_scale = (
            torch.tensor([1.0, 2.0]) if bad_field == "weight_scale_2" else torch.tensor([1.0])
        )
        max_scale = torch.ones(3) if bad_field == "max_scale" else torch.ones(2, 1)
        model.layer0 = _StubQuantLinear(
            16,
            2,
            group_size=16,
            nvfp4_input_scale_2=in_scale,
            nvfp4_weight_scale_2=w_scale,
            max_scale=max_scale,
        )
        if bad_field == "nan_weight":
            with torch.no_grad():
                model.layer0.weight[0, 0] = float("nan")
        model.layer1 = _StubQuantLinear(
            16,
            2,
            group_size=16,
            nvfp4_input_scale_2=torch.tensor([1.0]),
            nvfp4_weight_scale_2=torch.tensor([1.0]),
            max_scale=torch.ones(2, 1),
        )
        return model

    def _run_rank(_rank):
        qat = _make_qat(_build_two_layer_model(), save_fmt="real", weight_qtype="nvfp4")
        qat.convert()

    _, errors = world.run(monkeypatch, _run_rank)

    assert set(errors.keys()) == {0, 1}
    assert isinstance(errors[0], ValueError)
    assert expected_msg in str(errors[0])
    assert isinstance(errors[1], RuntimeError)
    assert "Rank 0 failed" in str(errors[1])


def test_nvfp4_convert_propagates_harmonize_error_and_ignores_rank1_local_nan_buffer(monkeypatch):
    world = _SimulatedDistWorld(world_size=2)
    monkeypatch.setattr(
        qat_module,
        "nvfp4_quantize_pack",
        lambda w, ms, ws2, **_kw: (
            torch.zeros(w.shape[0], w.shape[1] // 2, dtype=torch.uint8),
            torch.ones(w.shape[0], w.shape[1] // 16, dtype=torch.uint8),
            torch.tensor([1.0]),
        ),
    )

    def _boom_harmonize(_sd):
        raise ValueError("mismatched fused input_global_scale")

    monkeypatch.setattr(qat_module, "harmonize_nvfp4_fused_scales", _boom_harmonize)

    def _run_rank(rank):
        model = nn.Module()
        # Rank 1 has a local NaN act_quantizer.scale_2 buffer that must not deadlock collectives.
        in_scale = torch.tensor([float("nan")]) if rank == 1 else torch.tensor([1.0])
        model.layer0 = _StubQuantLinear(
            16,
            2,
            group_size=16,
            nvfp4_input_scale_2=in_scale,
            nvfp4_weight_scale_2=torch.tensor([1.0]),
            max_scale=torch.ones(2, 1),
        )
        qat = _make_qat(model, save_fmt="real", weight_qtype="nvfp4")
        qat.convert()

    _, errors = world.run(monkeypatch, _run_rank)

    assert isinstance(errors[0], ValueError)
    assert "mismatched fused input_global_scale" in str(errors[0])
    assert isinstance(errors[1], RuntimeError)
    assert "Rank 0 failed" in str(errors[1])


def test_zero3_convert_propagates_qdq_error_across_ranks(monkeypatch):
    world = _SimulatedDistWorld(world_size=2)
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: True)

    def _boom_qdq(*_args, **_kwargs):
        raise ValueError("unsupported quant_algo")

    monkeypatch.setattr(qat_module, "QDQModule", _boom_qdq)

    def _run_rank(_rank):
        model = nn.Module()
        model.l0 = _StubQuantLinear(8, 4, group_size=4)
        model.l1 = _StubQuantLinear(8, 4, group_size=4)
        qat = _make_qat(model, save_fmt="real")
        qat.convert()

    _, errors = world.run(monkeypatch, _run_rank)

    assert isinstance(errors[0], ValueError)
    assert "unsupported quant_algo" in str(errors[0])
    assert isinstance(errors[1], RuntimeError)
    assert "Rank 0 failed" in str(errors[1])


def test_focus_validators_reject_invalid_scales_and_bounds():
    with pytest.raises(ValueError, match="torch.Tensor"):
        qat_module.QAT._validate_focus_scale("s", None)
    with pytest.raises(ValueError, match="non-empty"):
        qat_module.QAT._validate_focus_scale("s", torch.empty(0))

    empty_weight = torch.empty(0, 32)
    with pytest.raises(ValueError, match="non-empty 2D"):
        qat_module.QAT._validate_focus_layer_shapes("layer", empty_weight, torch.empty(0), 32)

    valid_weight = torch.ones(2, 32)
    for bad_group in (0, -32, True):
        with pytest.raises(ValueError, match="positive int"):
            qat_module.QAT._validate_focus_layer_shapes(
                "layer", valid_weight, torch.ones(2, 1), bad_group
            )

    for bad_num_sub in (True, 2.0):
        with pytest.raises(ValueError, match="int or None"):
            qat_module.QAT._validate_focus_layer_shapes(
                "layer",
                valid_weight,
                torch.ones(2, 1),
                32,
                quant_max_scale=torch.ones(4),
                num_sub=bad_num_sub,
            )

    with pytest.raises(ValueError, match="quant_max_scale has"):
        qat_module.QAT._validate_focus_layer_shapes(
            "layer",
            valid_weight,
            torch.ones(2, 1),
            32,
            quant_max_scale=torch.ones(3),
            num_sub=2,
        )


# ---------------------------------------------------------------------------
# 3. Non-ZeRO-3 real_and_kvcache & KV-scale key/stride edge cases
# ---------------------------------------------------------------------------


def test_real_and_kvcache_non_zero3_preserves_kv_scales_and_ancestor_names(tmp_path, monkeypatch):
    monkeypatch.setattr(qat_module, "QDQModule", _StubQDQModule)
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: False)

    class _AttnModel(nn.Module):
        def __init__(self):
            super().__init__()
            # Non-contiguous float32 scale + ancestor containing "k_proj" substring.
            non_contig = torch.tensor([[1.25, 9.0], [2.50, 8.0]])[:, 0]
            assert not non_contig.is_contiguous()
            self.k_proj_adapter = nn.Module()
            self.k_proj_adapter.k_proj = _StubQuantLinear(8, 4, group_size=4, qkv_scale=non_contig)
            self.v_proj = _StubQuantLinear(8, 4, group_size=4, qkv_scale=torch.tensor([3.50]))
            self.dynamic_only = nn.Module()
            self.dynamic_only.k_proj = _StubQuantLinear(
                8, 4, group_size=4, omit_qkv_scale_attr=True
            )

    model = _AttnModel()
    saved_dirs = []

    class _DummySaveFunc:
        def save(self, target_dir):
            saved_dirs.append(target_dir)

    qat = _make_qat(model, save_fmt="real_and_kvcache")
    qat.quant_model.get_save_func = lambda: (lambda _qm: _DummySaveFunc())

    qat.convert()
    assert isinstance(model.k_proj_adapter.k_proj, _StubQDQModule)
    assert isinstance(model.v_proj, _StubQDQModule)

    qat.save(str(tmp_path))

    assert saved_dirs == [os.path.join(str(tmp_path), "final_quant_checkpoint")]
    scales_file = tmp_path / "final_quant_checkpoint" / "kv_cache_scales.safetensors"
    loaded = load_file(str(scales_file))
    assert set(loaded.keys()) == {"k_proj_adapter.k_cache.scale", "v_cache.scale"}
    torch.testing.assert_close(loaded["k_proj_adapter.k_cache.scale"], torch.tensor([1.25, 2.50]))
    torch.testing.assert_close(loaded["v_cache.scale"], torch.tensor([3.50]))


def test_save_kvcache_only_without_convert_works(tmp_path):
    class _AttnModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.Module()
            self.attn.k_proj = _StubQuantLinear(8, 4, group_size=4, qkv_scale=torch.tensor([3.0]))

    qat = qat_module.QAT.__new__(qat_module.QAT)
    qat.save_fmt = "save_kvcache_only"
    qat.quant_model = SimpleNamespace(model=_AttnModel())

    qat.save(str(tmp_path))

    loaded = load_file(str(tmp_path / "final_quant_checkpoint" / "kv_cache_scales.safetensors"))
    torch.testing.assert_close(loaded["attn.k_cache.scale"], torch.tensor([3.0]))


def test_real_save_non_zero3_distributed_writes_only_on_rank0(tmp_path, monkeypatch):
    world = _SimulatedDistWorld(world_size=2)
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: False)
    save_ranks = []

    class _SpySaveFunc:
        def save(self, _target_dir):
            save_ranks.append(world.rank())

    def _run_rank(_rank):
        qat = _make_qat(nn.Linear(4, 2), save_fmt="real")
        qat.quant_model.get_save_func = lambda: (lambda _qm: _SpySaveFunc())
        qat.save(str(tmp_path))

    _, errors = world.run(monkeypatch, _run_rank)

    assert errors == {}
    assert save_ranks == [0]


# ---------------------------------------------------------------------------
# 4. save(save_fmt="fake"): BlockwiseTrainer, paths, DDP single-write, fail-fast
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_path", "expected_path"),
    [
        ("focus", "focus_fake_quant_model.pt"),
        (os.path.join("a", "b", "focus"), os.path.join("a", "b", "focus_fake_quant_model.pt")),
        (
            os.path.join("a", "b", "focus") + os.sep,
            os.path.join("a", "b", "focus_fake_quant_model.pt"),
        ),
        (".", os.path.join(".", "_fake_quant_model.pt")),
    ],
)
def test_resolve_fake_save_path_cross_platform(raw_path, expected_path):
    assert qat_module._resolve_fake_save_path(raw_path) == expected_path


def test_resolve_fake_save_path_ntpath_and_empty_rejection(monkeypatch):
    for bad in ("", "   "):
        with pytest.raises(ValueError, match="non-empty"):
            qat_module._resolve_fake_save_path(bad)
    if os.name == "posix":
        assert qat_module._resolve_fake_save_path("/focus") == "/focus_fake_quant_model.pt"

    monkeypatch.setattr(qat_module.os, "path", ntpath)
    assert qat_module._resolve_fake_save_path(r"C:\ckpt") == r"C:\ckpt_fake_quant_model.pt"
    assert qat_module._resolve_fake_save_path(r"C:\ckpt\\") == r"C:\ckpt_fake_quant_model.pt"
    assert qat_module._resolve_fake_save_path(r"a\b\focus\\") == r"a\b\focus_fake_quant_model.pt"


def test_fake_save_works_for_blockwise_trainer_and_creates_parent(tmp_path, monkeypatch):
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: False)
    model = nn.Linear(4, 2)
    qat = _make_qat(model, save_fmt="fake")
    qat.trainer = SimpleNamespace(external_trainer=None)

    nested_prefix = tmp_path / "missing_parent" / "blockwise_run"
    qat.save(str(nested_prefix))

    out_file = tmp_path / "missing_parent" / "blockwise_run_fake_quant_model.pt"
    assert out_file.is_file()
    loaded = torch.load(out_file, map_location="cpu", weights_only=True)
    torch.testing.assert_close(loaded["weight"], model.weight.detach())


def test_fake_save_non_zero3_distributed_writes_only_on_rank0(tmp_path, monkeypatch):
    world = _SimulatedDistWorld(world_size=2)
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: False)
    write_ranks = []
    real_torch_save = torch.save

    def _spy_save(obj, path, *args, **kwargs):
        write_ranks.append(world.rank())
        return real_torch_save(obj, path, *args, **kwargs)

    monkeypatch.setattr(torch, "save", _spy_save)

    def _run_rank(_rank):
        model = nn.Linear(4, 2)
        with torch.no_grad():
            model.weight.fill_(float(_rank + 1))
        qat = _make_qat(model, save_fmt="fake")
        qat.trainer = SimpleNamespace(external_trainer=None)
        qat.save(str(tmp_path / "ddp_ckpt"))

    _, errors = world.run(monkeypatch, _run_rank)

    assert errors == {}
    assert write_ranks == [0]
    loaded = torch.load(
        tmp_path / "ddp_ckpt_fake_quant_model.pt", map_location="cpu", weights_only=True
    )
    torch.testing.assert_close(loaded["weight"], torch.ones(2, 4))


@pytest.mark.parametrize("is_zero3", [False, True])
def test_fake_save_rank0_error_propagates_without_deadlock(tmp_path, monkeypatch, is_zero3):
    world = _SimulatedDistWorld(world_size=2)
    monkeypatch.setattr(qat_module, "model_has_zero3_params", lambda _: is_zero3)
    monkeypatch.setattr(
        qat_module,
        "consolidated_state_dict",
        lambda _m: {"weight": torch.ones(2, 2)} if world.rank() == 0 else {},
    )

    def _boom(*_args, **_kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(torch, "save", _boom)

    def _run_rank(_rank):
        qat = _make_qat(nn.Linear(2, 2), save_fmt="fake")
        qat.save(str(tmp_path / "fail_ckpt"))

    _, errors = world.run(monkeypatch, _run_rank)

    assert isinstance(errors[0], OSError)
    assert "simulated disk full" in str(errors[0])
    assert isinstance(errors[1], RuntimeError)
    assert "Rank 0 failed" in str(errors[1])


# ---------------------------------------------------------------------------
# 5. Real 2-process CPU torch.distributed (Gloo + FileStore) integration test
# ---------------------------------------------------------------------------


def _gloo_qat_worker(rank: int, world_size: int, store_file: str, work_dir: str) -> None:
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    store = torch.distributed.FileStore(store_file, world_size)
    torch.distributed.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        # 1. Real 2-process non-ZeRO-3 fake save writes only on rank 0 and syncs cleanly.
        model = nn.Linear(4, 2)
        with torch.no_grad():
            model.weight.fill_(float(rank + 5))
        qat = _make_qat(model, save_fmt="fake")
        qat.trainer = SimpleNamespace(external_trainer=None)
        fake_prefix = os.path.join(work_dir, "real_gloo_fake")
        qat.save(fake_prefix)

        saved_path = f"{fake_prefix}_fake_quant_model.pt"
        loaded = torch.load(saved_path, map_location="cpu", weights_only=True)
        assert torch.allclose(loaded["weight"], torch.full((2, 4), 5.0))

        # 2. Real 2-process NVFP4 rank-0 validation failure unblocks peers cleanly.
        @contextmanager
        def _real_gloo_gather(param, modifier_rank=None):
            torch.distributed.barrier()
            yield param
            torch.distributed.barrier()

        orig_gather = qat_module.gathered_param_if_zero3
        qat_module.gathered_param_if_zero3 = _real_gloo_gather
        try:
            bad_model = nn.Module()
            bad_model.l0 = _StubQuantLinear(
                16,
                2,
                group_size=16,
                nvfp4_input_scale_2=torch.tensor([1.0, 2.0]),
                nvfp4_weight_scale_2=torch.tensor([1.0]),
                max_scale=torch.ones(2, 1),
            )
            bad_model.l1 = _StubQuantLinear(
                16,
                2,
                group_size=16,
                nvfp4_input_scale_2=torch.tensor([1.0]),
                nvfp4_weight_scale_2=torch.tensor([1.0]),
                max_scale=torch.ones(2, 1),
            )
            bad_qat = _make_qat(bad_model, save_fmt="real", weight_qtype="nvfp4")
            try:
                bad_qat.convert()
                raise AssertionError("Expected error on non-scalar input_scale_2")
            except ValueError as exc:
                assert rank == 0 and "input_scale_2 must be scalar" in str(exc)
            except RuntimeError as exc:
                assert rank == 1 and "Rank 0 failed" in str(exc)
        finally:
            qat_module.gathered_param_if_zero3 = orig_gather

        # 3. Real 2-process rank-0 fake-save OSError fails fast on both ranks.
        orig_save = torch.save
        if rank == 0:

            def _fail_save(*_a, **_kw):
                raise OSError("gloo disk full")

            torch.save = _fail_save
        try:
            try:
                qat.save(os.path.join(work_dir, "boom_ckpt"))
                raise AssertionError("Expected save failure")
            except OSError as exc:
                assert rank == 0 and "gloo disk full" in str(exc)
            except RuntimeError as exc:
                assert rank == 1 and "Rank 0 failed" in str(exc)
        finally:
            torch.save = orig_save
    finally:
        torch.distributed.destroy_process_group()


def test_real_gloo_multiprocess_qat_export_and_save(tmp_path):
    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("PyTorch Gloo distributed backend is unavailable")
    if sys.platform == "darwin":
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0")
    probe_store = str(tmp_path / "gloo_probe_store")
    probe_code = (
        "import os, sys, torch\n"
        "from datetime import timedelta\n"
        "if sys.platform == 'darwin':\n"
        "    os.environ.setdefault('GLOO_SOCKET_IFNAME', 'lo0')\n"
        "store = torch.distributed.FileStore(sys.argv[1], 1)\n"
        "torch.distributed.init_process_group(\n"
        "    backend='gloo', store=store, rank=0, world_size=1, timeout=timedelta(seconds=10)\n"
        ")\n"
        "torch.distributed.destroy_process_group()\n"
    )
    probe = subprocess.run(
        [sys.executable, "-c", probe_code, probe_store],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if probe.returncode != 0:
        pytest.skip(
            f"Gloo transport unavailable on this host (rc={probe.returncode}): "
            f"{probe.stderr.strip()}"
        )

    store_file = str(tmp_path / "gloo_qat_store")
    torch.multiprocessing.spawn(
        _gloo_qat_worker,
        args=(2, store_file, str(tmp_path)),
        nprocs=2,
        join=True,
    )
