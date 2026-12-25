"""CPU-only multi-rank tests for collective safety in ``angelslim.utils.zero3_io``."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from datetime import timedelta
from types import SimpleNamespace

import pytest
import safetensors
import torch
import torch.nn as nn
from safetensors.torch import save_file

from angelslim.compressor.qat.modules.quantizer import QuantLinear
from angelslim.utils import zero3_io


class _SimulatedDistWorld:
    """In-process multi-thread collective simulator with strict deadlock detection."""

    def __init__(self, world_size: int = 2, backend: str = "gloo", timeout: float = 5.0):
        self.world_size = world_size
        self.backend = backend
        self._barrier = threading.Barrier(world_size, timeout=timeout)
        self._local = threading.local()
        self._bcast_payload = None
        self._bcast_meta = None
        self._gather_payload = None

    def rank(self) -> int:
        return self._local.rank

    def broadcast(self, tensor: torch.Tensor, src: int = 0) -> None:
        r = self.rank()
        meta = (tuple(tensor.shape), tensor.dtype, tensor.device)
        if r == src:
            self._bcast_payload = tensor.detach().clone()
            self._bcast_meta = meta
        self._barrier.wait()
        assert meta == self._bcast_meta, f"rank {r}: {meta} != {self._bcast_meta}"
        if r != src:
            tensor.copy_(self._bcast_payload.to(device=tensor.device, dtype=tensor.dtype))
        self._barrier.wait()

    def barrier(self) -> None:
        self._barrier.wait()

    @contextmanager
    def gathered_parameters(self, params, modifier_rank=None):
        r = self.rank()
        self._barrier.wait()
        yield
        if modifier_rank is not None:
            if r == modifier_rank:
                self._gather_payload = [p.data.detach().clone() for p in params]
            self._barrier.wait()
            if r != modifier_rank:
                assert len(params) == len(self._gather_payload)
                for p, src in zip(params, self._gather_payload):
                    p.data.copy_(src.to(device=p.device, dtype=p.dtype))
            self._barrier.wait()
        else:
            self._barrier.wait()

    def run(self, monkeypatch, fn):
        monkeypatch.setattr(torch.distributed, "is_available", lambda: True, raising=False)
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
        monkeypatch.setattr(torch.distributed, "get_rank", self.rank, raising=False)
        monkeypatch.setattr(torch.distributed, "get_backend", lambda: self.backend, raising=False)
        monkeypatch.setattr(torch.distributed, "broadcast", self.broadcast, raising=False)
        monkeypatch.setattr(torch.distributed, "barrier", self.barrier, raising=False)
        fake_ds = SimpleNamespace(
            zero=SimpleNamespace(GatheredParameters=self.gathered_parameters)
        )
        monkeypatch.setattr(zero3_io, "deepspeed", fake_ds)

        results = {}
        errors = {}

        def _worker(rank: int) -> None:
            self._local.rank = rank
            try:
                results[rank] = fn(rank)
            except (Exception, SystemExit) as exc:
                errors[rank] = exc
                self._barrier.abort()

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(self.world_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results, errors


class _StubQuantLinear(QuantLinear):
    """Minimal ``QuantLinear`` subclass for CPU scale-loading tests."""

    def __init__(self, weight_scale: torch.Tensor, act_scale: torch.Tensor):
        nn.Module.__init__(self)
        self.weight_quantizer = nn.Module()
        self.weight_quantizer.scale = nn.Parameter(weight_scale.clone())
        self.weight_quantizer.zero_point = nn.Parameter(torch.zeros(4))
        self.act_quantizer = nn.Module()
        self.act_quantizer.scale = nn.Parameter(act_scale.clone())
        self.act_quantizer.init = False


def test_broadcast_into_target_regular_param_and_buffer_no_deadlock(monkeypatch):
    world = _SimulatedDistWorld(world_size=2)

    def _run(rank: int):
        param = nn.Parameter(torch.zeros(2, 2))
        buf = torch.zeros(4)
        src_ok = torch.arange(4, dtype=torch.float32).reshape(2, 2) if rank == 0 else None
        src_bad_param = torch.ones(3, 2) if rank == 0 else None
        src_buf_ok = torch.tensor([1.0, 2.0, 3.0, 4.0]) if rank == 0 else None
        src_buf_bad = torch.ones(5) if rank == 0 else None

        ok1 = zero3_io._broadcast_into_target(src_ok, param)
        ok2 = zero3_io._broadcast_into_target(src_bad_param, param)
        ok3 = zero3_io._broadcast_into_target(None, param)
        ok4 = zero3_io._broadcast_into_target(src_buf_ok, buf, is_buffer=True)
        ok5 = zero3_io._broadcast_into_target(src_buf_bad, buf, is_buffer=True)
        return ok1, ok2, ok3, ok4, ok5, param.detach().clone(), buf.clone()

    results, errors = world.run(monkeypatch, _run)
    assert not errors
    for rank in (0, 1):
        ok1, ok2, ok3, ok4, ok5, p, b = results[rank]
        assert (ok1, ok2, ok3, ok4, ok5) == (True, False, False, True, False)
        assert torch.equal(p, torch.arange(4, dtype=torch.float32).reshape(2, 2))
        assert torch.equal(b, torch.tensor([1.0, 2.0, 3.0, 4.0]))


def test_broadcast_into_target_single_process_shape_mismatch(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False, raising=False)
    param = nn.Parameter(torch.zeros(2, 2))
    assert zero3_io._broadcast_into_target(torch.ones(3, 2), param) is False
    assert zero3_io._broadcast_into_target(None, param) is False
    assert torch.equal(param.detach(), torch.zeros(2, 2))


def test_broadcast_into_target_zero3_consistent_status_across_ranks(monkeypatch):
    world = _SimulatedDistWorld(world_size=2)

    def _run(rank: int):
        param = nn.Parameter(torch.zeros(2, 2))
        param.ds_id = 1
        good = torch.full((2, 2), 7.0) if rank == 0 else None
        bad = torch.ones(4, 1) if rank == 0 else None
        ok_good = zero3_io._broadcast_into_target(good, param)
        ok_bad = zero3_io._broadcast_into_target(bad, param)
        return ok_good, ok_bad, param.detach().clone()

    results, errors = world.run(monkeypatch, _run)
    assert not errors
    assert results[0][:2] == (True, False)
    assert results[1][:2] == (True, False)
    assert torch.equal(results[1][2], torch.full((2, 2), 7.0))


def test_stream_load_weights_moe_expert_count_mismatch_no_deadlock(tmp_path, monkeypatch):
    # Checkpoint stores only 2 experts while the linearized model expects 3,
    # plus a direct (unlinearized) fused parameter and an orphan fused key.
    gate_up = torch.arange(2 * 6 * 4, dtype=torch.float32).reshape(2, 6, 4)
    down = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    direct_fused = torch.full((2, 4, 3), 9.0)
    dense = torch.full((4, 4), 3.0)
    save_file(
        {
            "layer.experts.gate_up_proj": gate_up,
            "layer.experts.down_proj": down,
            "direct.experts.down_proj": direct_fused,
            "orphan.experts.gate_up_proj": torch.ones(2, 6, 4),
            "dense.weight": dense,
            "bad_buf": torch.ones(9),
        },
        str(tmp_path / "model.safetensors"),
    )

    world = _SimulatedDistWorld(world_size=2)

    def _run(rank: int):
        model = nn.Module()
        model.dense = nn.Linear(4, 4, bias=False)
        nn.init.zeros_(model.dense.weight)
        model.register_buffer("bad_buf", torch.zeros(3))
        model.direct = nn.Module()
        model.direct.experts = nn.Module()
        model.direct.experts.down_proj = nn.Parameter(torch.zeros(2, 4, 3))
        model.layer = nn.Module()
        model.layer.experts = zero3_io.LinearizedMoeExperts(
            num_experts=3,
            hidden_dim=4,
            intermediate_dim=3,
            act_fn=nn.SiLU(),
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        for p in model.layer.experts.parameters():
            nn.init.zeros_(p)
        zero3_io.stream_load_weights(model, str(tmp_path))
        return {k: v.detach().clone() for k, v in model.state_dict().items()}

    results, errors = world.run(monkeypatch, _run)
    assert not errors
    for rank in (0, 1):
        sd = results[rank]
        assert torch.equal(sd["dense.weight"], dense)
        assert torch.equal(sd["direct.experts.down_proj"], direct_fused)
        assert torch.equal(sd["bad_buf"], torch.zeros(3))
        for idx in (0, 1):
            g_exp, u_exp = gate_up[idx].chunk(2, dim=-2)
            assert torch.equal(sd[f"layer.experts.{idx}.gate_proj.weight"], g_exp)
            assert torch.equal(sd[f"layer.experts.{idx}.up_proj.weight"], u_exp)
            assert torch.equal(sd[f"layer.experts.{idx}.down_proj.weight"], down[idx])
        assert torch.equal(sd["layer.experts.2.gate_proj.weight"], torch.zeros(3, 4))
        assert torch.equal(sd["layer.experts.2.down_proj.weight"], torch.zeros(4, 3))


def test_stream_load_scales_syncs_non_zero3_and_zero3_scales(tmp_path, monkeypatch):
    save_file(
        {
            "proj.weight_scale": torch.tensor(0.25),
            "proj.input_scale": torch.tensor([0.5]),
            "proj.weight_zero_point": torch.ones(3),  # incompatible with (4,)
        },
        str(tmp_path / "scales.safetensors"),
    )
    world = _SimulatedDistWorld(world_size=2)

    def _run(rank: int):
        init_val = 1.0 if rank == 0 else 99.0
        model = nn.Module()
        model.proj = _StubQuantLinear(
            weight_scale=torch.full((4,), init_val),
            act_scale=torch.full((1,), init_val),
        )
        zero3_io.stream_load_scales(model, str(tmp_path))
        none_ok = zero3_io._copy_scale_into(None, model.proj.weight_quantizer.scale)

        z3_scale = nn.Parameter(torch.full((4,), init_val))
        z3_scale.ds_id = 1
        z3_ok = zero3_io._copy_scale_into(torch.tensor(0.75) if rank == 0 else None, z3_scale)
        z3_bad = zero3_io._copy_scale_into(torch.ones(3) if rank == 0 else None, z3_scale)
        return (
            model.proj.weight_quantizer.scale.detach().clone(),
            model.proj.act_quantizer.scale.detach().clone(),
            model.proj.act_quantizer.init,
            none_ok,
            z3_ok,
            z3_bad,
            z3_scale.detach().clone(),
        )

    results, errors = world.run(monkeypatch, _run)
    assert not errors
    for rank in (0, 1):
        w_scale, a_scale, act_init, none_ok, z3_ok, z3_bad, z3_scale = results[rank]
        assert torch.equal(w_scale, torch.full((4,), 0.25))
        assert torch.equal(a_scale, torch.tensor([0.5]))
        assert act_init is True
        assert (none_ok, z3_ok, z3_bad) == (False, True, False)
        assert torch.equal(z3_scale, torch.full((4,), 0.75))


def test_save_via_model_save_func_asymmetric_prebuilt_and_error_propagation(tmp_path, monkeypatch):
    out_dir = str(tmp_path / "out")

    # 1. Rank 0 passes prebuilt_state_dict while rank 1 passes None on a non-ZeRO-3 model.
    world = _SimulatedDistWorld(world_size=2)
    save_calls = []

    def _run_asymmetric(rank: int):
        hf_model = nn.Linear(2, 2, bias=False)
        orig_sd_fn = hf_model.state_dict
        quant_model = SimpleNamespace(model=hf_model, get_model=lambda: hf_model)

        class _SaveFunc:
            def save(self, target_dir):
                save_calls.append((rank, target_dir, dict(hf_model.state_dict())))

        prebuilt = {"weight": torch.full((2, 2), 5.0)} if rank == 0 else None
        zero3_io.save_via_model_save_func(
            quant_model, _SaveFunc(), out_dir, prebuilt_state_dict=prebuilt
        )
        return hf_model.state_dict == orig_sd_fn

    results, errors = world.run(monkeypatch, _run_asymmetric)
    assert not errors
    assert results == {0: True, 1: True}
    assert len(save_calls) == 1
    assert save_calls[0][0] == 0
    assert torch.equal(save_calls[0][2]["weight"], torch.full((2, 2), 5.0))

    # 2. Rank 0 save failure (including BaseException) propagates without hang.
    for exc_factory, expected_rank0 in (
        (lambda: OSError("disk full"), OSError),
        (lambda: SystemExit(2), SystemExit),
    ):
        world_err = _SimulatedDistWorld(world_size=2)

        def _run_error(rank: int, make_exc=exc_factory):
            hf_model = nn.Linear(2, 2, bias=False)
            hf_model.weight.ds_id = 1
            orig_sd_fn = hf_model.state_dict
            quant_model = SimpleNamespace(model=hf_model, get_model=lambda: hf_model)

            class _FailingSave:
                def save(self, _target_dir):
                    raise make_exc()

            caught = None
            try:
                zero3_io.save_via_model_save_func(
                    quant_model, _FailingSave(), out_dir, prebuilt_state_dict={}
                )
            except (Exception, SystemExit) as exc:
                caught = exc
            return caught, hf_model.state_dict == orig_sd_fn

        err_res, err_unexpected = world_err.run(monkeypatch, _run_error)
        assert not err_unexpected
        assert isinstance(err_res[0][0], expected_rank0)
        assert isinstance(err_res[1][0], RuntimeError) and "Rank 0 failed" in str(err_res[1][0])
        assert err_res[0][1] is True and err_res[1][1] is True

    # 3. Single-process path preserves original exception directly.
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False, raising=False)
    hf_single = nn.Linear(2, 2, bias=False)
    qm_single = SimpleNamespace(model=hf_single, get_model=lambda: hf_single)

    class _SingleFail:
        def save(self, _target_dir):
            raise OSError("readonly fs")

    with pytest.raises(OSError, match="readonly fs"):
        zero3_io.save_via_model_save_func(
            qm_single, _SingleFail(), out_dir, prebuilt_state_dict={"weight": hf_single.weight}
        )


def test_collective_device_respects_backend_and_avoids_meta(monkeypatch):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True, raising=False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True, raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0, raising=False)

    for gloo_spec in ("gloo", "cpu:gloo"):
        monkeypatch.setattr(torch.distributed, "get_backend", lambda b=gloo_spec: b, raising=False)
        assert zero3_io._collective_device(torch.device("cuda", 0)) == torch.device("cpu")

    for nccl_spec in ("nccl", "cuda:nccl"):
        monkeypatch.setattr(torch.distributed, "get_backend", lambda b=nccl_spec: b, raising=False)
        assert zero3_io._collective_device(torch.device("cpu")) == torch.device("cuda", 0)

    monkeypatch.setattr(
        torch.distributed, "get_backend", lambda: "cpu:gloo,cuda:nccl", raising=False
    )
    assert zero3_io._collective_device(torch.device("cpu")) == torch.device("cpu")
    assert zero3_io._collective_device(torch.device("cuda", 0)) == torch.device("cuda", 0)

    monkeypatch.setattr(torch.distributed, "get_backend", lambda: "mpi", raising=False)
    assert zero3_io._collective_device(torch.device("meta")) == torch.device("cuda", 0)


def test_broadcast_into_target_rank0_copy_error_propagates_without_deadlock(monkeypatch):
    class _FailingSrc:
        shape = (2, 2)

        def to(self, *args, **kwargs):
            raise RuntimeError("simulated OOM")

    for is_zero3 in (True, False):
        world = _SimulatedDistWorld(world_size=2)

        def _run(rank: int, use_z3=is_zero3):
            param = nn.Parameter(torch.zeros(2, 2))
            if use_z3:
                param.ds_id = 1
            src = _FailingSrc() if rank == 0 else None
            caught = None
            try:
                zero3_io._broadcast_into_target(src, param, key="layer.weight")
            except (Exception, SystemExit) as exc:
                caught = exc
            return caught

        results, errors = world.run(monkeypatch, _run)
        assert not errors
        assert isinstance(results[0], RuntimeError) and "simulated OOM" in str(results[0])
        assert isinstance(results[1], RuntimeError) and "Rank 0 failed" in str(results[1])


def test_stream_loaders_propagate_rank0_read_error_without_deadlock(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    save_file(
        {
            "dense.weight": torch.ones(2, 2),
            "layer.experts.gate_up_proj": torch.ones(2, 6, 4),
            "proj.weight_scale": torch.tensor(0.25),
        },
        str(ckpt_dir / "model.safetensors"),
    )

    real_safe_open = safetensors.safe_open

    class _CorruptReader:
        def __init__(self, path, framework="pt"):
            self._inner = real_safe_open(path, framework=framework)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *args):
            return self._inner.__exit__(*args)

        def keys(self):
            return self._inner.keys()

        def get_tensor(self, key):
            raise OSError(f"corrupt tensor {key}")

    monkeypatch.setattr(safetensors, "safe_open", _CorruptReader)

    # 1. stream_load_weights (regular parameter)
    world_w = _SimulatedDistWorld(world_size=2)

    def _run_weights(rank: int):
        model = nn.Module()
        model.dense = nn.Linear(2, 2, bias=False)
        caught = None
        try:
            zero3_io.stream_load_weights(model, str(ckpt_dir))
        except (Exception, SystemExit) as exc:
            caught = exc
        return caught

    res_w, err_w = world_w.run(monkeypatch, _run_weights)
    assert not err_w
    assert isinstance(res_w[0], OSError) and "corrupt tensor" in str(res_w[0])
    assert isinstance(res_w[1], RuntimeError) and "Rank 0 failed" in str(res_w[1])

    # 2. stream_load_weights (fused MoE key)
    world_m = _SimulatedDistWorld(world_size=2)

    def _run_moe(rank: int):
        model = nn.Module()
        model.layer = nn.Module()
        model.layer.experts = zero3_io.LinearizedMoeExperts(
            num_experts=2,
            hidden_dim=4,
            intermediate_dim=3,
            act_fn=nn.SiLU(),
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        caught = None
        try:
            zero3_io.stream_load_weights(model, str(ckpt_dir))
        except (Exception, SystemExit) as exc:
            caught = exc
        return caught

    res_m, err_m = world_m.run(monkeypatch, _run_moe)
    assert not err_m
    assert isinstance(res_m[0], OSError) and "corrupt tensor" in str(res_m[0])
    assert isinstance(res_m[1], RuntimeError) and "Rank 0 failed" in str(res_m[1])

    # 3. stream_load_scales
    world_s = _SimulatedDistWorld(world_size=2)

    def _run_scales(rank: int):
        model = nn.Module()
        model.proj = _StubQuantLinear(weight_scale=torch.ones(4), act_scale=torch.ones(1))
        caught = None
        try:
            zero3_io.stream_load_scales(model, str(ckpt_dir))
        except (Exception, SystemExit) as exc:
            caught = exc
        return caught

    res_s, err_s = world_s.run(monkeypatch, _run_scales)
    assert not err_s
    assert isinstance(res_s[0], OSError) and "corrupt tensor" in str(res_s[0])
    assert isinstance(res_s[1], RuntimeError) and "Rank 0 failed" in str(res_s[1])


def _gloo_multiprocess_worker(
    rank: int,
    world_size: int,
    store_path: str,
    ckpt_dir: str,
    scale_dir: str,
    out_dir: str,
) -> None:
    store = torch.distributed.FileStore(store_path, world_size)
    torch.distributed.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        param = nn.Parameter(torch.zeros(2, 2))
        buf = torch.zeros(3)
        ok_p = zero3_io._broadcast_into_target(
            torch.full((2, 2), 6.0) if rank == 0 else None, param
        )
        bad_p = zero3_io._broadcast_into_target(torch.ones(3, 2) if rank == 0 else None, param)
        bad_b = zero3_io._broadcast_into_target(
            torch.ones(5) if rank == 0 else None, buf, is_buffer=True
        )
        assert (ok_p, bad_p, bad_b) == (True, False, False)
        assert torch.equal(param.detach(), torch.full((2, 2), 6.0))

        def _expect_error(fn, expected_exc, msg):
            try:
                fn()
            except expected_exc as exc:
                assert msg in str(exc), f"unexpected error on rank {rank}: {exc}"
            else:
                raise AssertionError(f"rank {rank} missed {expected_exc.__name__} ({msg})")

        expected_io = OSError if rank == 0 else RuntimeError
        _expect_error(
            lambda: zero3_io._broadcast_into_target(
                None,
                param,
                key="bad.weight",
                rank0_error=OSError("bad shard") if rank == 0 else None,
            ),
            expected_io,
            "bad shard" if rank == 0 else "Rank 0 failed",
        )

        model = nn.Module()
        model.dense = nn.Linear(4, 4, bias=False)
        nn.init.zeros_(model.dense.weight)
        model.layer = nn.Module()
        model.layer.experts = zero3_io.LinearizedMoeExperts(
            num_experts=3,
            hidden_dim=4,
            intermediate_dim=3,
            act_fn=nn.SiLU(),
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        for p in model.layer.experts.parameters():
            nn.init.zeros_(p)
        zero3_io.stream_load_weights(model, ckpt_dir)
        assert torch.equal(model.dense.weight.detach(), torch.full((4, 4), 3.0))
        assert torch.equal(model.layer.experts[0]["gate_proj"].weight.detach(), torch.ones(3, 4))
        assert torch.equal(model.layer.experts[0]["down_proj"].weight.detach(), torch.ones(4, 3))
        assert torch.equal(model.layer.experts[2]["down_proj"].weight.detach(), torch.zeros(4, 3))

        smodel = nn.Module()
        init_val = 1.0 if rank == 0 else 88.0
        smodel.proj = _StubQuantLinear(
            weight_scale=torch.full((4,), init_val),
            act_scale=torch.full((1,), init_val),
        )
        zero3_io.stream_load_scales(smodel, scale_dir)
        assert torch.equal(smodel.proj.weight_quantizer.scale.detach(), torch.full((4,), 0.25))
        assert torch.equal(smodel.proj.act_quantizer.scale.detach(), torch.tensor([0.5]))
        assert smodel.proj.act_quantizer.init is True

        hf_model = nn.Linear(2, 2, bias=False)
        qm = SimpleNamespace(model=hf_model, get_model=lambda: hf_model)
        marker = os.path.join(out_dir, f"saved_by_rank_{rank}")

        class _RealSave:
            def save(self, _target_dir):
                with open(marker, "w", encoding="utf-8") as f:
                    f.write("ok")

        prebuilt = {"weight": torch.ones(2, 2)} if rank == 0 else None
        zero3_io.save_via_model_save_func(qm, _RealSave(), out_dir, prebuilt_state_dict=prebuilt)
        assert os.path.exists(os.path.join(out_dir, "saved_by_rank_0"))
        assert not os.path.exists(os.path.join(out_dir, "saved_by_rank_1"))

        class _FailSave:
            def save(self, _target_dir):
                raise OSError("disk full")

        _expect_error(
            lambda: zero3_io.save_via_model_save_func(
                qm, _FailSave(), out_dir, prebuilt_state_dict=prebuilt
            ),
            expected_io,
            "disk full" if rank == 0 else "Rank 0 failed",
        )
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def test_real_gloo_multiprocess_collective_safety(tmp_path):
    if not (torch.distributed.is_available() and torch.distributed.is_gloo_available()):
        pytest.skip("torch.distributed gloo backend is not available")

    ckpt_dir = tmp_path / "ckpt"
    scale_dir = tmp_path / "scales"
    out_dir = tmp_path / "out"
    ckpt_dir.mkdir()
    scale_dir.mkdir()
    out_dir.mkdir()
    save_file(
        {
            "layer.experts.gate_up_proj": torch.ones(2, 6, 4),
            "layer.experts.down_proj": torch.ones(2, 4, 3),
            "dense.weight": torch.full((4, 4), 3.0),
        },
        str(ckpt_dir / "model.safetensors"),
    )
    save_file(
        {
            "proj.weight_scale": torch.tensor(0.25),
            "proj.input_scale": torch.tensor([0.5]),
        },
        str(scale_dir / "scales.safetensors"),
    )
    store_path = str(tmp_path / "gloo_store")
    torch.multiprocessing.spawn(
        _gloo_multiprocess_worker,
        args=(2, store_path, str(ckpt_dir), str(scale_dir), str(out_dir)),
        nprocs=2,
        join=True,
    )
