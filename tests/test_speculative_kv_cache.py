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

"""CPU-only tests for speculative decoding ``KVCache`` and multi-device allocation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from angelslim.compressor.speculative.utils import kv_cache as kv_cache_mod
from angelslim.compressor.speculative.utils.kv_cache import (
    KVCache,
    initialize_past_key_values,
)

_UNSET = object()


def _make_dummy_model(
    layer_devices: list[torch.device | str],
    *,
    nested_model: bool = True,
    head_dim: object = 8,
    num_kv_heads: object = 2,
    dtype: torch.dtype = torch.float32,
):
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(q_proj=SimpleNamespace(weight=SimpleNamespace(device=dev)))
        )
        for dev in layer_devices
    ]
    cfg_kwargs: dict[str, object] = {
        "num_hidden_layers": len(layer_devices),
        "hidden_size": 32,
        "num_attention_heads": 4,
    }
    if head_dim is not _UNSET:
        cfg_kwargs["head_dim"] = head_dim
    if num_kv_heads is not _UNSET:
        cfg_kwargs["num_key_value_heads"] = num_kv_heads
    config = SimpleNamespace(**cfg_kwargs)
    if nested_model:
        return SimpleNamespace(config=config, dtype=dtype, model=SimpleNamespace(layers=layers))
    return SimpleNamespace(config=config, dtype=dtype, layers=layers)


def _patch_logical_device_zeros(monkeypatch: pytest.MonkeyPatch) -> list[torch.device]:
    """Allocate CPU tensors while recording logical 5-D segment ``torch.device``s."""
    segment_devices: list[torch.device] = []
    real_zeros = torch.zeros

    def _fake_zeros(*size, device=None, dtype=None, **kwargs):
        if len(size) == 5 and device is not None:
            segment_devices.append(torch.device(device))
        if device is not None and torch.device(device).type == "cuda":
            return real_zeros(*size, device="cpu", dtype=dtype, **kwargs)
        return real_zeros(*size, device=device, dtype=dtype, **kwargs)

    monkeypatch.setattr(kv_cache_mod.torch, "zeros", _fake_zeros)
    return segment_devices


# ---------------------------------------------------------------------------
# 1. Multi-device segment allocation, zero-aliasing & compaction invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("layer_devices", "expected_segments"),
    [
        # Interleaved / revisited GPU (previously silently aliased segment 2 onto segment 0).
        (
            [torch.device("cuda:0"), torch.device("cuda:1"), torch.device("cuda:0")],
            [
                (torch.device("cuda:0"), 1),
                (torch.device("cuda:1"), 1),
                (torch.device("cuda:0"), 1),
            ],
        ),
        # Non-contiguous GPUs with more layers on cuda:2 than cuda:0 (previously IndexError).
        (
            [torch.device("cuda:0"), torch.device("cuda:2"), torch.device("cuda:2")],
            [(torch.device("cuda:0"), 1), (torch.device("cuda:2"), 2)],
        ),
        # Descending GPU order (previously negative-indexed into wrong segment).
        (
            [torch.device("cuda:2"), torch.device("cuda:1"), torch.device("cuda:0")],
            [
                (torch.device("cuda:2"), 1),
                (torch.device("cuda:1"), 1),
                (torch.device("cuda:0"), 1),
            ],
        ),
        # Hybrid GPU + CPU offload (previously TypeError on cpu.index is None).
        (
            [torch.device("cuda:0"), torch.device("cpu"), torch.device("cpu")],
            [(torch.device("cuda:0"), 1), (torch.device("cpu"), 2)],
        ),
        # String device stubs normalized to torch.device consistently.
        (
            ["cuda:0", "cuda:0", "cuda:2"],
            [(torch.device("cuda:0"), 2), (torch.device("cuda:2"), 1)],
        ),
    ],
)
def test_initialize_past_key_values_multi_device_topologies_have_no_aliasing(
    monkeypatch: pytest.MonkeyPatch,
    layer_devices: list[torch.device | str],
    expected_segments: list[tuple[torch.device, int]],
) -> None:
    allocated = _patch_logical_device_zeros(monkeypatch)
    model = _make_dummy_model(layer_devices)

    pkv, data_list, length_data = initialize_past_key_values(model, max_length=16)

    assert allocated == [dev for dev, _ in expected_segments]
    assert len(data_list) == len(expected_segments)
    assert [buf.shape[0] for buf in data_list] == [count * 2 for _, count in expected_segments]
    assert len(pkv) == len(layer_devices)
    assert length_data.shape == (len(layer_devices) * 2,)

    seen_ptrs = set()
    layer_cursor = 0
    for seg_idx, (_dev, count) in enumerate(expected_segments):
        seg_buf = data_list[seg_idx]
        for bias in range(count):
            for kv_idx in range(2):
                cache = pkv[layer_cursor][kv_idx]
                expected_slice = seg_buf[2 * bias + kv_idx]
                assert cache.data.data_ptr() == expected_slice.data_ptr()
                assert cache.data.data_ptr() not in seen_ptrs
                seen_ptrs.add(cache.data.data_ptr())
                sentinel = float(layer_cursor * 10 + kv_idx + 1)
                cache.cat(torch.full((1, 2, 3, 8), sentinel))
                assert int(length_data[layer_cursor * 2 + kv_idx].item()) == 3
            layer_cursor += 1

    # Verify zero silent overwrite across all layers (including revisited cuda:0 segments).
    for layer_idx in range(len(layer_devices)):
        for kv_idx in range(2):
            expected_val = float(layer_idx * 10 + kv_idx + 1)
            cache = pkv[layer_idx][kv_idx]
            assert cache.shape == (1, 2, 3, 8)
            torch.testing.assert_close(
                cache.data[:, :, :3, :], torch.full((1, 2, 3, 8), expected_val)
            )

    # Verify update_inference_inputs multi-segment compaction + zero_() reset contract.
    select_indices = torch.tensor([0, 2], dtype=torch.long)
    for seg_buf in data_list:
        tgt = seg_buf[..., select_indices, :]
        seg_buf[..., :2, :].copy_(tgt)
    length_data.fill_(2)
    for layer_idx in range(len(layer_devices)):
        for kv_idx in range(2):
            expected_val = float(layer_idx * 10 + kv_idx + 1)
            assert pkv[layer_idx][kv_idx].shape == (1, 2, 2, 8)
            torch.testing.assert_close(
                pkv[layer_idx][kv_idx].data[:, :, :2, :], torch.full((1, 2, 2, 8), expected_val)
            )

    length_data.zero_()
    assert all(pkv[i][j].shape[2] == 0 for i in range(len(layer_devices)) for j in range(2))


def test_initialize_past_key_values_cpu_and_meta_devices_without_mocks() -> None:
    """Real ``cpu`` + ``meta`` devices (both ``.index is None``) must not collide."""
    model = _make_dummy_model([torch.device("cpu"), torch.device("meta")], nested_model=False)

    pkv, data_list, length_data = initialize_past_key_values(model, max_length=12)

    assert len(data_list) == 2
    assert data_list[0].device == torch.device("cpu")
    assert data_list[1].device == torch.device("meta")
    assert pkv[0][0].data.device == torch.device("cpu")
    assert pkv[1][0].data.device == torch.device("meta")
    assert length_data.device == torch.device("cpu")
    with pytest.raises(NotImplementedError, match="meta-device KVCache"):
        pkv[1][0].cat(torch.ones((1, 2, 1, 8), device="cpu"))


# ---------------------------------------------------------------------------
# 2. KVCache.cat / KVCache.copy dim, shape, bounds & offload behavior
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 2, -2])
def test_kv_cache_cat_respects_dim_and_updates_shape(dim: int) -> None:
    backing = torch.zeros((1, 6, 6, 4), dtype=torch.float32)
    length = torch.zeros((), dtype=torch.long)
    cache = KVCache(backing, length)

    shape = [1, 6, 6, 4]
    shape[dim] = 2
    chunk1 = torch.full(shape, 1.5)
    chunk2 = torch.full(shape, 3.5)

    out1 = cache.cat(chunk1, dim=dim)
    assert tuple(out1.shape) == cache.shape
    torch.testing.assert_close(out1, chunk1)

    out2 = cache.cat(chunk2, dim=dim)
    assert tuple(out2.shape) == cache.shape
    torch.testing.assert_close(out2, torch.cat([chunk1, chunk2], dim=dim))
    assert int(cache.current_length.item()) == 4


def test_kv_cache_copy_compacts_and_rejects_invalid_bounds() -> None:
    backing = torch.zeros((1, 2, 6, 4), dtype=torch.float32)
    length = torch.zeros((), dtype=torch.long)
    cache = KVCache(backing, length)

    tokens = torch.arange(5 * 4, dtype=torch.float32).reshape(1, 1, 5, 4).expand(1, 2, 5, 4)
    cache.cat(tokens.contiguous(), dim=2)
    cache.copy(torch.tensor([2, 4], dtype=torch.long), prev_length=1, dim=2)

    assert cache.shape == (1, 2, 3, 4)
    torch.testing.assert_close(cache.data[:, :, 1, :], tokens[:, :, 2, :])
    torch.testing.assert_close(cache.data[:, :, 2, :], tokens[:, :, 4, :])

    # Negative or bool prev_length must fail closed without wrapping or corrupting length.
    for bad_prev in (-1, -3, True, 1.5):
        with pytest.raises(ValueError, match="prev_length"):
            cache.copy(torch.tensor([0, 1], dtype=torch.long), prev_length=bad_prev, dim=2)
    assert int(cache.current_length.item()) == 3

    # Capacity overflow in cat() must raise without mutating current_length.
    with pytest.raises(RuntimeError):
        cache.cat(torch.ones((1, 2, 4, 4)), dim=2)
    assert int(cache.current_length.item()) == 3

    # Negative current_length in cat() must fail closed.
    length.fill_(-1)
    with pytest.raises(ValueError, match="current_length"):
        cache.cat(torch.ones((1, 2, 1, 4)), dim=2)


def test_initialize_past_key_values_config_head_dim_and_edge_cases() -> None:
    # Explicit head_dim != hidden_size // num_attention_heads (e.g., Qwen3: 16 != 32 // 4).
    explicit_model = _make_dummy_model([torch.device("cpu")], head_dim=16, num_kv_heads=2)
    _, data_explicit, _ = initialize_past_key_values(explicit_model, max_length=10)
    assert data_explicit[0].shape == (2, 1, 2, 10, 16)

    # Explicit None and omitted attributes both fall back to hidden_size // num_attention_heads.
    for hd, nkv in [(None, None), (_UNSET, _UNSET)]:
        model = _make_dummy_model([torch.device("cpu")], head_dim=hd, num_kv_heads=nkv)
        pkv, data_list, length_data = initialize_past_key_values(model, max_length=10)
        assert len(pkv) == 1
        assert data_list[0].shape == (2, 1, 4, 10, 8)
        assert length_data.shape == (2,)

    # Zero-layer edge case must not raise IndexError on devices[0].
    empty_model = _make_dummy_model([])
    pkv0, data0, len0 = initialize_past_key_values(empty_model, max_length=10)
    assert pkv0 == []
    assert data0 == []
    assert len0.shape == (0,)

    for bad_len in (-1, True, 10.5):
        with pytest.raises(ValueError, match="max_length"):
            initialize_past_key_values(explicit_model, max_length=bad_len)
