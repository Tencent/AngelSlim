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

"""CPU-only unit tests for unified speculative embedding loading (#173)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from huggingface_hub.utils import EntryNotFoundError, LocalEntryNotFoundError
from safetensors.torch import save_file
from torch import nn

from angelslim.compressor.speculative.inference.models.eagle3.draft.base_model import (
    BaseEagle3Drafter,
)
from angelslim.compressor.speculative.train.models.draft.base_model import (
    Eagle3BaseDraftModel,
)
from angelslim.compressor.speculative.utils import load_embed_weights_from_pretrained
from angelslim.compressor.speculative.utils import util as speculative_util

VOCAB_SIZE = 12
HIDDEN_SIZE = 8


class _DummyTrainDraftModel(Eagle3BaseDraftModel):
    def __init__(self, vocab_size: int = VOCAB_SIZE, hidden_size: int = HIDDEN_SIZE):
        nn.Module.__init__(self)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)

    def compute_logits(self, input_ids, attention_mask):
        raise NotImplementedError

    def encode_layers(self, input_ids, attention_mask):
        raise NotImplementedError

    def combine_hidden_states(self, hidden_states):
        raise NotImplementedError

    def embed_input_ids(self, input_ids):
        return self.embed_tokens(input_ids)


class _DummyDrafter(BaseEagle3Drafter):
    def forward(self, *args, **kwargs):
        raise NotImplementedError


def _make_drafter_config(vocab_size: int = VOCAB_SIZE, hidden_size: int = HIDDEN_SIZE):
    return SimpleNamespace(
        pad_token_id=0,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        draft_vocab_size=vocab_size,
    )


def _make_weight(seed: int, vocab_size: int = VOCAB_SIZE, hidden_size: int = HIDDEN_SIZE):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn((vocab_size, hidden_size), generator=gen, dtype=torch.float32)


def _forbid_hub_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args, **kwargs):
        raise AssertionError(f"Unexpected HuggingFace Hub call: args={args}, kwargs={kwargs}")

    monkeypatch.setattr(speculative_util, "hf_hub_download", _fail)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", _fail)
    monkeypatch.setattr("huggingface_hub.snapshot_download", _fail)


def test_single_shard_safetensors_local_no_hub_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _forbid_hub_calls(monkeypatch)
    expected = _make_weight(1)
    save_file(
        {"model.embed_tokens.weight": expected.to(torch.bfloat16)},
        tmp_path / "model.safetensors",
    )

    loaded = load_embed_weights_from_pretrained(tmp_path, expected_shape=(VOCAB_SIZE, HIDDEN_SIZE))
    assert loaded.dtype == torch.float32
    assert torch.allclose(loaded, expected.to(torch.bfloat16).float())

    train_model = _DummyTrainDraftModel()
    train_model.load_embed_weights(str(tmp_path), "model.embed_tokens.weight")
    assert torch.allclose(train_model.embed_tokens.weight, loaded)

    drafter = _DummyDrafter(_make_drafter_config(), load_emb=True, path=str(tmp_path))
    assert torch.allclose(drafter.embed_tokens.weight, loaded)
    assert not drafter.embed_tokens.weight.requires_grad


def test_probe_order_index_before_single_shard_and_header_scan_before_bin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _forbid_hub_calls(monkeypatch)
    # 1) model.safetensors.index.json beats model.safetensors
    dir_indexed = tmp_path / "indexed"
    dir_indexed.mkdir()
    w_index = _make_weight(10)
    w_single = _make_weight(11)
    save_file(
        {"model.embed_tokens.weight": w_index},
        dir_indexed / "model-00001-of-00002.safetensors",
    )
    save_file({"model.embed_tokens.weight": w_single}, dir_indexed / "model.safetensors")
    (dir_indexed / "model.safetensors.index.json").write_text(
        json.dumps(
            {"weight_map": {"model.embed_tokens.weight": "model-00001-of-00002.safetensors"}}
        ),
        encoding="utf-8",
    )
    assert torch.allclose(load_embed_weights_from_pretrained(dir_indexed), w_index)

    # 2) header-scanned *.safetensors beats pytorch_model.bin
    dir_scan = tmp_path / "scan"
    dir_scan.mkdir()
    w_scan = _make_weight(12)
    w_bin = _make_weight(13)
    save_file({"other.weight": torch.zeros(2, 2)}, dir_scan / "shard-00001.safetensors")
    save_file({"model.embed_tokens.weight": w_scan}, dir_scan / "shard-00002.safetensors")
    torch.save({"model.embed_tokens.weight": w_bin}, dir_scan / "pytorch_model.bin")
    assert torch.allclose(load_embed_weights_from_pretrained(dir_scan), w_scan)


def test_pytorch_bin_sharded_and_single_use_cpu_weights_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _forbid_hub_calls(monkeypatch)
    real_torch_load = torch.load
    load_kwargs_seen = []

    def _spy_torch_load(*args, **kwargs):
        load_kwargs_seen.append(dict(kwargs))
        return real_torch_load(*args, **kwargs)

    monkeypatch.setattr(speculative_util.torch, "load", _spy_torch_load)

    # Sharded pytorch_model.bin.index.json
    dir_sharded = tmp_path / "bin_sharded"
    dir_sharded.mkdir()
    w_sharded = _make_weight(20)
    torch.save({"model.embed_tokens.weight": w_sharded}, dir_sharded / "pytorch_model-00001.bin")
    (dir_sharded / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": "pytorch_model-00001.bin"}}),
        encoding="utf-8",
    )
    assert torch.allclose(load_embed_weights_from_pretrained(dir_sharded), w_sharded)

    # Single-shard pytorch_model.bin
    dir_single = tmp_path / "bin_single"
    dir_single.mkdir()
    w_single = _make_weight(21)
    torch.save({"model.embed_tokens.weight": w_single}, dir_single / "pytorch_model.bin")
    drafter = _DummyDrafter(_make_drafter_config(), load_emb=True, path=str(dir_single))
    assert torch.allclose(drafter.embed_tokens.weight, w_single)

    assert len(load_kwargs_seen) == 2
    for kw in load_kwargs_seen:
        assert kw.get("map_location") == "cpu"
        assert kw.get("weights_only") is True


@pytest.mark.parametrize(
    "vlm_key",
    [
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
    ],
)
def test_vlm_fallback_keys_load_in_train_and_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vlm_key: str
):
    _forbid_hub_calls(monkeypatch)
    expected = _make_weight(30)
    save_file({vlm_key: expected}, tmp_path / "model.safetensors")

    train_model = _DummyTrainDraftModel()
    train_model.load_embed_weights(str(tmp_path), "model.embed_tokens.weight")
    assert torch.allclose(train_model.embed_tokens.weight, expected)

    drafter = _DummyDrafter(_make_drafter_config(), load_emb=True, path=str(tmp_path))
    assert torch.allclose(drafter.embed_tokens.weight, expected)


def test_tied_lm_head_fallback_requires_config_tie_word_embeddings_true(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _forbid_hub_calls(monkeypatch)
    expected = _make_weight(31)
    save_file({"lm_head.weight": expected}, tmp_path / "model.safetensors")

    # Missing config.json -> KeyError
    with pytest.raises(KeyError):
        load_embed_weights_from_pretrained(tmp_path)

    # tie_word_embeddings=False -> KeyError
    (tmp_path / "config.json").write_text(
        json.dumps({"tie_word_embeddings": False}), encoding="utf-8"
    )
    with pytest.raises(KeyError):
        load_embed_weights_from_pretrained(tmp_path)

    # tie_word_embeddings=True -> loads lm_head.weight for default key only
    (tmp_path / "config.json").write_text(
        json.dumps({"tie_word_embeddings": True}), encoding="utf-8"
    )
    assert torch.allclose(load_embed_weights_from_pretrained(tmp_path), expected)

    # Composite VLM config (e.g. Qwen3VL/Qwen2Audio) with text_config.tie_word_embeddings=True
    (tmp_path / "config.json").write_text(
        json.dumps({"tie_word_embeddings": False, "text_config": {"tie_word_embeddings": True}}),
        encoding="utf-8",
    )
    assert torch.allclose(load_embed_weights_from_pretrained(tmp_path), expected)

    (tmp_path / "config.json").write_text(
        json.dumps({"tie_word_embeddings": None, "text_config": {"tie_word_embeddings": True}}),
        encoding="utf-8",
    )
    assert torch.allclose(load_embed_weights_from_pretrained(tmp_path), expected)

    # Explicit non-default key must NOT fall back to lm_head.weight
    with pytest.raises(KeyError):
        load_embed_weights_from_pretrained(tmp_path, embed_weight_key="custom.embed.weight")


@pytest.mark.parametrize(
    "missing_path",
    [
        "/nonexistent/angelslim/model_dir",
        "./nonexistent_relative_dir",
        "../nonexistent_parent_dir",
        "nested/local/model_dir",
        "missing_trailing_slash/",
        "   ",
        " /missing",
        "my models/qwen",
        "C:/nonexistent/model_dir",
        "D:\\nonexistent\\model_dir",
        Path("nonexistent_path_object"),
    ],
)
def test_missing_local_paths_raise_file_not_found_without_hub_calls(
    monkeypatch: pytest.MonkeyPatch, missing_path
):
    _forbid_hub_calls(monkeypatch)
    with pytest.raises(FileNotFoundError):
        load_embed_weights_from_pretrained(missing_path)


@pytest.mark.parametrize(
    "unsafe_shard",
    [
        "../outside.safetensors",
        "subdir/../../outside.safetensors",
        "/abs/outside.safetensors",
        "C:/outside.safetensors",
        "   ",
    ],
)
def test_index_weight_map_rejects_unsafe_shard_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unsafe_shard: str
):
    _forbid_hub_calls(monkeypatch)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.embed_tokens.weight": unsafe_shard}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_embed_weights_from_pretrained(tmp_path)


def test_corrupt_index_json_propagates_immediately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _forbid_hub_calls(monkeypatch)
    save_file({"model.embed_tokens.weight": _make_weight(40)}, tmp_path / "model.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text("{corrupt json", encoding="utf-8")

    with pytest.raises(json.JSONDecodeError):
        load_embed_weights_from_pretrained(tmp_path)

    train_model = _DummyTrainDraftModel()
    with pytest.raises(json.JSONDecodeError):
        train_model.load_embed_weights(str(tmp_path), "model.embed_tokens.weight")

    drafter = _DummyDrafter(_make_drafter_config(), load_emb=False)
    with pytest.raises(json.JSONDecodeError):
        drafter.load_embed(str(tmp_path))

    # Also verify corrupt pytorch_model.bin.index.json propagates
    dir_bin = tmp_path / "corrupt_bin_idx"
    dir_bin.mkdir()
    torch.save({"model.embed_tokens.weight": _make_weight(41)}, dir_bin / "pytorch_model.bin")
    (dir_bin / "pytorch_model.bin.index.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_embed_weights_from_pretrained(dir_bin)


def test_missing_key_propagates_key_error_without_silent_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _forbid_hub_calls(monkeypatch)
    # Valid safetensors index lacking key MUST raise KeyError, NOT fall back to pytorch_model.bin
    dir_idx = tmp_path / "idx_missing_key"
    dir_idx.mkdir()
    save_file({"other.weight": torch.zeros(2, 2)}, dir_idx / "shard.safetensors")
    (dir_idx / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"other.weight": "shard.safetensors"}}),
        encoding="utf-8",
    )
    torch.save({"model.embed_tokens.weight": _make_weight(50)}, dir_idx / "pytorch_model.bin")
    with pytest.raises(KeyError):
        load_embed_weights_from_pretrained(dir_idx)

    # Valid single-shard safetensors lacking key MUST raise KeyError
    dir_single = tmp_path / "single_missing_key"
    dir_single.mkdir()
    save_file({"other.weight": torch.zeros(2, 2)}, dir_single / "model.safetensors")
    with pytest.raises(KeyError):
        load_embed_weights_from_pretrained(dir_single)


@pytest.mark.parametrize(
    "bad_tensor",
    [
        torch.randn(VOCAB_SIZE + 1, HIDDEN_SIZE),  # wrong vocab dim
        torch.randn(1, HIDDEN_SIZE),  # broadcastable 2D mismatch must still fail
        torch.randn(VOCAB_SIZE * HIDDEN_SIZE),  # 1D tensor
        torch.randn(1, VOCAB_SIZE, HIDDEN_SIZE),  # 3D tensor
    ],
)
def test_shape_mismatch_and_non_2d_propagate_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_tensor: torch.Tensor
):
    _forbid_hub_calls(monkeypatch)
    save_file({"model.embed_tokens.weight": bad_tensor}, tmp_path / "model.safetensors")

    train_model = _DummyTrainDraftModel()
    before_train = train_model.embed_tokens.weight.detach().clone()
    with pytest.raises(ValueError):
        train_model.load_embed_weights(str(tmp_path), "model.embed_tokens.weight")
    assert torch.equal(train_model.embed_tokens.weight, before_train)

    drafter = _DummyDrafter(_make_drafter_config(), load_emb=False)
    before_drafter = drafter.embed_tokens.weight.detach().clone()
    with pytest.raises(ValueError):
        drafter.load_embed(str(tmp_path))
    assert torch.equal(drafter.embed_tokens.weight, before_drafter)


@pytest.mark.parametrize(
    "missing_exc_cls",
    [EntryNotFoundError, LocalEntryNotFoundError],
)
def test_hub_repo_fallback_on_missing_index_and_propagates_other_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, missing_exc_cls
):
    expected = _make_weight(60)
    cached_single = tmp_path / "cached_model.safetensors"
    save_file({"model.language_model.embed_tokens.weight": expected}, cached_single)
    requested_files = []

    def _fake_hf_hub_download(repo_id: str, filename: str):
        requested_files.append((repo_id, filename))
        if filename == "model.safetensors.index.json":
            raise missing_exc_cls(f"Missing {filename}")
        if filename == "model.safetensors":
            return str(cached_single)
        raise missing_exc_cls(f"Unexpected {filename}")

    monkeypatch.setattr(speculative_util, "hf_hub_download", _fake_hf_hub_download)
    loaded = load_embed_weights_from_pretrained(
        "Qwen/Qwen2-VL-2B-Instruct", expected_shape=(VOCAB_SIZE, HIDDEN_SIZE)
    )
    assert torch.allclose(loaded, expected)
    assert requested_files == [
        ("Qwen/Qwen2-VL-2B-Instruct", "model.safetensors.index.json"),
        ("Qwen/Qwen2-VL-2B-Instruct", "model.safetensors"),
    ]

    # Non-missing Hub errors (e.g. network/auth failures) must propagate immediately
    def _failing_hf_hub_download(repo_id: str, filename: str):
        raise RuntimeError("transient network failure")

    monkeypatch.setattr(speculative_util, "hf_hub_download", _failing_hf_hub_download)
    with pytest.raises(RuntimeError, match="transient network failure"):
        load_embed_weights_from_pretrained("Qwen/Qwen2-VL-2B-Instruct")


def test_helper_signatures_and_cosyvoice3_override_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _forbid_hub_calls(monkeypatch)
    # 1) Eagle3BaseDraftModel helper signatures return None on absent format & Tensor when present
    dir_bin = tmp_path / "only_bin"
    dir_bin.mkdir()
    w_bin = _make_weight(70)
    torch.save({"model.embed_tokens.weight": w_bin}, dir_bin / "pytorch_model.bin")
    train_model = _DummyTrainDraftModel()
    assert train_model._load_from_safetensors(str(dir_bin)) is None
    loaded_bin = train_model._load_from_pytorch_bin(str(dir_bin))
    assert loaded_bin is not None and torch.allclose(loaded_bin, w_bin)

    # 2) BaseEagle3Drafter helper methods work directly
    dir_st = tmp_path / "only_st"
    dir_st.mkdir()
    w_st = _make_weight(71)
    save_file({"model.embed_tokens.weight": w_st}, dir_st / "model.safetensors")
    drafter = _DummyDrafter(_make_drafter_config(), load_emb=False)
    drafter._load_safetensors_embed(str(dir_st))
    assert torch.allclose(drafter.embed_tokens.weight, w_st)
    drafter._load_pytorch_embed(str(dir_bin))
    assert torch.allclose(drafter.embed_tokens.weight, w_bin)

    # 3) Subclass override of load_embed (e.g., CosyVoice3Llama3Eagle3Drafter) is preserved
    called_paths = []

    class _CosyVoiceOverrideDrafter(_DummyDrafter):
        def load_embed(self, path: str) -> None:
            called_paths.append(path)
            with torch.no_grad():
                self.embed_tokens.weight.fill_(3.25)

    custom_drafter = _CosyVoiceOverrideDrafter(
        _make_drafter_config(), load_emb=True, path="/custom/cosyvoice3"
    )
    assert called_paths == ["/custom/cosyvoice3"]
    assert torch.all(custom_drafter.embed_tokens.weight == 3.25)
