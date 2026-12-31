"""Local calibration inputs should count JSON records, not spacer lines."""

import json
from unittest.mock import Mock

import pytest
import torch

from angelslim.data import (
    MultiModalDataset,
    OmniDataset,
    Text2ImageDataset,
    TextDataset,
)
from angelslim.data.audio_dataset import AudioDataset


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
@pytest.mark.parametrize(
    "loader", [AudioDataset, MultiModalDataset, OmniDataset, TextDataset, Text2ImageDataset]
)
def test_local_jsonl_record_limit(loader, encoding, tmp_path, monkeypatch):
    path = tmp_path / "inputs.jsonl"
    row = json.dumps(
        {
            "input": "你好",
            "applied_message": "你好",
            "messages": [{"role": "user", "content": "你好"}],
            "audio_path": "sample.wav",
            "question": "你好",
            "answer": "hello",
        },
        ensure_ascii=False,
    )
    path.write_text(f"\n{row}\n \t\n{row}\ninvalid\n", encoding=encoding)

    if loader is Text2ImageDataset:
        settings = dict(
            seed=0,
            height=64,
            width=64,
            guidance_scale=1,
            num_inference_steps=2,
            max_sequence_length=16,
        )
        dataset = loader(str(path), num_samples=2, inference_settings=settings)
        assert [item["input"] for item in dataset.data] == ["你好", "你好"]
    elif loader is TextDataset:
        processor = Mock(
            return_value={"input_ids": torch.ones(1, 2), "attention_mask": torch.ones(1, 2)}
        )
        dataset = loader(str(path), processor, num_samples=2)
        assert processor.call_args[1]["text"] == ["你好"]
    else:

        def append(self, messages, *args):
            self.data.append(messages)

        monkeypatch.setattr(loader, "_process_and_append", append)
        dataset = loader(None, data_source=str(path), num_samples=2)
        assert "你好" in str(dataset.data)
    assert len(dataset) == 2


@pytest.mark.parametrize("model_name", ["Qwen3VL", "HunyuanVL"])
def test_multimodal_text_followup_keeps_the_image_turn(tmp_path, monkeypatch, model_name):
    path = tmp_path / "dialog.jsonl"
    turns = [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": [{"type": "image", "image": "sample.png"}]},
        {"role": "assistant", "content": "A mountain."},
        {"role": "user", "content": "What color is it?"},
    ]
    path.write_text(json.dumps({"messages": turns}) + "\n", encoding="utf-8")

    def capture(self, messages, tools):
        self.data.append(messages)

    monkeypatch.setattr(MultiModalDataset, "_process_and_append", capture)
    dataset = MultiModalDataset(None, data_source=str(path), model_name=model_name)
    assert len(dataset) == 1
    messages = dataset.data[0]
    assert messages[1]["content"][0]["image"] == str(tmp_path / "images" / "sample.png")
    assert messages[3]["content"] == [{"type": "text", "text": "What color is it?"}]
    assert messages[2]["content"] == "A mountain."


def test_malformed_nonblank_json_is_reported(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text("not JSON\n", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        TextDataset(str(path), None)
