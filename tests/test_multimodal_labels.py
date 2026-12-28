from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from angelslim.compressor.quant.core.metrics import LossFilter
from angelslim.data.multimodal_dataset import MultiModalDataset


def make_labels(ids, mask):
    inputs = {"input_ids": torch.tensor(ids)}
    if mask is not None:
        inputs["attention_mask"] = torch.tensor(mask)
    processor = Mock()
    processor.apply_chat_template.return_value = inputs
    dataset = SimpleNamespace(
        model_name="Qwen3VL", quant_algo="int4_gptq", max_length=5, processor=processor, data=[]
    )
    MultiModalDataset._process_and_append(dataset, [])
    return dataset.data[0]["labels"]


@pytest.mark.parametrize("padding", ["left", "right"])
def test_padding_does_not_affect_mean_next_token_loss(padding):
    tokens, mask = [1, 2, 3], [1, 1, 1]
    if padding == "left":
        tokens, mask = [0, 0] + tokens, [0, 0] + mask
    else:
        tokens, mask = tokens + [0, 0], mask + [0, 0]
    labels = make_labels([tokens], [mask])
    values = [0.0, 0.0, 2.0, 4.0, 0.0] if padding == "left" else [2.0, 4.0, 0.0, 0.0, 0.0]
    losses = torch.tensor([values])
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=None))
    actual = LossFilter(processor).filter_loss(losses, labels)
    torch.testing.assert_close(actual, torch.tensor([2.0, 4.0]))


def test_conditional_labels_follow_both_sides_of_the_prediction():
    labels = make_labels([[1, 2, 3, 4, 5]], [[True, True, False, True, True]])
    assert labels.tolist() == [[2, -100, -100, 5, -100]]


def test_missing_mask_keeps_the_original_shift():
    assert make_labels([[1, 2, 3]], None).tolist() == [[2, 3, -100]]
