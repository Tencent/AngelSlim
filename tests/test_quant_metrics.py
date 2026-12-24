from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from angelslim.compressor.quant.core.metrics import LossFilter, mse_loss, snr_loss


@pytest.mark.parametrize("pad_token_id", [0, None])
def test_loss_filter_excludes_ignored_next_token_labels(pad_token_id):
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=pad_token_id))
    labels = torch.tensor([[1, 2, 0, -100]])
    logits = torch.tensor([[1.0, 0, 0], [0, 2.0, 0], [1.0, 0, 0], [0, 0, 0]])
    loss = F.cross_entropy(logits, labels.flatten(), reduction="none")
    actual = LossFilter(processor).filter_loss(loss, labels, custom_filter_tokens=[2])
    expected = loss[[0]] if pad_token_id == 0 else loss[[0, 2]]
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("flat_loss", [True, False])
def test_loss_filter_preserves_order_for_strided_batches(flat_loss):
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    labels = torch.tensor([[9, 1, 2, 0], [9, 3, -100, 4]])[:, 1:]
    losses = torch.arange(8.0, requires_grad=True)
    loss = losses.view(2, 4)[:, :-1]
    assert not labels.is_contiguous()
    assert not loss.is_contiguous()
    if flat_loss:
        loss = loss.flatten()

    result = LossFilter(processor).filter_loss(loss, labels, custom_filter_tokens=[2])
    torch.testing.assert_close(result, torch.tensor([0.0, 4.0, 6.0]))
    result.sum().backward()
    torch.testing.assert_close(losses.grad, torch.tensor([1.0, 0, 0, 0, 1, 0, 1, 0]))


def test_loss_filter_reports_no_supervised_tokens():
    processor = SimpleNamespace(tokenizer=SimpleNamespace(pad_token_id=0))
    labels = torch.tensor([[0, 151654, -100]])
    with pytest.raises(ValueError, match="All tokens"):
        LossFilter(processor).filter_loss(torch.zeros(3), labels, model_type="QwenVL")


def test_mse_half_outlier_does_not_overflow_before_averaging():
    pred = torch.zeros(1024, dtype=torch.float16)
    pred[0] = 300
    target = torch.zeros_like(pred)
    for reduction in ("mean", "sum", "none"):
        expected = mse_loss(pred.float(), target.float(), reduction)
        torch.testing.assert_close(mse_loss(pred, target, reduction).float(), expected)


def test_snr_half_signal_power_does_not_overflow():
    target = torch.full((2, 1024), 10.0, dtype=torch.float16)
    pred = target - 1
    for reduction in ("mean", "sum", "none"):
        expected = snr_loss(pred.float(), target.float(), reduction)
        torch.testing.assert_close(snr_loss(pred, target, reduction).float(), expected)


def test_double_inputs_retain_precision():
    values = torch.ones(4, dtype=torch.float64)
    for loss in (mse_loss, snr_loss):
        assert loss(values, values).dtype == torch.float64
