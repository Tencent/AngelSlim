import torch

from angelslim.compressor.quant.core.metrics import mse_loss, snr_loss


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
