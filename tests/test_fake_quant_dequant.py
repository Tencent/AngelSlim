import pytest
import torch

from angelslim.compressor.quant.core.quant_func import fake_quant_dequant


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_default_abs_max(dtype):
    x = torch.tensor([[-7, -3], [0, 2]], dtype=dtype)
    torch.testing.assert_close(fake_quant_dequant(x, bits=4), x)
    zeros = torch.zeros_like(x)
    torch.testing.assert_close(fake_quant_dequant(zeros), zeros)


@pytest.mark.parametrize("method", ["abs_max_channel_wise", "groupwise", "avg"])
def test_zero_scales_stay_finite(method):
    x = torch.tensor([[0, 0, 0, 0], [0, 0, -7, 3]], dtype=torch.float16)
    if method == "avg":
        x.zero_()
    actual = fake_quant_dequant(x, method=method, bits=4, group_size=2)
    torch.testing.assert_close(actual, x)


def test_single_row_with_one_group():
    x = torch.tensor([[0.0, -7.0, 3.0, 2.0]])
    actual = fake_quant_dequant(x, method="groupwise", bits=4, group_size=4)
    torch.testing.assert_close(actual, x)
