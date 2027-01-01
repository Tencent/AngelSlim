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

import torch


def _upcast_low_precision_float(tensor: torch.Tensor) -> torch.Tensor:
    """Upcast non-FP32/FP64 floating tensors (FP16/BF16/FP8) to FP32."""
    if tensor.is_floating_point() and tensor.dtype not in (torch.float32, torch.float64):
        return tensor.float()
    return tensor


def mse_loss(y_pred: torch.Tensor, y_real: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    if y_pred.shape != y_real.shape:
        raise ValueError(
            f"Can not compute mse loss for tensors with different shape. "
            f"({y_pred.shape} and {y_real.shape})"
        )

    # Upcast low-precision floating dtypes (FP16/BF16/FP8) before squaring to
    # avoid FP16/FP8 overflow and BF16 7-bit mantissa absorption in reductions.
    y_pred = _upcast_low_precision_float(y_pred)
    y_real = _upcast_low_precision_float(y_real)
    mse = (y_pred - y_real) ** 2

    if reduction == "mean":
        return torch.mean(mse)
    elif reduction == "sum":
        return torch.sum(mse)
    elif reduction == "none":
        return mse
    else:
        raise ValueError("Unsupported reduction method.")


def snr_loss(y_pred: torch.Tensor, y_real: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """
    Compute SNR between y_pred(tensor) and y_real(tensor)

    SNR can be calcualted as following equation:

        SNR(pred, real) = (pred - real) ^ 2 / (real) ^ 2

    if x and y are matrixs, SNR error over matrix should be the
    mean value of SNR error over all elements.

        SNR(pred, real) = mean((pred - real) ^ 2 / (real) ^ 2)
    Args:
        y_pred (torch.Tensor): _description_
        y_real (torch.Tensor): _description_
        reduction (str, optional): _description_. Defaults to 'mean'.
    Raises:
        ValueError: _description_
        ValueError: _description_
    Returns:
        torch.Tensor: _description_
    """
    if y_pred.shape != y_real.shape:
        raise ValueError(
            f"Can not compute snr loss for tensors with different shape. "
            f"({y_pred.shape} and {y_real.shape})"
        )
    reduction = str(reduction).lower()

    if y_pred.ndim == 1:
        y_pred = y_pred.unsqueeze(0)
        y_real = y_real.unsqueeze(0)

    y_pred = y_pred.flatten(start_dim=1)
    y_real = y_real.flatten(start_dim=1)

    # Both the squares and the sums of signal and noise need the wider range.
    y_pred = _upcast_low_precision_float(y_pred)
    y_real = _upcast_low_precision_float(y_real)
    noise_power = torch.pow(y_pred - y_real, 2).sum(dim=-1)
    signal_power = torch.pow(y_real, 2).sum(dim=-1)
    snr = (noise_power) / (signal_power + 1e-7)

    if reduction == "mean":
        return torch.mean(snr)
    elif reduction == "sum":
        return torch.sum(snr)
    elif reduction == "none":
        return snr
    else:
        raise ValueError("Unsupported reduction method.")


class LossFilter:
    def __init__(self, processor, model_config=None):
        self.processor = processor
        self.model_config = model_config or {}
        self.filter_tokens_map = {
            "QwenVL": [151643, 151654, 151655, 151656],
            "Qwen3VL": [151643, 151654, 151655, 151656],
            "HunyuanVL": [120000, 120020, 120118, 120119, 120120, 120121],
            "Qwen3_5": [248044, 248055, 248056, 248057, 248076],
            "default": [],  # default: do not filter any tokens
        }

    def get_filter_tokens(self, model_type=None):
        """Get the filter token for a specific model type"""
        if model_type and model_type in self.filter_tokens_map:
            return self.filter_tokens_map[model_type]
        return self.filter_tokens_map["default"]

    def filter_loss(self, loss, labels, model_type=None, custom_filter_tokens=None):
        """
        Filter loss corresponding to specific tokens

        Args:
            loss: precomputed loss, shape same as labels
            labels: target labels
            model_type: model type
            custom_filter_tokens: custom filter tokens, will override preset values

        Returns:
            Per-token losses for the remaining labels.
        """
        # Get the list of tokens to filter
        if custom_filter_tokens is not None:
            filter_tokens = custom_filter_tokens
        else:
            filter_tokens = self.get_filter_tokens(model_type)

        # Shifted batches can be strided slices of the original sequences.
        loss_flat = loss.reshape(-1)
        labels_flat = labels.reshape(-1)

        # Cross-entropy returns zero at ignored next-token labels. Exclude
        # those positions from the denominator when callers average the loss.
        valid_mask = labels_flat != -100
        pad_token_id = self.processor.tokenizer.pad_token_id
        if pad_token_id is not None:
            valid_mask &= labels_flat != pad_token_id

        # Exclude special tokens that need to be filtered
        for token_id in filter_tokens:
            valid_mask = valid_mask & (labels_flat != token_id)

        # Keep only loss for valid tokens
        filtered_loss = loss_flat[valid_mask]

        if not filtered_loss.numel():
            raise ValueError("All tokens have been filtered, check your filter configuration")

        return filtered_loss
