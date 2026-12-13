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

from angelslim.compressor.quant.core.quant_func import pseudo_quantize_tensor
from angelslim.compressor.quant.modules.awq.auto_clip import AutoLayerClip

CO, CI, GROUP = 128, 256, 128


def _weights_and_inputs(n_tokens):
    torch.manual_seed(0)
    w = torch.randn(CO, CI) * 0.02 + 0.01
    w[:, :5] += 0.3  # outlier input channels, as AWQ sees after scaling
    x = torch.randn(1, n_tokens, CI)
    x[..., :5] *= 3
    return w, x


def _clip(w, max_val):
    return torch.clamp(w.reshape(*max_val.shape[:2], -1), -max_val, max_val).reshape(w.shape)


def _output_err(w_q, w, x):
    return ((x @ w_q.t() - x @ w.t()) ** 2).mean().item()


def test_awq_auto_clip_never_worse_than_no_clip_for_zero_point_quant():
    # 1024 tokens == n_sample_token, so the search sees exactly these tokens.
    w, x = _weights_and_inputs(1024)
    clip = AutoLayerClip(weight_bits=4, group_size=GROUP, merge_samples=True, zero_point=True)
    max_val = clip._auto_clip_layer(w.clone(), x.clone(), oc_batch_size=128)

    # AWQ applies the clip and then quantizes with zero point (awq.py _apply_quant).
    no_clip = pseudo_quantize_tensor(w.clone(), w_bit=4, zero_point=True, q_group_size=GROUP)
    clipped = pseudo_quantize_tensor(
        _clip(w, max_val), w_bit=4, zero_point=True, q_group_size=GROUP
    )
    # "No clipping" is one of the search candidates, so the chosen clip can
    # never be worse than it for the quantizer that is actually applied.
    assert _output_err(clipped, w, x) <= _output_err(no_clip, w, x)


def test_awq_auto_clip_with_fewer_tokens_than_n_sample_token():
    w, x = _weights_and_inputs(300)
    clip = AutoLayerClip(weight_bits=4, group_size=GROUP, merge_samples=True)
    max_val = clip._auto_clip_layer(w.clone(), x.clone(), oc_batch_size=128)
    assert max_val.shape == (CO, CI // GROUP, 1)
    assert torch.isfinite(max_val).all()
