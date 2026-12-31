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


"""The Qwen-VL target model gets 3D position ids for image tokens."""

import pytest
import torch
from transformers import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen3VLConfig,
    Qwen3VLForConditionalGeneration,
)

from angelslim.compressor.speculative.train.models.target.target_model_wrapper import (
    VLMTransformersBackend,
)

IMAGE, VIDEO, VISION_START, VISION_END = 60, 61, 62, 63
TOKENS = {
    "image_token_id": IMAGE,
    "video_token_id": VIDEO,
    "vision_start_token_id": VISION_START,
    "vision_end_token_id": VISION_END,
}
TEXT = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 32,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
}


def _qwen3_vl():
    rope = {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [4, 2, 2]}
    vision = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 16,
        "num_heads": 2,
        "out_hidden_size": 32,
        "deepstack_visual_indexes": [0],
    }
    text = {**TEXT, "head_dim": 16, "rope_parameters": rope}
    config = Qwen3VLConfig(text_config=text, vision_config=vision, **TOKENS)
    return Qwen3VLForConditionalGeneration(config), 3 * 2 * 16 * 16


def _qwen2_5_vl():
    rope = {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [4, 2, 2]}
    vision = {
        "depth": 1,
        "hidden_size": 16,
        "intermediate_size": 16,
        "num_heads": 2,
        "out_hidden_size": 32,
        "fullatt_block_indexes": [0],
    }
    text = {**TEXT, "rope_parameters": rope}
    config = Qwen2_5_VLConfig(text_config=text, vision_config=vision, **TOKENS)
    return Qwen2_5_VLForConditionalGeneration(config), 3 * 2 * 14 * 14


@pytest.mark.parametrize(
    "model_type, build", [("qwen3_vl", _qwen3_vl), ("qwen2_5_vl", _qwen2_5_vl)]
)
@pytest.mark.parametrize("method", ["get_hidden_states_and_logits", "get_aux_and_target_hiddens"])
def test_image_tokens_get_3d_position_ids(model_type, build, method):
    model, patch_dim = build()
    backend = VLMTransformersBackend("tiny")
    backend.target_model_type = model_type
    backend.model = model.eval()

    # One image of 4 x 4 patches, merged to 2 x 2 tokens, between text tokens.
    input_ids = torch.tensor([[1, 2, VISION_START, IMAGE, IMAGE, IMAGE, IMAGE, VISION_END, 3, 4]])
    outputs = getattr(backend, method)(
        input_ids,
        attention_mask=torch.ones_like(input_ids),
        pixel_values=torch.zeros(1, 16, patch_dim),
        image_grid_thw=torch.tensor([[1, 4, 4]]),
    )
    position_ids = outputs["position_ids"] if isinstance(outputs, dict) else outputs[3]

    assert position_ids[-3:, 0].tolist() == [
        [0, 1, 2, 3, 3, 3, 3, 5, 6, 7],
        [0, 1, 2, 3, 3, 4, 4, 5, 6, 7],
        [0, 1, 2, 3, 4, 3, 4, 5, 6, 7],
    ]
