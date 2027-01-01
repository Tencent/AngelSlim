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


"""Conversations whose image tokens were cut by max_length are skipped."""

from types import SimpleNamespace

import pytest
from PIL import Image
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
    Qwen2VLImageProcessorPil,
)

from angelslim.compressor.speculative.train.data.chat_templates import ChatTemplateType
from angelslim.compressor.speculative.train.data.dataset_builder.online_dataset_builder import (
    OnlineVLMDatasetBuilder,
)

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m.role }}\n"
    "{% for c in m.content %}{% if c.type == 'image' %}<|image_pad|>{% else %}{{ c.text }}"
    "{% endif %}{% endfor %}<|im_end|>\n{% endfor %}"
)


@pytest.fixture
def processor():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(["<|im_start|>", "<|im_end|>", "<|image_pad|>"])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<|im_end|>")
    tokenizer.chat_template = CHAT_TEMPLATE
    return SimpleNamespace(
        tokenizer=tokenizer,
        image_token="<|image_pad|>",
        image_processor=Qwen2VLImageProcessorPil(),
        apply_chat_template=tokenizer.apply_chat_template,
    )


@pytest.mark.parametrize("max_length, kept", [(2048, True), (200, True), (100, False)])
def test_conversation_with_cut_image_is_skipped(processor, tmp_path, max_length, kept):
    # 280 x 280 pixels are 20 x 20 patches, merged to 100 image tokens.
    Image.new("RGB", (280, 280)).save(tmp_path / "image.png")
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(tmp_path / "image.png")},
                {"type": "text", "text": "What color?"},
            ],
        },
        {"role": "assistant", "content": [{"type": "text", "text": "Black. " * 20}]},
    ]
    builder = OnlineVLMDatasetBuilder(
        processor, max_length=max_length, chat_template_type=ChatTemplateType.QWEN3_VL
    )

    example = builder._process_single_conversation(conversation)

    assert (example is not None) is kept
    if kept:
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        assert (example["input_ids"] == image_token_id).sum() == 100
        assert example["loss_mask"].sum() > 0
