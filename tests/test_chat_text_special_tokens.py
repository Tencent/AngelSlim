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


"""Chat-templated text gets no second BOS when the tokenizer also adds one."""

import json

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from angelslim.compressor.speculative.train.data.chat_templates import ChatTemplateType
from angelslim.compressor.speculative.train.data.dataset_builder.online_dataset_builder import (
    OnlineLLMDatasetBuilder,
)
from angelslim.data.text_dataset import TextDataset

CHAT_TEMPLATE = (
    "{{ bos_token }}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
    "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello"},
]
TEXT = (
    "<bos><|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
    "<|im_start|>assistant\nHello<|im_end|>\n"
)


@pytest.fixture
def builder():
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    special = ["<bos>", "<|im_start|>", "<|im_end|>"]
    backend = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    backend.decoder = decoders.ByteLevel()
    backend.add_special_tokens(special)
    backend.post_processor = processors.TemplateProcessing(
        single="<bos> $A", special_tokens=[("<bos>", backend.token_to_id("<bos>"))]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<bos>", pad_token="<|im_end|>"
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    return OnlineLLMDatasetBuilder(tokenizer, chat_template_type=ChatTemplateType.QWEN3)


@pytest.mark.parametrize("record", [{"messages": MESSAGES}, {"applied_message": TEXT}])
def test_jsonl_calibration_text(builder, tmp_path, record):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(record))

    (sample,) = TextDataset(str(path), builder.tokenizer, max_length=256, is_sft_data=True)

    assert builder.tokenizer.decode(sample["input_ids"][sample["attention_mask"] == 1]) == TEXT
    if "messages" in record:
        supervised = sample["input_ids"][sample["labels"] != -100]
        assert builder.tokenizer.decode(supervised) == "Hello<|im_end|>\n"


def test_online_draft_training_text(builder):
    sample = builder._process_single_conversation(MESSAGES)

    assert builder.tokenizer.decode(sample["input_ids"][0]) == TEXT


def test_online_draft_training_text_with_a_python_tokenizer(builder, monkeypatch):
    monkeypatch.setattr(type(builder.tokenizer), "is_fast", False)

    sample = builder._process_single_conversation(MESSAGES)

    assert builder.tokenizer.decode(sample["input_ids"][0]) == TEXT
