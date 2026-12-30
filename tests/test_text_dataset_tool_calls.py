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

"""Load JSONL tool-call records with CPU tensors and an offline tokenizer.

OpenAI-style records store ``"content": null`` on assistant turns that only
call a tool.
"""

import json

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from angelslim.data.text_dataset import TextDataset

CHAT_TEMPLATE = (
    "{% for m in messages %}{{ m.role }}:"
    "{% if m.content %}{{ m.content }}{% endif %}"
    "{% for call in m.tool_calls or [] %}<call>{{ call.function.name }}</call>{% endfor %}"
    "[EOS]{% endfor %}"
    "{% if add_generation_prompt %}assistant:{% endif %}"
)

USER = {"role": "user", "content": "Weather?"}
TOOL_CALL = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    ],
}
TOOL_RESULT = {"role": "tool", "tool_call_id": "1", "content": "18C"}


@pytest.fixture(params=["left", "right"])
def load_jsonl(tmp_path, request):
    vocab = {char: i for i, char in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    processor = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="[EOS]", pad_token="[PAD]"
    )
    processor.chat_template = CHAT_TEMPLATE
    processor.padding_side = request.param

    def load(*conversations):
        """Return the (full text, supervised text) pair of every sample."""
        path = tmp_path / "data.jsonl"
        path.write_text("\n".join(json.dumps({"messages": m}) for m in conversations))
        dataset = TextDataset(str(path), processor, max_length=256, is_sft_data=True)
        return [
            (
                processor.decode(sample["input_ids"][sample["attention_mask"] == 1]),
                processor.decode(sample["input_ids"][sample["labels"] != -100]),
            )
            for sample in dataset
        ]

    return load


def test_null_content_tool_call_in_history(load_jsonl):
    answer = {"role": "assistant", "content": "It is 18C."}

    assert load_jsonl([USER, TOOL_CALL, TOOL_RESULT, answer]) == [
        (
            "user:Weather?[EOS]assistant:<call>get_weather</call>[EOS]"
            "tool:18C[EOS]assistant:It is 18C.[EOS]",
            "It is 18C.[EOS]",
        )
    ]


def test_null_content_tool_call_is_supervised(load_jsonl):
    assert load_jsonl([USER, TOOL_CALL]) == [
        (
            "user:Weather?[EOS]assistant:<call>get_weather</call>[EOS]",
            "<call>get_weather</call>[EOS]",
        )
    ]


def test_null_content_tool_call_is_kept_in_thinking_data(load_jsonl):
    answer = {"role": "assistant", "content": "<think>ok</think>It is 18C."}

    assert load_jsonl([USER, TOOL_CALL, TOOL_RESULT, answer]) == [
        (
            "user:Weather?[EOS]assistant:<call>get_weather</call>[EOS]"
            "tool:18C[EOS]assistant:<think>ok</think>It is 18C.[EOS]",
            "<think>ok</think>It is 18C.[EOS]",
        )
    ]


def test_plain_thinking_data_is_unchanged(load_jsonl):
    answer = {"role": "assistant", "content": "<think>ok</think>Sunny."}

    assert load_jsonl([USER, answer]) == [
        (
            "<｜User｜>Weather?<｜Assistant｜><think>ok</think>Sunny.[EOS]",
            "<think>ok</think>Sunny.[EOS]",
        )
    ]
