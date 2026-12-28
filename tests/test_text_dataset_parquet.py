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

"""Exercise parquet text loading with CPU tensors and an offline tokenizer."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from angelslim.data.text_dataset import TextDataset


@pytest.fixture
def processor():
    vocab = {"[UNK]": 0, "[EOS]": 1, "a": 2, "b": 3}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    # Many causal LM tokenizers reuse EOS as the padding token.
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="[EOS]", pad_token="[EOS]"
    )


@pytest.fixture
def load_parquet(tmp_path, processor):
    def load(columns, max_length=6, num_samples=-1):
        path = tmp_path / "data.parquet"
        pq.write_table(pa.table(columns), path)
        return TextDataset(str(path), processor, max_length=max_length, num_samples=num_samples)

    return load


def test_padding_is_ignored_in_labels(load_parquet):
    dataset = load_parquet({"text": ["a b [EOS]"]})

    assert dataset[0]["input_ids"].tolist() == [[2, 3, 1, 1, 1, 1]]
    # The real EOS stays a target, only the padding after it is ignored.
    assert dataset[0]["labels"].tolist() == [[2, 3, 1, -100, -100, -100]]


def test_full_length_row_keeps_every_label(load_parquet):
    dataset = load_parquet({"text": ["a b a b a b a b"]})

    assert dataset[0]["labels"].tolist() == dataset[0]["input_ids"].tolist()


def test_row_without_tokens_is_skipped(load_parquet):
    dataset = load_parquet({"text": ["", "a b"]})

    assert len(dataset) == 1
    assert dataset[0]["labels"].tolist() == [[2, 3, -100, -100, -100, -100]]


def test_parquet_limit_counts_rows_with_targets(load_parquet):
    dataset = load_parquet({"text": ["", "a b", "b a"]}, num_samples=1)
    assert len(dataset) == 1
    assert dataset[0]["labels"].tolist() == [[2, 3, -100, -100, -100, -100]]


def test_applied_message_skips_padding_only_rows(tmp_path, processor):
    import json

    path = tmp_path / "chat.jsonl"
    path.write_text(
        "".join(json.dumps({"applied_message": text}) + "\n" for text in ("", "a b", "b a")),
        encoding="utf-8",
    )
    dataset = TextDataset(str(path), processor, max_length=6, num_samples=1)
    assert len(dataset) == 1
    assert dataset[0]["labels"].tolist() == [[2, 3, -100, -100, -100, -100]]


def test_labels_column_is_used_as_is(load_parquet):
    dataset = load_parquet({"text": ["a b"], "labels": [[-100, 3, 1, 1, 1, 1]]})

    assert dataset[0]["labels"].tolist() == [[-100, 3, 1, 1, 1, 1]]
