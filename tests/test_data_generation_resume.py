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

"""Exercise resuming the speculative data generation with an offline client."""

import json
from argparse import Namespace

import pytest

from angelslim.compressor.speculative.train.data import data_generation


@pytest.fixture
def generate(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    output_dir = tmp_path / "output"
    monkeypatch.setattr(data_generation, "OpenAIClientPool", lambda **kwargs: None)

    def run(ids, failed=(), saved=None):
        """Run the work flow and return the saved ids and the requested ids."""
        rows = [
            {
                "id": row_id,
                "conversations": [
                    {"from": "human", "value": f"question {row_id}"},
                    {"from": "gpt", "value": "old answer"},
                ],
            }
            for row_id in ids
        ]
        (input_dir / "data.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        output_path = output_dir / f"data_0-{len(ids)}.jsonl"
        if saved is not None:
            output_dir.mkdir(exist_ok=True)
            output_path.write_text(saved)

        requested = []

        def generate_conversation(self, messages, id, idx):
            requested.append(id)
            return None if id in failed else {"id": id, "conversations": messages}

        monkeypatch.setattr(
            data_generation.DataGenerator, "generate_conversation", generate_conversation
        )
        data_generation.data_generation_work_flow(
            Namespace(
                data_name_or_path=str(input_dir),
                output_dir=str(output_dir),
                data_format="sharegpt",
                data_shard_size=50000,
                base_port=6000,
                max_clients=1,
                max_tokens=8,
                num_threads=2,
            )
        )
        lines = output_path.read_text().splitlines()
        return [json.loads(line)["id"] for line in lines if line != "broken"], requested

    return run


def _saved(*ids):
    return "".join(json.dumps({"id": row_id, "conversations": []}) + "\n" for row_id in ids)


def test_resume_generates_rows_that_were_still_running(generate):
    # Rows 2 and 3 completed before rows 0 and 1.
    saved, requested = generate(["0", "1", "2", "3"], saved=_saved("2", "3"))

    assert sorted(requested) == ["0", "1"]
    assert sorted(saved) == ["0", "1", "2", "3"]


def test_resume_retries_only_failed_rows(generate):
    saved, _ = generate(["0", "1", "2", "3"], failed=["1"])
    assert sorted(saved) == ["0", "2", "3"]

    saved, requested = generate(["0", "1", "2", "3"])

    assert requested == ["1"]
    assert sorted(saved) == ["0", "1", "2", "3"]


def test_resume_keeps_rows_that_share_an_id(generate):
    saved, requested = generate(["1", "0", "0"], saved=_saved("0"))

    assert sorted(requested) == ["0", "1"]
    assert sorted(saved) == ["0", "0", "1"]


def test_unreadable_line_does_not_count_as_a_row(generate):
    saved, requested = generate(["0", "1", "2"], saved=_saved("0") + "broken\n" + _saved("2"))

    assert requested == ["1"]
    assert sorted(saved) == ["0", "1", "2"]


def test_cut_last_line_is_generated_again(generate):
    # The first run stopped while it wrote row 1.
    saved, requested = generate(["0", "1", "2"], saved=_saved("0") + _saved("1")[:20])

    assert sorted(requested) == ["1", "2"]
    assert sorted(saved) == ["0", "1", "2"]


def test_complete_last_line_without_line_end_is_kept(generate):
    saved, requested = generate(["0", "1", "2"], saved=_saved("0", "1").rstrip("\n"))

    assert requested == ["2"]
    assert sorted(saved) == ["0", "1", "2"]


def test_finished_shard_is_skipped(generate):
    saved, requested = generate(["0", "1"], saved=_saved("1", "0"))

    assert requested == []
    assert sorted(saved) == ["0", "1"]
