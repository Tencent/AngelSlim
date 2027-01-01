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

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from angelslim.compressor.speculative.benchmark.pytorch import benchmark_engine


def _write(path, *choices):
    with path.open("w", encoding="utf-8") as out:
        for question_id, items in enumerate(choices):
            out.write(json.dumps({"question_id": question_id, "choices": items}) + "\n")


def test_metrics_use_all_recorded_choices_without_retokenizing(tmp_path):
    baseline = tmp_path / "baseline.jsonl"
    eagle = tmp_path / "eagle.jsonl"
    _write(
        baseline,
        [
            {"turns": ["short", ""], "new_tokens": [8, 4], "wall_time": [1, 2]},
            {"turns": ["other"], "new_tokens": [2], "wall_time": [1]},
        ],
    )
    _write(
        eagle,
        [
            {"new_tokens": [8, 4], "wall_time": [1, 1], "accept_length": [0, 2]},
            {"new_tokens": [10], "wall_time": [1], "accept_length": [3]},
        ],
    )
    config = benchmark_engine.BenchmarkConfig(
        base_model_path="offline",
        eagle_model_path="draft",
        model_id="test",
        output_dir=str(tmp_path),
    )
    engine = benchmark_engine.BenchmarkEngine(config)
    engine.baseline_file = str(baseline)
    engine.eagle_file = str(eagle)
    with patch.object(benchmark_engine.AutoTokenizer, "from_pretrained") as load:
        metrics = engine._calculate_metrics()
    load.assert_not_called()
    # Mean choice speeds are (6 + 10) / 2 and (4 + 2) / 2 tokens/s.
    assert metrics["speedup_ratio"] == pytest.approx(8 / 3)
    assert metrics["acceptance_length"] == pytest.approx(3)


def test_legacy_turn_only_baseline_loads_tokenizer_once(tmp_path):
    baseline = tmp_path / "baseline.jsonl"
    eagle = tmp_path / "eagle.jsonl"
    legacy = {"turns": ["old"], "wall_time": [1]}
    _write(baseline, [legacy], [legacy], [{"new_tokens": [4], "wall_time": [1]}])
    _write(eagle, *[[{"new_tokens": [8], "wall_time": [1]}] for _ in range(3)])
    engine = benchmark_engine.BenchmarkEngine.__new__(benchmark_engine.BenchmarkEngine)
    with patch.object(benchmark_engine.AutoTokenizer, "from_pretrained") as load:
        load.return_value.return_value = SimpleNamespace(input_ids=[0, 1, 2])
        ratio = engine._calculate_speedup_ratio("legacy-model", baseline, eagle)
    load.assert_called_once_with("legacy-model")
    assert load.return_value.call_count == 2
    assert ratio == pytest.approx(3)


def test_nonpositive_choice_time_cannot_produce_a_speedup(tmp_path):
    path = tmp_path / "answers.jsonl"
    _write(path, [{"new_tokens": [5], "wall_time": [0.0]}])
    with pytest.raises(ValueError, match="positive generation time"):
        benchmark_engine._mean_choice_speed(path)
