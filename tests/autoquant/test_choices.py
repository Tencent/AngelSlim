# SPDX-License-Identifier: Apache-2.0
"""Offline checks for locally rendered one-letter evaluation."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.autoquant.benchmarks import run
from tools.autoquant.benchmarks.adapters import choice, long_context, prepare


class Tokenizer:
    def encode(self, text, *, add_special_tokens, truncation=False):
        if add_special_tokens or truncation:
            raise AssertionError("do not rewrite a prepared prompt")
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode()

    def apply_chat_template(self, messages, **kwargs):
        self.options = kwargs
        return "<user>" + messages[0]["content"] + "<assistant>"


class ChoiceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.data = self.base / "data.jsonl"
        self.src = self.base / "raw.jsonl"
        self.config = self.base / "tasks.yaml"
        self.task = "tasks:\n  hard:\n    data_path: data.jsonl\n    grader: choice_letter\n"
        self.config.write_text(self.task)
        self.tok = Tokenizer()
        mock = patch.object(long_context, "_tokenizer", return_value=self.tok)
        mock.start()
        self.addCleanup(mock.stop)
        self.arc = {
            "id": "article_12",
            "question": "Which?",
            "choices": {"label": ["1", "2", "3"], "text": ["x", "y", "z"]},
            "answerKey": "2",
        }
        self.mmlu = {
            "question_id": 0,
            "question": "Choose.",
            "category": "math",
            "options": list("0123456789"),
            "answer": "J",
            "answer_index": 9,
            "cot_content": "Never show this solution.",
        }

    def convert(self, task, *rows):
        self.src.write_text("\n".join(map(json.dumps, rows)))
        return prepare.main(
            [
                task,
                "--input",
                str(self.src),
                "--output",
                str(self.data),
                "--hf",
                str(self.base),
                "--no-thinking",
            ]
        )

    def test_arc_numeric_labels_and_unconstrained_answers(self):
        self.convert("arc-challenge", self.arc)
        doc = json.loads(self.data.read_text())
        self.assertEqual(doc["answer"], "B")
        self.assertIn("\nA. x\nB. y\nC. z<assistant>", doc["prompt"])
        self.assertTrue(doc["prompt"].endswith(choice.SUFFIX))
        self.assertIs(self.tok.options["enable_thinking"], False)
        specs = run.task_specs(self.config)
        task = run.lm_task("hard", specs["hard"])
        self.assertEqual(task["generation_kwargs"]["max_gen_toks"], 1)
        grade = task["process_results"]
        self.assertEqual(grade(doc, [" B"]), {"exact_match": 1.0})
        for text in ("2", "A", "B or C", "b", ""):
            self.assertEqual(grade(doc, [text]), {"exact_match": 0.0})
        self.config.write_text(self.task + "    max_gen_toks: 2\n")
        with self.assertRaisesRegex(ValueError, "max_gen_toks"):
            run.task_specs(self.config)

    def test_mmlu_no_leakage_and_bucket(self):
        self.convert("mmlu-pro", self.mmlu)
        doc = json.loads(self.data.read_text())
        self.assertEqual(doc["id"], "0")
        self.assertEqual(doc["option_count"], 10)
        self.assertNotIn("Never show", self.data.read_text())
        specs = run.task_specs(self.config)
        sample = {
            "doc_hash": "d",
            "target_hash": "t",
            "prompt_hash": "p",
            "arguments": [[doc["prompt"]]],
            "doc": doc,
            "exact_match": 1,
        }
        raw = {
            "results": {"hard": {"exact_match,none": 1.0}},
            "versions": {"hard": 1},
            "n-samples": {"hard": {"effective": 1}},
            "higher_is_better": {"hard": {"exact_match": True}},
            "samples": {"hard": [sample]},
        }
        self.assertEqual(
            run.extract(raw, specs)["hard"]["buckets"], {"math": {"n": 1, "score": 100}}
        )

    def test_rejects_label_mismatch_duplicates_and_partial_outputs(self):
        self.data.write_text("untouched")
        for args in [
            ("arc-challenge", self.arc, {**self.arc, "answerKey": "4"}),
            ("arc-challenge", self.arc, self.arc),
            ("mmlu-pro", {**self.mmlu, "answer_index": 1}),
            ("mmlu-pro", {**self.mmlu, "answer_index": True}),
            ("mmlu-pro", {**self.mmlu, "options": ["a", "b"]}),
        ]:
            with self.subTest(task=args[0]), self.assertRaises(SystemExit):
                self.convert(*args)
            self.assertEqual(self.data.read_text(), "untouched")

    def test_rejects_truncation_token_changes_and_unrepresentable_letters(self):
        self.convert("arc-challenge", self.arc)
        doc = json.loads(self.data.read_text())
        specs = run.task_specs(self.config)
        args = SimpleNamespace(
            backend="vllm", model=self.base, max_model_len=4096, apply_chat_template=False
        )
        run.check_rendered(specs, args)
        args.max_model_len = doc["prompt_tokens"]
        with self.assertRaisesRegex(ValueError, "truncate"):
            run.check_rendered(specs, args)
        args.max_model_len += 1
        self.data.write_text(json.dumps({**doc, "prompt": "extra" + doc["prompt"]}))
        with self.assertRaisesRegex(ValueError, "tokens changed"):
            run.check_rendered(specs, args)
        with patch.object(self.tok, "decode", return_value="bad"), self.assertRaises(SystemExit):
            self.convert("arc-challenge", self.arc)
