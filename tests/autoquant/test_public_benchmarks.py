# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline graders and public-suite adapters (no downloads, no hosted judge)."""

from __future__ import annotations

import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.autoquant.benchmarks import generate, graders, run
from tools.autoquant.benchmarks.adapters import pencil, prepare


class GraderTests(unittest.TestCase):
    def test_math_boxed_symbolic_equality(self):
        gold = r"2 \sqrt{3}+\frac{8 \pi}{3}"
        pred = r"reasoning...\n\boxed{2\sqrt{3}+\frac{8\pi}{3}}"
        self.assertTrue(graders.math_equal(pred, gold))
        self.assertTrue(graders.math_equal(r"\boxed{1/2}", r"\frac{1}{2}"))
        self.assertTrue(graders.math_equal(r"\boxed{4049}", "4049"))
        self.assertFalse(graders.math_equal(r"\boxed{4050}", "4049"))
        self.assertIsNone(graders.extract_boxed("no box here"))

    def test_unsupported_generated_math_never_becomes_code_or_a_score(self):
        for text in ("1/0", "2**100000", "pi.__class__", "sin(0)", "sqrt(-1)", "1+" * 300):
            with self.subTest(text=text):
                self.assertFalse(graders.math_equal(text, "1"))
        with self.assertRaisesRegex(ValueError, "reference"):
            graders.math_equal("0", "sin(0)")
        self.assertTrue(graders.math_equal(r"\boxed{4} then \boxed{\sqrt{9}}", "3"))

    def test_board_accepts_alternative_moves_and_rejects_configuration(self):
        url = "https://puzz.link/p?sudoku/4/4/abc"
        board = Mock()
        board.is_complete.side_effect = [True, False]
        with patch.object(pencil, "_fresh", return_value=board) as fresh:
            score = run._process_results("pencil_board")
            self.assertEqual(
                score({"answer": url}, ['["cursor,1,1","key,2"]']), {"pencil_board": 1}
            )
            self.assertFalse(pencil.solved('["mouse,left,1,1"]', url))
            self.assertEqual(fresh.call_count, 2)
            board.send_move.assert_called_with("mouse,left,1,1")
            for text in (
                "[",
                "{}",
                "[]",
                "[1]",
                '["edit"]',
                '["key,1\\nmode,edit"]',
                '["config,1"]',
            ):
                self.assertFalse(pencil.solved(text, url))
            self.assertEqual(fresh.call_count, 2)
        with self.assertRaises(ValueError):
            pencil.check_url("https://invalid.example/p?sudoku/1/1/a")

    def test_json_equal_extracts_fenced_payload(self):
        gold = json.dumps(["mouse,left,1,1", "key,2"])
        pred = 'Sure.\n```json\n["mouse,left,1,1", "key,2"]\n```\n'
        self.assertTrue(graders.json_equal(pred, gold))
        self.assertFalse(graders.json_equal('["mouse,left,1,2"]', gold))

    def test_task_specs_accept_graders_and_hash_is_json_safe(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "apex.jsonl"
            data.write_text(
                json.dumps({"prompt": "Q", "answer": r"\frac{1}{2}"}) + "\n", encoding="utf-8"
            )
            config = root / "tasks.yaml"
            config.write_text(
                "tasks:\n"
                "  apex_2025:\n"
                "    data_path: apex.jsonl\n"
                "    grader: math_boxed\n"
                "    max_gen_toks: 128\n"
                "    allowed_drop: null\n"
            )
            specs = run.task_specs(config)
            self.assertEqual(specs["apex_2025"]["grader"], "math_boxed")
            self.assertEqual(specs["apex_2025"]["until"], [])
            fingerprint = run.lm_task("apex_2025", specs["apex_2025"], for_hash=True)
            json.dumps(fingerprint)
            task = run.lm_task("apex_2025", specs["apex_2025"])
            self.assertIn("process_results", task)
            score = task["process_results"]({"answer": r"\frac{1}{2}"}, [r"\boxed{0.5}"])
            self.assertEqual(score["exact_match"], 1.0)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_prepare_apex_and_pencil_and_critpt_pack(self):
        apex_in = self.root / "apex_raw.jsonl"
        apex_in.write_text(
            json.dumps(
                {
                    "problem_idx": 1,
                    "problem": "Find N.",
                    "answer": "4049",
                    "source": "demo",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        apex_out = self.root / "apex.jsonl"
        prepare.main(["apex", "--input", str(apex_in), "--output", str(apex_out)])
        row = json.loads(apex_out.read_text(encoding="utf-8").splitlines()[0])
        self.assertIn("\\boxed", row["prompt"])
        self.assertEqual(row["answer"], "4049")

        solution = {"moves_required": ["mouse,left,1,1"], "moves_full": ["mouse,left,1,1"]}
        key = b"ppbench"
        raw = json.dumps(solution).encode()
        enc = base64.b64encode(bytes(b ^ key[i % len(key)] for i, b in enumerate(raw))).decode()
        pencil_in = self.root / "golden_30.jsonl"
        pencil_in.write_text(
            json.dumps(
                {
                    "pid": "sudoku",
                    "puzzlink_url": "https://puzz.link/p",
                    "width": 4,
                    "height": 4,
                    "solution_enc": enc,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        pencil_out = self.root / "pencil.jsonl"
        prepare.main(["pencil", "--input", str(pencil_in), "--output", str(pencil_out)])
        pencil_row = json.loads(pencil_out.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(json.loads(pencil_row["answer"]), ["mouse,left,1,1"])

        critpt_in = self.root / "critpt.jsonl"
        critpt_in.write_text(
            json.dumps(
                {
                    "problem_id": "demo_problem_01",
                    "problem_description": "Compute 1+1.",
                    "code_template": "def answer():\n    return None\n",
                    "problem_type": "code",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        critpt_dir = self.root / "critpt_pack"
        prepare.main(["critpt", "--input", str(critpt_in), "--output", str(critpt_dir)])
        self.assertTrue((critpt_dir / "prompts.jsonl").is_file())
        self.assertTrue((critpt_dir / "templates.json").is_file())
        prompt = json.loads((critpt_dir / "prompts.jsonl").read_text())
        self.assertNotIn("answer", prompt)
        self.assertIs(prompt["generation_only"], True)
        with self.assertRaisesRegex(ValueError, "generation only"):
            run.check_local_task(critpt_dir / "prompts.jsonl")
        gens = self.root / "gens.jsonl"
        gens.write_text(
            json.dumps(
                {
                    "problem_id": "demo_problem_01",
                    "generated_code": "def answer():\n    return 2\n",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        batch = self.root / "batch.json"
        prepare.main(
            [
                "critpt-pack",
                "--templates",
                str(critpt_dir / "templates.json"),
                "--generations",
                str(gens),
                "--output",
                str(batch),
                "--model",
                "unit-test",
            ]
        )
        payload = json.loads(batch.read_text(encoding="utf-8"))
        self.assertEqual(payload["batch_metadata"]["total_submissions"], 1)
        self.assertEqual(payload["submissions"][0]["model"], "unit-test")

    def test_board_uses_board_not_moves_as_target(self):
        url = "https://puzz.link/p?slither/2/2/abc"
        data = self.root / "data.jsonl"
        data.write_text(
            json.dumps({"puzzlink_url": url, "pid": "slither", "solution_enc": "unused"})
        )
        output = self.root / "pencil.jsonl"
        with patch.object(pencil, "prompt", return_value="board only"):
            prepare.main(["pencil", "--input", str(data), "--output", str(output), "--board"])
        item = json.loads(output.read_text())
        self.assertEqual(item["answer"], url)
        self.assertNotIn("solution_enc", item)
        with self.assertRaisesRegex(ValueError, "expected grader"):
            run.check_local_task(output)
        run.check_local_task(output, "pencil_board", 0.5)
        output.write_text(json.dumps(dict(item, benchmark="pencil_moves", answer='["key,1"]')))
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            run.check_local_task(output, "json_equal", 0)

    def test_generation_only_requires_matching_ids_and_room_for_full_answer(self):
        data = self.root / "prompts.jsonl"
        args = SimpleNamespace(
            model=self.root,
            no_thinking=True,
            prompts=data,
            limit=None,
            max_model_len=8,
            max_gen_toks=4,
        )
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "<u>question"
        tokenizer.encode.return_value = [1, 2, 3, 4]
        row = dict(id="q", prompt="question", generation_only=True, benchmark="aa_lcr")
        data.write_text(json.dumps(row))
        ((info, ids),) = generate.requests(args, tokenizer)
        self.assertEqual((info["prompt_tokens"], info["id"], ids), (4, "q", [1, 2, 3, 4]))
        self.assertNotIn("prompt", info)
        self.assertIs(tokenizer.apply_chat_template.call_args.kwargs["enable_thinking"], False)
        (self.root / "config.json").write_text(
            '{"architectures":["HYV4VLForConditionalGeneration"]}'
        )
        self.assertEqual(list(generate.requests(args, tokenizer)), [(info, ids)])
        kwargs = tokenizer.apply_chat_template.call_args.kwargs
        self.assertEqual(kwargs["reasoning_effort"], "no_think")
        self.assertNotIn("enable_thinking", kwargs)
        args.max_model_len = 7
        with self.assertRaisesRegex(ValueError, "truncation"):
            list(generate.requests(args, tokenizer))
        args.max_model_len = 8
        for invalid in (
            [row, row],
            [dict(row, answer="gold")],
            [dict(row, benchmark="critpt", problem_id="wrong")],
            [dict(row, generation_only=False)],
            [row, dict(row, id="r", benchmark="critpt", problem_id="r")],
        ):
            data.write_text("\n".join(map(json.dumps, invalid)))
            with self.assertRaises(ValueError):
                list(generate.requests(args, tokenizer))
        for old in (
            {"prompt": "x", "answer": "UNOFFICIAL_PLACEHOLDER"},
            {"prompt": "x", "answer": "text", "benchmark": "aa_lcr"},
        ):
            data.write_text(json.dumps(old))
            with self.assertRaisesRegex(ValueError, "generation only"):
                run.check_local_task(data)

    def test_critpt_duplicate_input_is_not_published(self):
        source = self.root / "bad.jsonl"
        item = {"problem_id": "a", "problem_description": "Q", "code_template": "pass"}
        source.write_text((json.dumps(item) + "\n") * 2)
        dest = self.root / "pack"
        with self.assertRaisesRegex(ValueError, "duplicate"):
            prepare.prepare_critpt(SimpleNamespace(input=source, output=dest))
        self.assertFalse(dest.exists())

    def test_critpt_pack_rejects_incomplete_batch(self):
        templates = self.root / "templates.json"
        templates.write_text(
            json.dumps({"a": {"code_template": "x"}, "b": {"code_template": "y"}}),
            encoding="utf-8",
        )
        gens = self.root / "gens.jsonl"
        gens.write_text(
            json.dumps({"problem_id": "a", "generated_code": "def answer():\n return 1\n"}) + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(SystemExit):
            prepare.main(
                [
                    "critpt-pack",
                    "--templates",
                    str(templates),
                    "--generations",
                    str(gens),
                    "--output",
                    str(self.root / "batch.json"),
                ]
            )

    def test_critpt_pack_rejects_capped_answers_and_mixed_models(self):
        args = SimpleNamespace(
            templates=self.root / "templates.json",
            generations=self.root / "responses.jsonl",
            generation_config="",
            output=self.root / "batch.json",
            model="test",
        )
        args.templates.write_text('{"a": {}, "b": {}}')
        first = {"problem_id": "a", "model_id": "1", "completion": "pass", "finish_reason": "stop"}
        for change in ({"finish_reason": "length"}, {"model_id": "2"}, {"problem_id": "a"}):
            second = {**first, "problem_id": "b", **change}
            args.generations.write_text("\n".join(map(json.dumps, (first, second))))
            with self.assertRaises(ValueError):
                prepare.pack_critpt(args)
            self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
