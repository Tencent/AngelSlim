# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Offline public-suite preparation, prompt checks and answer generation."""

from __future__ import annotations

import base64
import csv
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from dataset.aa_lcr import prepare_aa_lcr as aa_lcr
from dataset.mrcr import prepare_mrcr as mrcr
from evaluation import data_utils as common
from evaluation import generate_answers as generate
from evaluation import local_graders as graders
from evaluation import local_lmeval as tasks
from evaluation import prepare_eval_data as prepare
from evaluation import vllm_options as model_options
from evaluation.data_utils import model_id

DATA = Path(__file__).resolve().parents[2] / "dataset"


class ChatTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        self.options = kwargs
        extra_keys = any(set(m) != {"role", "content"} for m in messages)
        if tokenize or not add_generation_prompt or extra_keys:
            raise AssertionError("expected prompt-only messages and a generation marker")
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def encode(self, text, *, truncation=False, add_special_tokens):
        if truncation or add_special_tokens:
            raise AssertionError("must count the complete rendered prompt as-is")
        return list(text.encode())

    def decode(self, ids):
        return bytes(ids).decode()


def single_result(name, doc, metric, score):
    sample = {
        "doc": doc,
        "arguments": [[doc["prompt"]]],
        "doc_hash": "d",
        "target_hash": "t",
        "prompt_hash": "p",
        metric: score,
    }
    return {
        "results": {name: {f"{metric},none": score}},
        "higher_is_better": {name: {metric: True}},
        "n-samples": {name: {"effective": 1}},
        "versions": {name: 1},
        "samples": {name: [sample]},
    }


def mrcr_row(prefix="T7", needles=2, padding=""):
    messages = [
        {"role": "user", "content": "Example:" + padding},
        {"role": "user", "content": "Name a color."},
        {"role": "assistant", "content": "sea green\n"},
        {"role": "user", "content": "Name a color."},
        {"role": "assistant", "content": "blue"},
        {"role": "user", "content": f"Prepend {prefix} to the first.", "answer": "leak"},
    ]
    return {
        "prompt": json.dumps(messages),
        "answer": prefix + "sea green\n",
        "random_string_to_prepend": prefix,
        "n_needles": needles,
        "date_added": "synthetic",
        "total_messages": len(messages),
        "desired_msg_index": 1,
        "n_chars": 900000,
    }


class BenchmarkFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "input.jsonl"
        self.output = self.root / "out.jsonl"
        self.config = self.root / "tasks.yaml"

    def write_rows(self, *rows):
        self.source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def prepare_rows(self, command, *args, output=None):
        return prepare.main(
            [command, "--input", str(self.source), "--output", str(output or self.output), *args]
        )

    def dispatch(self, argv):
        # Exercise the same command parser while keeping the handler's exception for assertions.
        args = prepare.build_parser().parse_args(argv)
        return args.handler(args)


class AdapterTests(BenchmarkFiles):
    def test_hf_scoring_records_builtin_kernels(self):
        from tools.autoquant.benchmarks import run

        self.write_rows({"prompt": "Return a value.", "answer": "1"})
        self.config.write_text("tasks:\n  local: {data_path: input.jsonl}\n")
        (self.root / "config.json").write_text("{}")
        args = ["--backend", "hf", "--baseline", "--model", str(self.root)]
        with (
            patch.dict(os.environ),
            patch.object(run, "version", return_value="test"),
            patch.object(tasks, "version", return_value="test"),
            patch.object(tasks, "evaluate", side_effect=RuntimeError("before inference")) as call,
            self.assertRaisesRegex(RuntimeError, "before inference"),
        ):
            run.main([*args, "--run-dir", str(self.root), "--config", str(self.config)])
        protocol, backend, options = call.call_args.args
        self.assertEqual(backend, "hf")
        self.assertIs(options["use_kernels"], False)
        self.assertIs(protocol["options"]["use_kernels"], False)

    def test_apex_prompt_and_answer(self):
        self.write_rows({"problem_idx": 1, "problem": "Find N.", "answer": "4049"})
        row = json.loads(self.prepare_rows("apex").read_text())
        self.assertIn("\\boxed", row["prompt"])
        self.assertEqual(row["answer"], "4049")
        self.source = self.prepare_rows(
            "apex", "--as-questions", output=self.root / "question.jsonl"
        )
        self.assertEqual(json.loads(self.source.read_text())["turns"], ["Find N."])
        self.assertEqual(json.loads(self.prepare_rows("apex").read_text()), row)

    def test_downloads_require_opt_in_and_inputs_are_read_only(self):
        for command in ("apex", "critpt"):
            with (
                self.subTest(command=command),
                self.assertRaisesRegex(ValueError, "allow-downloads"),
            ):
                self.dispatch([command, "--output", str(self.output)])
        self.write_rows({"problem": "Question", "answer": "1"})
        before = self.source.read_bytes()
        with self.assertRaises(SystemExit):
            self.prepare_rows("apex", output=self.source)
        self.assertEqual(self.source.read_bytes(), before)

    def test_pencil_move_list_diagnostic(self):
        solution = {"moves_required": ["mouse,left,1,1"], "moves_full": ["mouse,left,1,1"]}
        key = b"ppbench"
        raw = json.dumps(solution).encode()
        enc = base64.b64encode(bytes(b ^ key[i % len(key)] for i, b in enumerate(raw))).decode()
        self.write_rows(dict(pid="sudoku", puzzlink_url="https://puzz.link/p", solution_enc=enc))
        pencil_row = json.loads(self.prepare_rows("pencil").read_text())
        self.assertEqual(json.loads(pencil_row["answer"]), ["mouse,left,1,1"])

    def test_json_reference_checked_before_scoring(self):
        for invalid in ("not JSON", "[NaN]", "1e999"):
            self.write_rows({"prompt": "Return a value.", "answer": invalid})
            with self.assertRaisesRegex(ValueError, "invalid JSON reference"):
                tasks.check_local_task(self.source, "json_equal")
        self.write_rows({"prompt": "Return a value.", "answer": "null"})
        tasks.check_local_task(self.source, "json_equal")

    def pack_critpt(self, templates, *answers):
        self.write_rows(*answers)
        args = ["critpt-pack", "--templates", str(templates), "--generations", str(self.source)]
        return self.dispatch([*args, "--output", str(self.output), "--model", "unit-test"])

    def test_prepare_and_pack_critpt(self):
        problem = dict(problem_id="a", problem_description="Compute 1+1.", code_template="pass")
        self.write_rows(problem)
        pack = self.prepare_rows("critpt", output=self.root / "pack")
        prompt = json.loads((pack / "prompts.jsonl").read_text())
        self.assertNotIn("answer", prompt)
        self.assertIs(prompt["generation_only"], True)
        with self.assertRaisesRegex(ValueError, "generation only"):
            tasks.check_local_task(pack / "prompts.jsonl")
        batch = self.pack_critpt(
            pack / "templates.json", dict(problem_id="a", generated_code="pass")
        )
        payload = json.loads(batch.read_text())
        self.assertEqual(payload["batch_metadata"]["total_submissions"], 1)
        self.assertEqual(payload["submissions"][0]["model"], "unit-test")
        self.write_rows(problem, problem)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.dispatch(
                ["critpt", "--input", str(self.source), "--output", str(self.root / "bad")]
            )
        self.assertFalse((self.root / "bad").exists())

    def test_critpt_rejects_incomplete_capped_duplicate_and_mixed_batches(self):
        templates = self.root / "templates.json"
        templates.write_text('{"a": {}, "b": {}}')
        first = dict(problem_id="a", model_id="1", completion="pass", finish_reason="stop")
        second = dict(first, problem_id="b")
        for bad in (None, first, dict(second, finish_reason="length"), dict(second, model_id="2")):
            answers = [first] if bad is None else [first, bad]
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.pack_critpt(templates, *answers)
            self.assertFalse(self.output.exists())

    def test_board_uses_board_not_moves_as_target(self):
        url = "https://puzz.link/p?slither/2/2/abc"
        self.write_rows({"puzzlink_url": url, "pid": "slither", "solution_enc": "unused"})
        board = Mock(pid="slither")
        board.is_complete.return_value = False
        board.get_rules_text.return_value = "Test rules"
        board.get_string_repr.return_value = "Test board"
        with patch.object(common, "load_puzzle", return_value=board) as load:
            output = self.prepare_rows("pencil", "--board")
            load.assert_called_once_with(url)
        item = json.loads(output.read_text())
        self.assertEqual(item["answer"], url)
        self.assertIn("Test rules", item["prompt"])
        self.assertIn("Test board", item["prompt"])
        self.assertNotIn("solution_enc", item)
        with self.assertRaisesRegex(ValueError, "expected grader"):
            tasks.check_local_task(output)
        tasks.check_local_task(output, "pencil_board", 0.5)
        output.write_text(json.dumps(dict(item, benchmark="pencil_moves", answer='["key,1"]')))
        with self.assertRaisesRegex(ValueError, "diagnostic"):
            tasks.check_local_task(output, "json_equal", 0)

    def test_generation_only_requires_matching_ids_and_room_for_full_answer(self):
        args = SimpleNamespace(
            model=self.root,
            no_thinking=True,
            prompts=self.source,
            limit=None,
            max_model_len=8,
            max_gen_toks=4,
        )
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "<u>question"
        tokenizer.encode.return_value = [1, 2, 3, 4]
        row = dict(id="q", prompt="question", generation_only=True, benchmark="aa_lcr")
        self.write_rows(row)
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
            self.write_rows(*invalid)
            with self.assertRaises(ValueError):
                list(generate.requests(args, tokenizer))
        for old in (
            {"prompt": "x", "answer": "UNOFFICIAL_PLACEHOLDER"},
            {"prompt": "x", "answer": "text", "benchmark": "aa_lcr"},
        ):
            self.write_rows(old)
            with self.assertRaisesRegex(ValueError, "generation only"):
                tasks.check_local_task(self.source)

    def test_preflight_skips_engine_and_generation_records_model_identity(self):
        model = self.root / "model"
        model.mkdir()
        (model / "config.json").write_text("{}")
        self.write_rows(
            {"id": "q", "prompt": "Question", "benchmark": "aa_lcr", "generation_only": True}
        )
        args = ["--model", str(model), "--prompts", str(self.source)]
        args += ["--max-model-len", "256", "--max-gen-toks", "32"]
        transformers = Mock()
        transformers.AutoTokenizer.from_pretrained.return_value = ChatTokenizer()
        vllm = Mock()
        response = SimpleNamespace(text="answer", finish_reason="stop", token_ids=[1])

        def complete(prompts, sampling, use_tqdm):
            ids = prompts[0]["prompt_token_ids"]
            return [SimpleNamespace(prompt_token_ids=ids, outputs=[response])]

        vllm.LLM.return_value.generate.side_effect = complete
        with (
            patch.dict(os.environ),
            patch.dict(sys.modules, transformers=transformers, vllm=vllm),
            patch.dict(sys.modules, {"tools.autoquant": None, "tools.autoquant.judger": None}),
            patch.object(model_options, "runtime", return_value={}),
        ):
            generate.main([*args, "--preflight"])
            vllm.LLM.assert_not_called()
            generate.main([*args, "--output", str(self.output)])
        vllm.LLM.return_value.collective_rpc.assert_not_called()
        self.assertNotIn("worker_extension_cls", vllm.LLM.call_args.kwargs)
        row = json.loads(self.output.read_text())
        manifest = json.loads(self.output.with_suffix(".manifest.json").read_text())
        self.assertEqual(row["model_id"], model_id(model))
        self.assertEqual(manifest["model_id"], row["model_id"])
        self.assertNotIn("workers", manifest["execution"])
        self.assertFalse(manifest["scored"])
        self.assertEqual(manifest["finish_reasons"], {"stop": 1})
        self.assertTrue(manifest["input_hash"])
        self.assertNotIn("Question", self.output.read_text())


class AALCRTests(BenchmarkFiles):
    def setUp(self):
        super().setUp()
        self.docs = self.root / "docs"
        self.folder = self.docs / "Category" / "collection"
        self.folder.mkdir(parents=True)
        (self.folder / "a.txt").write_text("Alpha\n", encoding="utf-8")
        self.question = {
            "question_id": 7,
            "document_category": "Category",
            "document_set_id": "collection",
            "data_source_filenames": "a.txt",
            "question": "What follows?",
            "answer": "GOLD_ONLY",
        }
        self.pack = self.root / "aa"
        self.aa = ["aa-lcr", "--input", str(self.source), "--output", str(self.pack)]
        self.aa += ["--documents", str(self.docs)]

    def test_aa_exact_template_order_and_separate_gold(self):
        body = "€" * 300000 + " END"
        (self.folder / "z.txt").write_text(body, encoding="utf-8")
        row = dict(self.question, id="wrong", prompt="GOLD_ONLY")
        self.write_rows(dict(row, data_source_filenames="z.txt;a.txt"))
        self.assertEqual(prepare.main(self.aa), self.pack)
        row = json.loads((self.pack / "prompts.jsonl").read_text(encoding="utf-8"))
        self.assertNotIn("GOLD_ONLY", json.dumps(row))
        self.assertFalse({"answer", "reference"} & row.keys())
        self.assertEqual((row["id"], row["benchmark"]), ("7", "aa_lcr"))
        self.assertIs(row["generation_only"], True)
        self.assertEqual(
            row["prompt"],
            f"BEGIN INPUT DOCUMENTS\n\nBEGIN DOCUMENT 1:\n{body}\nEND DOCUMENT 1\n\n"
            "BEGIN DOCUMENT 2:\nAlpha\n\nEND DOCUMENT 2\n\nEND INPUT DOCUMENTS\n\n"
            "Answer the following question using the input documents provided above.\n\n"
            "START QUESTION\n\nWhat follows?\n\nEND QUESTION\n",
        )
        gold = json.loads((self.pack / "gold.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(gold, {"id": "7", "question": "What follows?", "answer": "GOLD_ONLY"})
        native = dict(
            self.question,
            question_id=0,
            source_id="7",
            category="aa_lcr",
            turns=["What follows?"],
            reference=["GOLD_ONLY"],
            data_source_filenames=["z.txt", "a.txt"],
        )
        del native["question"], native["answer"]
        self.assertEqual(aa_lcr._aa_lcr(native, self.docs), (row, gold))
        with self.assertRaisesRegex(ValueError, "new output"):
            self.dispatch(self.aa)

    def test_aa_zip_filename_and_parsed_lists(self):
        extracted = "cafe\u0301.txt".encode().decode("cp437")
        (self.folder / extracted).write_text("text", encoding="utf-8")
        row = dict(self.question, data_source_filenames=["café.txt"], answer=["a", "b"])
        source = self.root / "rows.json"
        source.write_text(json.dumps({"data": [row]}), encoding="utf-8")
        self.aa[2] = str(source)
        self.dispatch(self.aa)
        gold = json.loads((self.pack / "gold.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(gold["answer"], "a;b")

    def test_aa_public_csv_dispatcher_and_context_cap(self):
        source = self.root / "index.csv"
        with source.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.question)
            writer.writeheader()
            writer.writerow(self.question)
        self.aa[2] = str(source)
        prepare.main(self.aa)
        with self.assertRaisesRegex(ValueError, "generation only"):
            tasks.check_local_task(self.pack / "prompts.jsonl")
        (self.root / "config.json").write_text('{"text_config":{"max_position_embeddings":4000}}')
        self.assertEqual(common.context_limit(self.root, ChatTokenizer(), 10000), 4000)

    def test_long_qwen3_context_is_explicit_and_keeps_checkpoint_unchanged(self):
        path = self.root / "config.json"
        config = {"model_type": "qwen3", "max_position_embeddings": 40960, "rope_theta": 1000000}
        path.write_text(json.dumps(config))
        tok = ChatTokenizer()
        self.assertEqual(common.context_limit(self.root, tok, 150000), 40960)
        with (
            patch.dict(sys.modules, transformers=Mock()),
            patch.object(
                model_options, "engine_options", return_value={"language_model_only": True}
            ),
            self.assertRaisesRegex(ValueError, "cannot be combined"),
        ):
            generate.generate(SimpleNamespace(model=self.root, qwen3_yarn=True))
        rope = model_options.qwen3_yarn(self.root)
        self.assertEqual(common.context_limit(self.root, tok, 150000, rope=rope), 131072)
        overrides = model_options.yarn_overrides(rope)
        self.assertEqual(overrides["max_position_embeddings"], 131072)
        self.assertEqual(overrides["rope_parameters"]["original_max_position_embeddings"], 32768)
        self.assertEqual(overrides["rope_parameters"]["factor"], 4.0)
        self.assertEqual(json.loads(path.read_text()), config)
        for overrides in (
            {"model_type": "other"},
            {"rope_scaling": rope},
            {"rope_parameters": rope},
        ):
            path.write_text(json.dumps({**config, **overrides}))
            with self.assertRaisesRegex(ValueError, "unscaled"):
                model_options.qwen3_yarn(self.root)

    def test_aa_rejects_bad_second_row_without_partial_pack(self):
        (self.folder / "link.txt").symlink_to(self.source)
        for variant in ("cafe\u0301.txt", "café.txt".encode().decode("cp437")):
            (self.folder / variant).write_text("ambiguous", encoding="utf-8")
        for invalid in [
            {"question_id": "7"},
            {"question_id": False},
            {"document_category": ".."},
            {"data_source_filenames": "missing.txt"},
            {"data_source_filenames": "../outside.txt"},
            {"data_source_filenames": "link.txt"},
            {"data_source_filenames": "café.txt"},
            {"answer": ""},
        ]:
            with self.subTest(invalid=invalid):
                self.write_rows(self.question, {**self.question, "question_id": 8, **invalid})
                with self.assertRaisesRegex(ValueError, "row 2"):
                    self.dispatch(self.aa)
                self.assertFalse(self.pack.exists())


class MRCRTests(BenchmarkFiles):
    def setUp(self):
        super().setUp()
        self.mrcr = ["mrcr", "--input", str(self.source), "--output", str(self.output)]
        self.mrcr += ["--hf", str(self.root), "--max-model-len", "16384", "--max-gen-toks", "64"]

    def test_mrcr_local_chat_metadata_and_filters(self):
        row = mrcr_row(padding="x" * 5000)
        self.write_rows(mrcr_row("A", 4), mrcr_row("B"), row, {"invalid": True})
        module = Mock()
        load = module.AutoTokenizer.from_pretrained
        load.return_value = ChatTokenizer()
        with patch.dict(sys.modules, transformers=module):
            path = prepare.main(
                self.mrcr + ["--needles", "2", "--length-bin", "8k", "--limit", "1"]
            )
        load.assert_called_once_with(
            str(self.root.resolve()), local_files_only=True, trust_remote_code=False
        )
        item = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(item["benchmark"], "mrcr")
        self.assertEqual(item["prefix"], "T7")
        for key in row.keys() - {"prompt"}:
            self.assertEqual(item[key], row[key])
        self.assertIn("<assistant>sea green\n<user>", item["prompt"])
        self.assertTrue(item["prompt"].endswith("<user>Prepend T7 to the first.<assistant>"))
        self.assertNotIn(row["answer"], item["prompt"])
        self.assertNotIn("leak", item["prompt"])
        self.assertEqual(item["prompt_tokens"], len(item["prompt"]))
        self.assertEqual(item["bin_tokens"], len(item["prompt"]) + len(row["answer"]))
        self.assertEqual((item["length_bin"], item["length_source"]), ("8k", "hf_chat"))

    @patch.object(common, "load_tokenizer", return_value=ChatTokenizer())
    def test_mrcr_parquet_and_reference_bin(self, _):
        import pyarrow as pa
        import pyarrow.parquet as pq

        row = mrcr_row()
        messages = json.loads(row["prompt"])
        total = sum(len(m["content"]) for m in messages) + len(row["answer"])
        row = mrcr_row(padding="x" * (8192 - total))
        path = self.root / "test.parquet"
        pq.write_table(pa.Table.from_pylist([row]), path)
        self.mrcr[2] = str(path)
        counter = Mock()
        counter.encode.side_effect = str.encode
        with patch.object(mrcr, "_o200k", return_value=counter):
            self.dispatch(self.mrcr + ["--o200k-base", "fixture", "--length-bin", "8k"])
        item = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual((item["bin_tokens"], item["length_source"]), (8192, "o200k_base"))
        self.assertGreater(item["prompt_tokens"], 8192)

    @patch.object(common, "load_tokenizer", return_value=ChatTokenizer())
    def test_mrcr_never_truncates_or_replaces_on_failure(self, _):
        self.output.write_text("old", encoding="utf-8")
        row = mrcr_row("Z")
        turns = json.loads(row["prompt"])
        for invalid in [
            mrcr_row("Z", padding="x" * 16384),
            dict(row, answer="Z" * 65),
            dict(row, prompt=turns + [{"role": "assistant", "content": row["answer"]}]),
            dict(row, prompt=[{"role": "user", "content": row["answer"]}]),
            dict(row, random_string_to_prepend="not in request"),
            dict(row, n_needles=3),
        ]:
            self.write_rows(mrcr_row(), invalid)
            with self.assertRaisesRegex(ValueError, "row 2"):
                self.dispatch(self.mrcr)
            self.assertEqual(self.output.read_text(encoding="utf-8"), "old")
        self.write_rows(dict(row, prompt=turns))
        with self.assertRaisesRegex(ValueError, "no rows"):
            self.dispatch(self.mrcr + ["--needles", "8"])
        with patch.object(ChatTokenizer, "apply_chat_template", return_value="only last turn"):
            with self.assertRaisesRegex(ValueError, "dropped"):
                self.dispatch(self.mrcr)
        self.assertEqual(self.output.read_text(encoding="utf-8"), "old")

    def test_mrcr_reserves_generation_against_tokenizer_limit(self):
        self.write_rows(mrcr_row())
        tokenizer = ChatTokenizer()
        tokenizer.model_max_length = 192  # The 129-token prompt alone would fit.
        with patch.object(common, "load_tokenizer", return_value=tokenizer):
            with self.assertRaisesRegex(ValueError, "context=192"):
                self.dispatch(self.mrcr)
            self.assertFalse(self.output.exists())
            tokenizer.model_max_length += 1
            self.assertEqual(self.dispatch(self.mrcr), self.output)

    def test_mrcr_dispatch_score_and_buckets(self):
        self.write_rows(mrcr_row())
        tokenizer = ChatTokenizer()
        cfg = self.config
        task = "tasks:\n  chat:\n    data_path: out.jsonl\n    grader: mrcr\n"
        args = SimpleNamespace(
            model=self.root, backend="vllm", apply_chat_template=False, max_model_len=250
        )
        with patch.object(common, "load_tokenizer", return_value=tokenizer):
            prepare.main(self.mrcr + ["--no-thinking"])
            self.assertEqual(tokenizer.options, {"enable_thinking": False})
            doc = json.loads(self.output.read_text())
            cfg.write_text(task)
            specs = tasks.task_specs(cfg)
            tasks.check_rendered(specs, args)
            for invalid in ({"prefix": "changed"}, {"length_bin": "1m"}, {"length_source": "x"}):
                self.output.write_text(json.dumps({**doc, **invalid}))
                with self.assertRaises(ValueError):
                    tasks.task_specs(cfg)
            self.output.write_text(json.dumps({**doc, "bin_tokens": doc["bin_tokens"] + 1}))
            with self.assertRaisesRegex(ValueError, "bin token count"):
                tasks.check_rendered(specs, args)
            self.output.write_text(json.dumps(doc))
            backend = SimpleNamespace(
                tokenizer=tokenizer, max_length=250, tok_encode=lambda _: [5]
            )
            with self.assertRaisesRegex(ValueError, "tokens changed"):
                tasks.check_rendered(specs, args, backend)
            args.max_model_len = 180
            with self.assertRaisesRegex(ValueError, "truncate"):
                tasks.check_rendered(specs, args)
            args.apply_chat_template = True
            with self.assertRaisesRegex(ValueError, "no extra"):
                tasks.check_rendered(specs, args)
        for bad in ("    until: [stop]\n", "    metric: exact_match,none\n"):
            cfg.write_text(task + bad)
            with self.assertRaises(ValueError):
                tasks.task_specs(cfg)
        local = tasks.lm_task("chat", specs["chat"])
        self.assertEqual(local["generation_kwargs"]["until"], [])
        process = local["process_results"]
        self.assertEqual(process(doc, [doc["answer"]]), {"mrcr": 1.0})
        self.assertEqual(process(doc, [" " + doc["answer"]]), {"mrcr": 0.0})
        results = single_result("chat", doc, "mrcr", 0.5)
        row = tasks.extract(results, specs)["chat"]
        self.assertEqual(row["buckets"], {"hf_chat/2needle/lt4k": {"n": 1, "score": 50}})
        results["samples"]["chat"][0]["arguments"] = [["changed"]]
        with self.assertRaisesRegex(ValueError, "rendered prompt"):
            tasks.extract(results, specs)

    def test_local_only_and_no_source_overwrite(self):
        with self.assertRaisesRegex(ValueError, "local tokenizer"):
            common.load_tokenizer(self.root / "not-a-local-checkpoint")
        self.write_rows(mrcr_row())
        self.output.write_text("another shard", encoding="utf-8")
        self.mrcr.insert(3, str(self.output))
        with patch.object(common, "load_tokenizer", return_value=ChatTokenizer()):
            with self.assertRaisesRegex(ValueError, "overwrite"):
                self.dispatch(self.mrcr + ["--limit", "1"])
        self.assertEqual(self.output.read_text(encoding="utf-8"), "another shard")

    def test_mrcr_bins(self):
        boundaries = (4095, 4096, 8192, 8193, 1048576, 1048577)
        self.assertEqual(
            list(map(common.mrcr_length_bin, boundaries)),
            ["lt4k", "8k", "8k", "16k", "1m", "gt1m"],
        )

    @patch.object(common, "load_tokenizer", return_value=ChatTokenizer())
    def test_shipped_chats_keep_the_prefixed_answer_separate(self, _):
        self.source = DATA / "mrcr/question.jsonl"
        out = self.prepare_rows(
            "mrcr", "--hf", str(self.root), "--max-model-len", "65536", "--max-gen-toks", "32768"
        )
        rows = list(tasks.checked_rows(out, "mrcr"))
        self.assertEqual([row["n_needles"] for row in rows], [2, 4, 8])
        for row in rows:
            self.assertNotIn(row["answer"], row["prompt"])
            self.assertNotIn("reference", row)


class ChoiceTests(BenchmarkFiles):
    def setUp(self):
        super().setUp()
        self.task = "tasks:\n  hard:\n    data_path: out.jsonl\n    grader: choice_letter\n"
        self.config.write_text(self.task)
        self.tok = ChatTokenizer()
        mock = patch.object(common, "load_tokenizer", return_value=self.tok)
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
        self.write_rows(*rows)
        return self.prepare_rows(task, "--hf", str(self.root), "--no-thinking")

    def test_shipped_choices_are_rendered_once_and_cannot_swap_tasks(self):
        for command in ("arc-challenge", "mmlu-pro"):
            self.source = DATA / command.replace("-", "_") / "question.jsonl"
            with self.assertRaisesRegex(ValueError, "prepare_eval_data"):
                tasks.check_local_task(self.source)
            out = self.prepare_rows(command, "--hf", str(self.root))
            items = tasks.checked_rows(out, "choice_letter")
            for raw, item in zip(common.local_rows(self.source), items, strict=True):
                self.assertEqual(item["id"], raw["source_id"])
                self.assertEqual(item["answer"], raw["reference"][0])
                expected = f"<user>{raw['turns'][0]}<assistant>{common.SUFFIX}"
                self.assertEqual(item["prompt"], expected)
        with self.assertRaisesRegex(ValueError, "expected category"):
            prepare.choice_question(
                next(common.local_rows(DATA / "mmlu_pro/question.jsonl")), "arc-challenge"
            )

    def test_arc_numeric_labels_and_unconstrained_answers(self):
        self.convert("arc-challenge", self.arc)
        doc = json.loads(self.output.read_text())
        self.assertEqual(doc["answer"], "B")
        self.assertIn("\nA. x\nB. y\nC. z<assistant>", doc["prompt"])
        self.assertTrue(doc["prompt"].endswith(common.SUFFIX))
        self.assertIs(self.tok.options["enable_thinking"], False)
        specs = tasks.task_specs(self.config)
        task = tasks.lm_task("hard", specs["hard"])
        self.assertEqual(task["generation_kwargs"]["max_gen_toks"], 1)
        grade = task["process_results"]
        self.assertEqual(grade(doc, [" B"]), {"exact_match": 1.0})
        for text in ("2", "A", "B or C", "b", ""):
            self.assertEqual(grade(doc, [text]), {"exact_match": 0.0})
        self.config.write_text(self.task + "    max_gen_toks: 2\n")
        with self.assertRaisesRegex(ValueError, "max_gen_toks"):
            tasks.task_specs(self.config)

    def test_mmlu_no_leakage_and_bucket(self):
        self.convert("mmlu-pro", self.mmlu)
        doc = json.loads(self.output.read_text())
        self.assertEqual(doc["id"], "0")
        self.assertEqual(doc["option_count"], 10)
        self.assertNotIn("Never show", self.output.read_text())
        specs = tasks.task_specs(self.config)
        raw = single_result("hard", doc, "exact_match", 1.0)
        self.assertEqual(
            tasks.extract(raw, specs)["hard"]["buckets"], {"math": {"n": 1, "score": 100}}
        )

    def test_rejects_label_mismatch_duplicates_and_partial_outputs(self):
        self.output.write_text("untouched")
        for args in [
            ("arc-challenge", self.arc, {**self.arc, "answerKey": "4"}),
            ("arc-challenge", self.arc, self.arc),
            ("mmlu-pro", {**self.mmlu, "answer_index": 1}),
            ("mmlu-pro", {**self.mmlu, "answer_index": True}),
            ("mmlu-pro", {**self.mmlu, "options": ["a", "b"]}),
        ]:
            with self.subTest(task=args[0]), self.assertRaises(SystemExit):
                self.convert(*args)
            self.assertEqual(self.output.read_text(), "untouched")

    def test_rejects_truncation_token_changes_and_unrepresentable_letters(self):
        self.convert("arc-challenge", self.arc)
        doc = json.loads(self.output.read_text())
        specs = tasks.task_specs(self.config)
        args = SimpleNamespace(
            backend="vllm", model=self.root, max_model_len=4096, apply_chat_template=False
        )
        tasks.check_rendered(specs, args)
        args.max_model_len = doc["prompt_tokens"]
        with self.assertRaisesRegex(ValueError, "truncate"):
            tasks.check_rendered(specs, args)
        args.max_model_len += 1
        self.output.write_text(json.dumps({**doc, "prompt": "extra" + doc["prompt"]}))
        with self.assertRaisesRegex(ValueError, "tokens changed"):
            tasks.check_rendered(specs, args)
        with patch.object(self.tok, "decode", return_value="bad"), self.assertRaises(SystemExit):
            self.convert("arc-challenge", self.arc)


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
        spec = tasks.local_spec("board", {"data_path": "board.jsonl", "grader": "pencil_board"})
        with patch.object(common, "load_puzzle", return_value=board) as fresh:
            score = tasks.lm_task("board", spec)["process_results"]
            self.assertEqual(
                score({"answer": url}, ['["cursor,1,1","key,2"]']), {"pencil_board": 1}
            )
            self.assertFalse(graders.pencil_board('["mouse,left,1,1"]', url))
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
                self.assertFalse(graders.pencil_board(text, url))
            self.assertEqual(fresh.call_count, 2)
        with self.assertRaises(ValueError):
            common.check_puzzle_url("https://invalid.example/p?sudoku/1/1/a")

    def test_json_equal_extracts_fenced_payload(self):
        gold = json.dumps(["mouse,left,1,1", "key,2"])
        pred = 'Sure.\n```json\n["mouse,left,1,1", "key,2"]\n```\n'
        self.assertTrue(graders.json_equal(pred, gold))
        self.assertFalse(graders.json_equal('["mouse,left,1,2"]', gold))

    def test_json_equal_distinguishes_null_booleans_and_numbers(self):
        for invalid in ("", "not JSON", "```json\n[```", "[" * 1500):
            self.assertFalse(graders.json_equal(invalid, "null"))
        self.assertTrue(graders.json_equal("```json\nnull\n```", "null"))
        self.assertFalse(graders.json_equal("[true]", "[1]"))
        self.assertFalse(graders.json_equal('{"a": [0]}', '{"a": [false]}'))
        self.assertTrue(graders.json_equal('{"a": [1.0, true]}', '{"a": [1, true]}'))

    def test_mrcr_prefix_once_no_strip_and_default_matcher(self):
        self.assertEqual(graders.mrcr_score(" pa", "pa", "p"), 0.0)
        self.assertEqual(graders.mrcr_score("pa", "a", "p"), 1.0)
        self.assertEqual(graders.mrcr_score("ppa", "pa", "p"), 2 / 3)
        self.assertEqual(graders.mrcr_score("pa ", "pa", "p"), 2 / 3)
        self.assertEqual(graders.mrcr_score("ptide", "pdiet", "p"), 0.25)
        self.assertEqual(graders.mrcr_score("px" + "a" * 300, "py" + "a" * 300, "p"), 0.0)
        with self.assertRaises(ValueError):
            graders.mrcr_score("a", "a", "")


if __name__ == "__main__":
    unittest.main()
