# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic CPU tests for the offline long-context adapters."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.autoquant.benchmarks import generate, run
from tools.autoquant.benchmarks.adapters import long_context as lc
from tools.autoquant.benchmarks.adapters import prepare


class ChatTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        self.options = kwargs
        extra_keys = any(set(m) != {"role", "content"} for m in messages)
        if tokenize or not add_generation_prompt or extra_keys:
            raise AssertionError("expected prompt-only messages and a generation marker")
        return "".join(f"<{m['role']}>{m['content']}" for m in messages) + "<assistant>"

    def encode(self, text, *, truncation, add_special_tokens):
        if truncation or add_special_tokens:
            raise AssertionError("must count the complete rendered prompt as-is")
        return range(len(text))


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


class LongContextTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.parser = argparse.ArgumentParser()
        lc.add_parsers(self.parser.add_subparsers(required=True))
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
        self.source = self.root / "input.jsonl"
        self.output = self.root / "out.jsonl"
        self.pack = self.root / "aa"
        self.aa = ["aa-lcr", "--input", str(self.source), "--output", str(self.pack)]
        self.aa += ["--documents", str(self.docs)]
        self.mrcr = ["mrcr", "--input", str(self.source), "--output", str(self.output)]
        self.mrcr += ["--hf", str(self.root), "--max-model-len", "16384", "--max-gen-toks", "64"]

    def write_rows(self, *rows):
        self.source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def dispatch(self, argv):
        args = self.parser.parse_args(argv)
        return args.handler(args)

    def test_aa_exact_template_order_and_separate_gold(self):
        body = "文" * 300000 + " END"
        (self.folder / "z.txt").write_text(body, encoding="utf-8")
        row = dict(self.question, id="wrong", prompt="GOLD_ONLY")
        self.write_rows(dict(row, data_source_filenames="z.txt;a.txt"))
        self.assertEqual(lc.main(self.aa), self.pack)
        row = json.loads((self.pack / "prompts.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(set(row), {"id", "prompt", "benchmark", "generation_only"})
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
            run.check_local_task(self.pack / "prompts.jsonl")
        (self.root / "config.json").write_text('{"text_config":{"max_position_embeddings":4000}}')
        self.assertEqual(lc.context_limit(self.root, ChatTokenizer(), 10000), 4000)

    def test_long_qwen3_context_is_explicit_and_keeps_checkpoint_unchanged(self):
        path = self.root / "config.json"
        config = {"model_type": "qwen3", "max_position_embeddings": 40960, "rope_theta": 1000000}
        path.write_text(json.dumps(config))
        tok = ChatTokenizer()
        self.assertEqual(lc.context_limit(self.root, tok, 150000), 40960)
        rope = generate.qwen3_yarn(self.root)
        self.assertEqual(lc.context_limit(self.root, tok, 150000, rope=rope), 131072)
        overrides = generate.yarn_overrides(rope)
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
                generate.qwen3_yarn(self.root)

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

    def test_mrcr_local_chat_metadata_and_filters(self):
        row = mrcr_row(padding="x" * 5000)
        self.write_rows(mrcr_row("A", 4), mrcr_row("B"), row, {"invalid": True})
        module = Mock()
        load = module.AutoTokenizer.from_pretrained
        load.return_value = ChatTokenizer()
        with patch.dict(sys.modules, transformers=module):
            path = lc.main(self.mrcr + ["--needles", "2", "--length-bin", "8k", "--limit", "1"])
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

    @patch.object(lc, "_tokenizer", return_value=ChatTokenizer())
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
        with patch.object(lc, "_o200k", return_value=counter):
            self.dispatch(self.mrcr + ["--o200k-base", "fixture", "--length-bin", "8k"])
        item = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual((item["bin_tokens"], item["length_source"]), (8192, "o200k_base"))
        self.assertGreater(item["prompt_tokens"], 8192)

    @patch.object(lc, "_tokenizer", return_value=ChatTokenizer())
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
        with patch.object(lc, "_tokenizer", return_value=tokenizer):
            with self.assertRaisesRegex(ValueError, "context=192"):
                self.dispatch(self.mrcr)
            self.assertFalse(self.output.exists())
            tokenizer.model_max_length += 1
            self.assertEqual(self.dispatch(self.mrcr), self.output)

    def test_mrcr_dispatch_score_and_buckets(self):
        self.write_rows(mrcr_row())
        tokenizer = ChatTokenizer()
        cfg = self.root / "tasks.yaml"
        task = "tasks:\n  chat:\n    data_path: out.jsonl\n    grader: mrcr\n"
        args = SimpleNamespace(
            model=self.root, backend="vllm", apply_chat_template=False, max_model_len=250
        )
        with patch.object(lc, "_tokenizer", return_value=tokenizer):
            prepare.main(self.mrcr + ["--no-thinking"])
            self.assertEqual(tokenizer.options, {"enable_thinking": False})
            doc = json.loads(self.output.read_text())
            cfg.write_text(task)
            specs = run.task_specs(cfg)
            run.check_rendered(specs, args)
            for invalid in ({"prefix": "changed"}, {"length_bin": "1m"}, {"length_source": "x"}):
                self.output.write_text(json.dumps({**doc, **invalid}))
                with self.assertRaises(ValueError):
                    run.task_specs(cfg)
            self.output.write_text(json.dumps({**doc, "bin_tokens": doc["bin_tokens"] + 1}))
            with self.assertRaisesRegex(ValueError, "bin token count"):
                run.check_rendered(specs, args)
            self.output.write_text(json.dumps(doc))
            backend = SimpleNamespace(
                tokenizer=tokenizer, max_length=250, tok_encode=lambda _: [5]
            )
            with self.assertRaisesRegex(ValueError, "tokens changed"):
                run.check_rendered(specs, args, backend)
            args.max_model_len = 180
            with self.assertRaisesRegex(ValueError, "truncate"):
                run.check_rendered(specs, args)
            args.apply_chat_template = True
            with self.assertRaisesRegex(ValueError, "no extra"):
                run.check_rendered(specs, args)
        for bad in ("    until: [stop]\n", "    metric: exact_match,none\n"):
            cfg.write_text(task + bad)
            with self.assertRaises(ValueError):
                run.task_specs(cfg)
        local = run.lm_task("chat", specs["chat"])
        self.assertEqual(local["generation_kwargs"]["until"], [])
        process = local["process_results"]
        self.assertEqual(process(doc, [doc["answer"]]), {"mrcr": 1.0})
        self.assertEqual(process(doc, [" " + doc["answer"]]), {"mrcr": 0.0})
        sample = {
            "doc": doc,
            "arguments": [[doc["prompt"]]],
            "doc_hash": "d",
            "prompt_hash": "p",
            "target_hash": "t",
            "mrcr": 0.5,
        }
        results = {
            "results": {"chat": {"mrcr,none": 0.5}},
            "higher_is_better": {"chat": {"mrcr": True}},
            "n-samples": {"chat": {"effective": 1}},
            "versions": {"chat": 1},
            "samples": {"chat": [sample]},
        }
        row = run.extract(results, specs)["chat"]
        self.assertEqual(row["buckets"], {"hf_chat/2needle/lt4k": {"n": 1, "score": 50}})
        sample["arguments"] = [["changed"]]
        with self.assertRaisesRegex(ValueError, "rendered prompt"):
            run.extract(results, specs)

    def test_local_only_and_no_source_overwrite(self):
        with self.assertRaisesRegex(ValueError, "local tokenizer"):
            lc._tokenizer(self.root / "not-a-local-checkpoint")
        self.write_rows(mrcr_row())
        self.output.write_text("another shard", encoding="utf-8")
        self.mrcr.insert(3, str(self.output))
        with patch.object(lc, "_tokenizer", return_value=ChatTokenizer()):
            with self.assertRaisesRegex(ValueError, "overwrite"):
                self.dispatch(self.mrcr + ["--limit", "1"])
        self.assertEqual(self.output.read_text(encoding="utf-8"), "another shard")

    def test_mrcr_bins(self):
        self.assertEqual(lc._length_bin(4095), "lt4k")
        self.assertEqual(lc._length_bin(4096), "8k")
        self.assertEqual(lc._length_bin(8192), "8k")
        self.assertEqual(lc._length_bin(8193), "16k")
        self.assertEqual(lc._length_bin(1048576), "1m")
        self.assertEqual(lc._length_bin(1048577), "gt1m")

    def test_mrcr_prefix_once_no_strip_and_default_matcher(self):
        self.assertEqual(lc.mrcr_score(" pa", "pa", "p"), 0.0)
        self.assertEqual(lc.mrcr_score("pa", "a", "p"), 1.0)
        self.assertEqual(lc.mrcr_score("ppa", "pa", "p"), 2 / 3)
        self.assertEqual(lc.mrcr_score("pa ", "pa", "p"), 2 / 3)
        self.assertEqual(lc.mrcr_score("ptide", "pdiet", "p"), 0.25)
        self.assertEqual(lc.mrcr_score("px" + "a" * 300, "py" + "a" * 300, "p"), 0.0)
        with self.assertRaises(ValueError):
            lc.mrcr_score("a", "a", "")


if __name__ == "__main__":
    unittest.main()
