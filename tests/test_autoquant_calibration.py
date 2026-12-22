# SPDX-License-Identifier: Apache-2.0
"""Offline checks for the shared calibration CLI; no model or dataset downloads."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from tools import hy4_calib_data
from tools.autoquant.quant import mix_calib_quota, prepare


class ByteTokenizer:
    """A token cut inside an emoji decodes to a replacement character."""

    def encode(self, text, *, add_special_tokens):
        return list(text.encode("utf-8"))

    def decode(self, ids, *, clean_up_tokenization_spaces):
        return bytes(ids).decode("utf-8", errors="replace")


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "raw.jsonl"
        self.out = self.root / "prepared.jsonl"

    def render(self, rows, *options, hf=True, tokenizer=None):
        self.src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        argv = ["--src", str(self.src), "--out", str(self.out), *options]
        if hf:
            argv.extend(["--hf", str(self.root)])
        self.errors = StringIO()
        with (
            patch.object(prepare, "load_tokenizer", return_value=tokenizer or ByteTokenizer()),
            redirect_stdout(StringIO()),
            redirect_stderr(self.errors),
        ):
            prepare.main(argv)
        return list(prepare.jsonl(self.out))

    def test_hy4_entry_point_reuses_calibration_implementation(self):
        for name in hy4_calib_data.__all__:
            self.assertIs(getattr(hy4_calib_data, name), getattr(prepare, name))

    def test_defaults_and_lossless_chunking(self):
        text = "ab猫🙂cd猫xy"
        rows = [{"text": text}, {"text": "end"}]
        whole = self.render(rows, "--ctx", "7", hf=False)
        self.assertEqual([r["applied_message"] for r in whole], [text, "end"])
        for mode in ("whole", "mixed"):
            with self.subTest(mode=mode), self.assertRaises(SystemExit):
                self.render(rows[::-1], "--ctx", "7", "--mode", mode)
            self.assertIn("exceed --ctx", self.errors.getvalue())
            self.assertEqual(list(prepare.jsonl(self.out)), whole)  # no partial replacement
        chunks = self.render(rows, "--ctx", "7", "--mode", "chunked")
        parts = [r["applied_message"] for r in chunks]
        self.assertEqual("".join(parts[:-1]), text)
        self.assertEqual(parts[-1], "end")
        self.assertTrue(all(len(p.encode()) <= 7 for p in parts))

    def test_explicit_utf8_safe_cuts(self):
        rows = [{"text": "你🙂middle🙂好"}]
        for mode, strategy, expected in (
            ("whole", "head", "你🙂mid"),
            ("mixed", "keep-tail", "你🙂好"),
        ):
            with self.subTest(strategy=strategy):
                (row,) = self.render(rows, "--ctx", "10", "--mode", mode, "--truncate", strategy)
                self.assertEqual(row["applied_message"], expected)
                self.assertEqual(row["truncated"], strategy)
                self.assertIn("truncated 1", self.errors.getvalue())
        with self.assertRaises(SystemExit):
            self.render(rows, "--ctx", "2", "--truncate", "head")
        self.assertIn("boundary", self.errors.getvalue())

    def test_limit_precedes_sampling_and_preserves_chat_options(self):
        class ChatTokenizer(ByteTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                self.options = kwargs
                return messages[0]["content"]

        tokenizer = ChatTokenizer()
        first = {
            "messages": [{"role": "user", "content": "abcdefgh"}],
            "reasoning_effort": "high",
            "tools": [{"type": "function"}],
        }
        rows = self.render(
            [first, {"bad": True}],
            "--limit",
            "1",
            "--num-samples",
            "1",
            "--max-length",
            "5",
            "--mode",
            "chunked",
            tokenizer=tokenizer,
        )
        self.assertEqual([row["applied_message"] for row in rows], ["abcd", "efgh"])
        self.assertEqual(tokenizer.options["reasoning_effort"], "high")
        self.assertEqual(tokenizer.options["tools"], first["tools"])
        with self.assertRaises(SystemExit):
            self.render([first], "--limit", "1", "--num-samples", "2")

    def test_mixed_preserves_order_sources_and_last_partial_pack(self):
        rows = [
            {"source": "a", "text": "中"},
            {"source": "a", "input": "x", "output": "y"},
            {"data_source": "b", "text": "b"},
            {"topic": "a", "text": "xy"},
            {"source": "a", "text": "HEADmiddleTAIL"},
            {"source": "a", "text": "🙂"},
            {"source": "a", "text": "end"},
            {"source": "a", "text": "z"},
        ]
        result = self.render(rows, "--mode", "mixed", "--ctx", "8", "--truncate", "keep-tail")
        self.assertEqual(
            [r["applied_message"] for r in result],
            ["中\nxy", "b", "xy", "HEADTAIL", "🙂\nend", "z"],
        )
        ids = [key for r in result for key in r.get("packed_ids", [r["id"]])]
        self.assertEqual(ids, [f"{i}:0" for i in range(len(rows))])
        self.assertEqual([r["source"] for r in result], ["a", "b", "a", "a", "a", "a"])
        spec = self.root / "mix.yaml"
        spec.write_text(
            "picks:\n"
            "  - {src: prepared.jsonl, n: 1, where: {source: b}}\n"
            "  - {src: prepared.jsonl, n: 2, where: {source: a}}\n"
        )
        mixed = list(mix_calib_quota.mix(spec, self.root / "mixed.jsonl"))
        self.assertEqual(sorted(r["source"] for r in mixed), ["a", "a", "b"])

        rows = [{"source": 0, "text": "left"}, {"text": "right"}]
        result = self.render(rows, "--mode", "mixed")
        self.assertEqual([r["source"] for r in result], ["0", "raw"])

    def test_pack_rechecks_non_additive_length_without_truncating(self):
        class ExpandingTokenizer(ByteTokenizer):
            def encode(self, text, **kwargs):
                return super().encode(text, **kwargs) + ([0] * 5 if text == "a\nb" else [])

        result = self.render(
            [{"text": "a"}, {"text": "b"}],
            "--mode",
            "mixed",
            "--ctx",
            "4",
            "--truncate",
            "head",
            tokenizer=ExpandingTokenizer(),
        )
        self.assertEqual([r["applied_message"] for r in result], ["a", "b"])

    def test_images_never_pack_split_or_truncate(self):
        Image.new("RGB", (2, 2), "red").save(self.root / "one.png")
        span = "<｜hy_image▁start｜><｜hy_image▁pad｜><｜hy_image▁end｜>"
        image = {"text": span, "images": ["one.png"]}
        rows = [{"text": "a"}, image, {"text": "b"}]
        result = self.render(rows, "--mode", "mixed")
        self.assertEqual([r["applied_message"] for r in result], ["a", span, "b"])
        (name,) = result[1]["images"]
        self.assertTrue((self.root / "images" / name).is_file())
        for mode, strategy in (("mixed", "head"), ("whole", "keep-tail"), ("chunked", "error")):
            with self.subTest(mode=mode), self.assertRaises(SystemExit):
                self.render(rows, "--ctx", "8", "--mode", mode, "--truncate", strategy)
            self.assertIn("image record", self.errors.getvalue())
            self.assertEqual(list(prepare.jsonl(self.out)), result)
        with self.assertRaises(SystemExit):
            self.render([{"text": "prefix" + span}], "--ctx", "4", "--truncate", "head")
        self.assertIn("without local images", self.errors.getvalue())
        with self.assertRaises(SystemExit):
            self.render([{"messages": [{"content": [{"type": "image"}]}]}], "--mode", "mixed")
        self.assertIn("corresponding local image", self.errors.getvalue())

    def test_rejects_ambiguous_options(self):
        for args in (("--mode", "mixed"), ("--mode", "chunked"), ("--truncate", "head")):
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.render([{"text": "a"}], *args, hf=False)
            self.assertIn("requires --hf", self.errors.getvalue())
        with self.assertRaises(SystemExit):
            self.render([{"text": "a"}], "--mode", "chunked", "--truncate", "keep-tail")
        self.assertIn("cannot be combined", self.errors.getvalue())


if __name__ == "__main__":
    unittest.main()
