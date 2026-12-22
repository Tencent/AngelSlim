# SPDX-License-Identifier: Apache-2.0
"""Old and new AutoQuant entry points must share one implementation and run directory."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from tools.autoquant import expctl

ROOT = Path(__file__).resolve().parents[2]


class EntryPointTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)

    def cli(self, script, *args):
        # Don't let a parent's cwd or PYTHONPATH hide broken direct-script imports.
        return subprocess.check_output(
            [sys.executable, "-I", "-B", str(ROOT / script), *map(str, args)],
            cwd=self.work,
            text=True,
            timeout=30,
        )

    def test_skill_commands_share_producer_state(self):
        run = self.work / "demo"
        expctl.record(run, "anchor", "quantized", ckpt=run / "out")
        self.cli(
            "skills/quant-search/scripts/expctl.py",
            "--run-dir",
            run,
            "set",
            "anchor",
            "--stage",
            "scoring",
        )
        state = json.loads(self.cli("tools/autoquant/expctl.py", "ls", "--json", "--run-dir", run))
        legacy = self.cli(
            "skills/hy4-quant-search/scripts/expctl.py", "--run-dir", run, "ls", "--json"
        )
        self.assertEqual(state, json.loads(legacy))
        self.assertEqual(state[0]["stage"], "scoring")
        self.assertEqual(state[0]["ckpt_path"], str((run / "out").resolve()))
        self.assertEqual(len((self.work / "MEMORY.md").read_text().splitlines()), 2)
        with self.assertRaisesRegex(ValueError, "unknown artifacts"):
            expctl.record(run, "anchor", "done", typo="missing")
        self.assertEqual(json.loads((run / "anchor/state.json").read_text()), state[0])

    def test_calibration_commands_have_identical_output(self):
        src = self.work / "input.jsonl"
        src.write_text('{"text":"example","source":"local"}\n', encoding="utf-8")
        old, new = self.work / "old.jsonl", self.work / "new.jsonl"
        self.cli("tools/hy4_calib_data.py", "--src", src, "--out", old)
        self.cli("tools/autoquant/quant/prepare.py", "--src", src, "--out", new)
        self.assertEqual(new.read_bytes(), old.read_bytes())
        self.assertEqual(json.loads(new.read_text())["applied_message"], "example")

    def test_skill_entry_and_local_links(self):
        docs = list((ROOT / "tools/autoquant").rglob("*.md"))
        for name in ("quant-search", "hy4-quant-search"):
            folder = ROOT / "skills" / name
            body = (folder / "SKILL.md").read_text(encoding="utf-8")
            metadata = yaml.safe_load(body.split("---", 2)[1])
            self.assertEqual(metadata["name"], name)
            self.assertTrue(metadata["description"])
            self.assertLess(len(body.splitlines()), 500)
            docs.extend(folder.rglob("*.md"))
        for doc in docs:
            text = doc.read_text(encoding="utf-8")
            for target in re.findall(r"\]\(([^)]+)\)", text):
                local = target.partition("#")[0]
                if local and not local.startswith(("https://", "http://")):
                    self.assertTrue((doc.parent / local).is_file(), f"{doc}: {target}")
            for block in re.findall(r"```bash\n(.*?)```", text, re.DOTALL):
                subprocess.run(["bash", "-n"], input=block, text=True, check=True)

    def test_cli_help_works_outside_the_checkout(self):
        for script in (
            "check_runtime.py",
            "quant/check_calib_data.py",
            "quant/genconfig.py",
            "quant/mix_calib_quota.py",
            "quant/run_ptq.py",
            "quant/splice.py",
            "judger/build_val_set.py",
            "judger/kl_score.py",
            "judger/report.py",
            "judger/gen_sensitivity.py",
            "benchmarks/run.py",
            "benchmarks/generate.py",
            "track.py",
        ):
            with self.subTest(script=script):
                self.assertIn("--help", self.cli("tools/autoquant/" + script, "--help"))


if __name__ == "__main__":
    unittest.main()
