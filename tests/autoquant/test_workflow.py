# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""CLI, search workflow and eligibility checks after the PTQ handoff."""

import copy
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from evaluation import local_lmeval as tasks
from evaluation.data_utils import model_id, read_json, write_json
from tools.autoquant import expctl, track
from tools.autoquant.benchmarks import results, run
from tools.autoquant.judger import execution
from tools.autoquant.judger.metrics import TIE_BREAK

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

    def test_cli_updates_producer_state(self):
        run = self.work / "demo"
        expctl.record(run, "anchor", "quantized", ckpt=run / "out")
        cli = "tools/autoquant/expctl.py"
        self.cli(cli, "--run-dir", run, "set", "anchor", "--stage", "scoring")
        state = json.loads(self.cli(cli, "ls", "--json", "--run-dir", run))
        self.assertEqual(state[0]["stage"], "scoring")
        self.assertEqual(state[0]["ckpt_path"], str((run / "out").resolve()))
        journal = (self.work / "MEMORY.md").read_text()
        self.assertIn("quantized", journal)
        self.assertIn("scoring", journal)
        with self.assertRaisesRegex(ValueError, "unknown artifacts"):
            expctl.record(run, "anchor", "done", typo="missing")
        self.assertEqual(json.loads((run / "anchor/state.json").read_text()), state[0])

    def test_calibration_cli_preserves_source_and_sample_id(self):
        src = self.work / "input.jsonl"
        src.write_text('{"id":"row","text":"example","source":"local"}\n', encoding="utf-8")
        out = self.work / "calibration/ptq_data.jsonl"
        self.cli("tools/autoquant/quant/prepare.py", "--src", src, "--out", out)
        self.assertEqual(
            json.loads(out.read_text()),
            {"id": "row:0", "source": "local", "applied_message": "example", "images": []},
        )

    def test_skill_entry_and_local_links(self):
        folder = ROOT / "skills/quant-search"
        body = (folder / "SKILL.md").read_text(encoding="utf-8")
        metadata = yaml.safe_load(body.split("---", 2)[1])
        self.assertTrue(metadata["name"])
        self.assertTrue(metadata["description"])
        docs = list((ROOT / "tools/autoquant").rglob("*.md"))
        docs.extend(
            ROOT / "dataset" / p for p in ("README.md", "NOTICE.md", "apex_2025/README.md")
        )
        docs.append(ROOT / "evaluation/README.md")
        docs.extend(folder.rglob("*.md"))
        for doc in docs:
            text = doc.read_text(encoding="utf-8")
            for target in re.findall(r"\]\(([^)]+)\)", text):
                local = target.partition("#")[0]
                if local and not local.startswith(("https://", "http://")):
                    self.assertTrue((doc.parent / local).exists(), f"{doc}: {target}")
            for block in re.findall(r"```bash\n(.*?)```", text, re.DOTALL):
                subprocess.run(["bash", "-n"], input=block, text=True, check=True)
            if folder in doc.parents:
                for block in re.findall(r"```yaml\n(.*?)```", text, re.DOTALL):
                    yaml.safe_load(block)

    def test_score_queue_keeps_checkpoint_and_diagnostic_names_separate(self):
        def queue(*args, **options):
            # Replace only the child command, so the shipped shell does all parsing.
            cmd = 'python3() { printf "%q " "$@"; printf "\\n"; }; source "$@"'
            result = subprocess.run(
                ["bash", "-c", cmd, "test", str(ROOT / "tools/autoquant/judger/score.sh"), *args],
                cwd=self.work,
                env={"PATH": os.environ["PATH"], "RUN_DIR": str(self.work), **options},
                text=True,
                capture_output=True,
                check=True,
            )
            return [shlex.split(line) for line in result.stdout.splitlines()]

        calls = queue("a", "a@act", "a@re_w", "a@re_wa", "--", "--tp", "2")
        self.assertEqual(len(calls), 4)
        for args, name in zip(calls, ("a", "a_act", "a_re_w", "a_re_wa")):
            self.assertEqual(args[args.index("--model") + 1], str(self.work / "checkpoints/a/out"))
            self.assertEqual(args[args.index("--name") + 1], name)
            self.assertIn("--skip-done", args)
            self.assertEqual(args[-2:], ["--tp", "2"])
            if name != "a":
                self.assertIn(str(self.work / "diagnostics/a"), args)
        self.assertIn("--linear-act-probe", calls[1])
        self.assertIn("w", calls[2])
        self.assertIn("wa", calls[3])
        (control,) = queue("a", SKIP_DONE="0", OUT="another directory")
        self.assertNotIn("--skip-done", control)
        self.assertIn("another directory", control)
        for invalid in (("a@bad",), ("a", "--", "--name", "bf16"), ("a", "--", "--model=base")):
            with self.assertRaises(subprocess.CalledProcessError):
                queue(*invalid)

    def test_cli_help_works_outside_the_checkout(self):
        tools = ["check_runtime", "expctl", "track"]
        tools.extend(
            f"quant/{name}"
            for name in (
                "check_calib_data",
                "genconfig",
                "mix_calib_quota",
                "prepare",
                "run_ptq",
                "splice",
            )
        )
        tools.extend(
            f"judger/{name}" for name in ("build_val_set", "kl_score", "report", "gen_sensitivity")
        )
        for name in tools:
            script = f"tools/autoquant/{name}.py"
            with self.subTest(script=script):
                self.assertIn("--help", self.cli(script, "--help"))
        self.cli("evaluation/prepare_eval_data.py", "example-yaml", "--output", "example.yaml")
        specs = yaml.safe_load((self.work / "example.yaml").read_text())["tasks"]
        self.assertTrue(specs)
        for name, spec in specs.items():
            tasks.local_spec(name, spec)

    def test_standalone_evaluation_does_not_import_the_search_tools(self):
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                "import sys; sys.path.insert(0, sys.argv[1]); "
                "sys.modules['tools'] = sys.modules['dataset'] = None; "
                "from evaluation import generate_answers, local_lmeval, prepare_eval_data",
                str(ROOT),
            ],
            cwd=self.work,
            check=True,
        )
        plain = self.cli("evaluation/generate_answers.py", "--help")
        self.assertIn("--config", self.cli("tools/autoquant/benchmarks/run.py", "--help"))
        with_kernels = self.cli("tools/autoquant/benchmarks/run.py", "generate", "--help")
        for flag in ("--prompts", "--preflight", "--max-gen-toks", "--qwen3-yarn"):
            self.assertIn(flag, plain)
            self.assertIn(flag, with_kernels)
        self.assertNotIn("--mxfp8-linear-qdq", plain)
        self.assertIn("--mxfp8-linear-qdq", with_kernels)

    def test_distributed_questions_are_data_not_model_outputs(self):
        sizes = {}
        for name in ("arc_challenge", "mmlu_pro", "pencil", "mrcr", "aa_lcr", "critpt"):
            with self.subTest(dataset=name):
                path = ROOT / "dataset" / name / "question.jsonl"
                with path.open(encoding="utf-8") as stream:
                    rows = [json.loads(line) for line in stream if line.strip()]
                self.assertTrue(rows)
                sizes[name] = len(rows)
                self.assertEqual(len({row["question_id"] for row in rows}), len(rows))
                for row in rows:
                    self.assertEqual(row["category"], name)
                    self.assertTrue(row["turns"][0].strip())
                    self.assertFalse(
                        {"answer_code", "solution_enc", "completion", "cot_content"} & row.keys()
                    )
        # No dependency on a licensed local Apex file, a private document tree or Node.js.
        for name in ("critpt", "pencil"):
            extra = ["--board"] if name == "pencil" else []
            path = ROOT / "dataset" / name / "question.jsonl"
            self.cli(
                f"dataset/{name}/prepare_{name}.py", "--input", path, "--output", name, *extra
            )
            out = self.work / ("critpt/prompts.jsonl" if name == "critpt" else "pencil")
            self.assertEqual(len(out.read_text(encoding="utf-8").splitlines()), sizes[name])


def evaluation(accuracy=0.82, loss=0.25):
    return {
        "results": {"qa": {"exact_match,none": accuracy}, "other": {"loss,none": loss}},
        "n-samples": {name: {"effective": 1} for name in ("qa", "other")},
        "higher_is_better": {"qa": {"exact_match": True}, "other": {"loss": False}},
        "versions": {"qa": 1, "other": 2},
        "samples": {
            name: [{"prompt_hash": name, "doc_hash": "doc", "target_hash": "label"}]
            for name in ("qa", "other")
        },
    }


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "runs/demo"
        self.config = self.root / "tasks.yaml"
        self.config.write_text(
            "tasks:\n"
            "  qa: {data_path: held_out.jsonl, allowed_drop: 2}\n"
            '  other: {metric: "loss,none", scale: 1, allowed_drop: 0.01}\n'
        )
        (self.root / "held_out.jsonl").write_text('{"prompt":"test","answer":"label"}\n')
        self.specs = tasks.task_specs(self.config)

    def test_no_implicit_units_and_no_unverified_pass(self):
        measured = tasks.extract(evaluation(), self.specs)
        base = {"protocol": {"limit": 1}, "baseline": True, "tasks": measured}
        test = {
            "protocol": base["protocol"],
            "baseline": False,
            "tasks": tasks.extract(evaluation(0.80, 0.26), self.specs),
        }
        self.assertEqual(results.compare(base, test)[0], "pass")
        test["tasks"]["other"]["score"] = 0.27
        self.assertEqual(results.compare(base, test)[0], "fail")
        test["tasks"]["other"]["score"] = 0.23
        base["tasks"]["qa"]["allowed_drop"] = test["tasks"]["qa"]["allowed_drop"] = None
        status, details = results.compare(base, test)
        self.assertEqual(status, "unassessed")
        self.assertAlmostEqual(details["qa"]["delta"], -2)
        for key in ("version", "n", "sample_hash", "scale", "metric", "allowed_drop"):
            bad = copy.deepcopy(test)
            bad["tasks"]["qa"][key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                results.compare(base, bad)
        with self.assertRaisesRegex(ValueError, "protocol"):
            results.compare(base, {**test, "protocol": {"limit": 3}})
        with self.assertRaisesRegex(ValueError, "missing benchmark"):
            results.compare(base, {**test, "tasks": {}})

    def test_invalid_task_inputs_are_not_scores(self):
        for bad in (None, float("nan"), True):
            with self.assertRaises(ValueError):
                tasks.extract(evaluation(bad), self.specs)
        raw = evaluation()
        raw["samples"]["qa"] = []
        with self.assertRaisesRegex(ValueError, "incomplete"):
            tasks.extract(raw, self.specs)
        raw = evaluation()
        raw["results"]["qa"] = {"exact_match,other": 1}
        with self.assertRaisesRegex(ValueError, "missing metric"):
            tasks.extract(raw, self.specs)
        for row in ("{}", "{metric: acc, allowed_drop: -1}", "{metric: acc, unknown: x}"):
            self.config.write_text(f"tasks:\n  bad: {row}\n")
            with self.assertRaises(ValueError):
                tasks.task_specs(self.config)

    def test_local_task_rejects_empty_labels_and_test_set_demonstrations(self):
        args = SimpleNamespace(config=self.config, num_fewshot=1)
        with self.assertRaisesRegex(ValueError, "held-out"):
            run.evaluate(args)
        for row in ("", '{"prompt":"Q"}', '{"prompt":"Q","answer":" "}', "null"):
            (self.root / "held_out.jsonl").write_text(row)
            with self.assertRaises(ValueError):
                tasks.task_specs(self.config)

    def test_task_specs_accept_graders_and_hash_is_json_safe(self):
        data = self.root / "apex.jsonl"
        data.write_text(json.dumps({"prompt": "Q", "answer": r"\frac{1}{2}"}) + "\n")
        self.config.write_text(
            "tasks:\n"
            "  apex_2025:\n"
            "    data_path: apex.jsonl\n"
            "    grader: math_boxed\n"
            "    max_gen_toks: 128\n"
            "    allowed_drop: null\n"
        )
        spec = tasks.task_specs(self.config)["apex_2025"]
        self.assertEqual(spec["grader"], "math_boxed")
        self.assertEqual(spec["until"], [])
        fingerprint = tasks.lm_task("apex_2025", spec, for_hash=True)
        self.assertEqual(json.loads(json.dumps(fingerprint))["grader"], "math_boxed")
        task = tasks.lm_task("apex_2025", spec)
        self.assertIn("process_results", task)
        score = task["process_results"]({"answer": r"\frac{1}{2}"}, [r"\boxed{0.5}"])
        self.assertEqual(score["exact_match"], 1.0)

    def test_handoff_and_tracker_do_not_change_stage(self):
        base, ckpt = self.root / "bf16", self.root / "ckpt/v1/out"
        write_json(base / "config.json", {"vocab_size": 20})
        write_json(ckpt / "config.json", {"quantization_config": {"format": "test"}})
        manifest = {"ckpt_id": model_id(ckpt), "inputs": {"model_id": model_id(base)}}
        write_json(self.run / "v1/manifest.json", manifest)
        state = {"name": "v1", "stage": "done", "ckpt_path": str(ckpt)}
        write_json(self.run / "v1/state.json", state)
        write_json(self.run / "v2/state.json", {"stage": "failed", "note": "engine error"})
        memory = self.run.parent / "MEMORY.md"
        memory.write_text("external journal")

        calls = []

        def evaluate(**kwargs):
            calls.append(kwargs)
            return evaluation(0.82 if len(calls) == 1 else 0.81)

        args = ["--backend", "hf", "--run-dir", str(self.run), "--config", str(self.config)]
        module = SimpleNamespace(simple_evaluate=evaluate)
        with (
            patch.dict(sys.modules, {"lm_eval": module}),
            patch.dict(os.environ),
            patch.object(run, "version", return_value="test"),
            patch.object(tasks, "version", return_value="test"),
        ):
            run.main([*args, "--baseline", "--model", str(base)])
            metrics = run.main([*args, "--variant", "v1", "--model", str(ckpt)])
            self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertFalse(calls[0]["confirm_run_unsafe_code"])
        self.assertEqual(calls[1]["tasks"][1], "other")
        data = calls[0]["tasks"][0]["dataset_kwargs"]["data_files"]["test"]
        self.assertEqual(Path(data), self.root / "held_out.jsonl")
        self.assertNotIn("prompt_hash", metrics.read_text())
        self.assertEqual(track.snapshot(self.run)["eligible"], [])
        # HF task scores alone cannot certify the vLLM scoring protocol.
        bench = read_json(metrics)
        baseline_path = self.run / "baseline/metrics.json"
        baseline = read_json(baseline_path)
        protocol = {**bench["protocol"], "backend": "vllm"}
        kl_protocol = {
            "options": protocol["options"],
            "runtime": protocol["runtime"],
            "tie_break": TIE_BREAK,
            "max_tail": 0.1,
        }
        layer = SimpleNamespace(
            quant_method=SimpleNamespace(nvfp4_backend="EMULATION", experts_cls=type("E", (), {}))
        )
        model = SimpleNamespace(named_modules=lambda: [("experts", layer)])
        proof = {"engine": "vllm", "workers": [execution.rank_profile(model, set())]}
        requests = {"moe_backend": "auto"}
        write_json(
            self.run / "kl/kl_v1.json",
            {
                "name": "v1",
                "reference_id": "new-ref",
                "model_id": model_id(ckpt),
                "reference_model_id": model_id(base),
                "mean": {"fkl": 0.01, "ent_w_top1_flip": 0.04},
                "samples": [{"ref_tail": 0.01, "cand_tail": 0.02}],
                "execution": proof,
                "kernels": requests,
                "protocol": kl_protocol,
            },
        )
        self.assertEqual(track.snapshot(self.run)["variants"]["v1"]["verdict"], "incomparable")
        write_json(
            self.run / "baseline/ref/self_check.json",
            {
                "reference_id": "new-ref",
                "mean": {"fkl": 0, "top1_flip": 0},
                "model_id": model_id(base),
                "protocol": kl_protocol,
                "execution": proof,
            },
        )
        self.assertEqual(track.snapshot(self.run)["variants"]["v1"]["verdict"], "incomparable")
        write_json(baseline_path, dict(baseline, protocol=protocol, execution=proof))
        layer.quant_method.nvfp4_backend = "MARLIN"
        other = {"engine": "vllm", "workers": [execution.rank_profile(model, set())]}
        write_json(metrics, dict(bench, protocol=protocol, kernels=requests, execution=other))
        mismatch = track.snapshot(self.run)["variants"]["v1"]
        self.assertEqual(mismatch["verdict"], "incomparable")
        self.assertIn("different actual", mismatch["reason"])
        self.assertIn("W4A4", mismatch["actual_kernels"])
        self.assertIn("W4A16", mismatch["benchmark_kernels"])
        write_json(metrics, dict(bench, protocol=protocol, kernels=requests, execution=proof))
        track.main(["--run-dir", str(self.run)])
        summary = read_json(self.run / "summary.json")
        self.assertEqual(summary["eligible"], ["v1"])
        self.assertEqual(summary["variants"]["v2"]["verdict"], "failed")
        self.assertEqual(memory.read_text(), "external journal")
        self.assertEqual(read_json(self.run / "v1/state.json"), state)
        self.assertIn("engine error", (self.run / "report.md").read_text())
        kl_path = self.run / "kl/kl_v1.json"
        kl = read_json(kl_path)
        # Even if copied into the ordinary KL directory under a matching name,
        # a runtime probe is not evidence for a deployable candidate.
        for extra in ({"diagnostic_only": True}, {"ablation": {"routed_expert_mxfp8": "w"}}):
            write_json(kl_path, {**kl, **extra})
            probe = track.snapshot(self.run)
            self.assertEqual(probe["eligible"], [])
            self.assertIn("diagnostic", probe["variants"]["v1"]["reason"])
        write_json(
            kl_path,
            dict(
                kl, samples=[{"ref_tail": 0.8468, "cand_tail": 0.02}], quality={"rankable": True}
            ),
        )
        diagnostic = track.snapshot(self.run)
        self.assertEqual(diagnostic["eligible"], [])
        self.assertEqual(diagnostic["variants"]["v1"]["verdict"], "unassessed")
        self.assertIn("84.68%", diagnostic["variants"]["v1"]["kl_warning"])
        write_json(kl_path, kl)
        write_json(self.run / "v1/state.json", {**state, "stage": "evaluating"})
        self.assertEqual(track.snapshot(self.run)["eligible"], [])
        write_json(self.run / "v1/state.json", state)
        (self.run / "v1/manifest.json").unlink()
        standalone = track.snapshot(self.run)
        self.assertEqual(standalone["variants"]["v1"]["verdict"], "pass")
        self.assertEqual(standalone["eligible"], [])
        write_json(self.run / "v1/manifest.json", manifest)
        write_json(ckpt / "config.json", {"changed": True})
        self.assertEqual(track.snapshot(self.run)["variants"]["v1"]["verdict"], "incomparable")
        self.assertNotIn("NaN", json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    unittest.main()
