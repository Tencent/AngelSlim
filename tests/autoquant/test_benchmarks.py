# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local task and eligibility tests, including handoff from the PTQ producer."""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.autoquant import track
from tools.autoquant.benchmarks import results, run
from tools.autoquant.judger import execution
from tools.autoquant.judger.artifacts import model_id, read_json, write_json
from tools.autoquant.judger.metrics import TIE_BREAK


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
        self.specs = run.task_specs(self.config)

    def test_no_implicit_units_and_no_unverified_pass(self):
        tasks = run.extract(evaluation(), self.specs)
        base = {"protocol": {"limit": 1}, "baseline": True, "tasks": tasks}
        test = {
            "protocol": base["protocol"],
            "baseline": False,
            "tasks": run.extract(evaluation(0.80, 0.26), self.specs),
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
                run.extract(evaluation(bad), self.specs)
        raw = evaluation()
        raw["samples"]["qa"] = []
        with self.assertRaisesRegex(ValueError, "incomplete"):
            run.extract(raw, self.specs)
        raw = evaluation()
        raw["results"]["qa"] = {"exact_match,other": 1}
        with self.assertRaisesRegex(ValueError, "missing metric"):
            run.extract(raw, self.specs)
        for row in ("{}", "{metric: acc, allowed_drop: -1}", "{metric: acc, unknown: x}"):
            self.config.write_text(f"tasks:\n  bad: {row}\n")
            with self.assertRaises(ValueError):
                run.task_specs(self.config)

    def test_local_task_rejects_empty_labels_and_test_set_demonstrations(self):
        args = SimpleNamespace(config=self.config, num_fewshot=1)
        with self.assertRaisesRegex(ValueError, "held-out"):
            run.evaluate(args)
        for row in ("", '{"prompt":"Q"}', '{"prompt":"Q","answer":" "}', "null"):
            (self.root / "held_out.jsonl").write_text(row)
            with self.assertRaises(ValueError):
                run.task_specs(self.config)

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
        write_json(ckpt / "config.json", {"changed": True})
        self.assertEqual(track.snapshot(self.run)["variants"]["v1"]["verdict"], "incomparable")
        self.assertNotIn("NaN", json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    unittest.main()
