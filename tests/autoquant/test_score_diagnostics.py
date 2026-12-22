# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numerical and protocol tests for teacher likelihood and runtime QDQ contrasts."""

import json
import math
import unittest
from types import SimpleNamespace

import numpy as np

from tools.autoquant.judger import execution, metrics, report


def topk(*rows):
    return metrics.topk_arrays(
        [
            None,
            *[{i: SimpleNamespace(logprob=math.log(p)) for i, p in row.items()} for row in rows],
        ],
        2,
    )


class Diagnostics(unittest.TestCase):
    def test_targets_include_last_token_and_exclude_unpredicted_first(self):
        ref = topk({1: 0.6, 2: 0.3}, {0: 0.4, 1: 0.5}, {3: 0.7, 0: 0.2})
        cand = topk({1: 0.4, 2: 0.5}, {0: 0.6, 2: 0.3}, {3: 0.8, 2: 0.1})
        # Only the middle target is missing on the candidate side. Its loss
        # uses half the tail (V-k=2), not the full mass on the support union.
        row = metrics.score_sample(ref, cand, [2, 1, 1, 3], 4)
        self.assertEqual(row["positions"], 3)
        self.assertEqual(row["covered_positions"], 2)
        self.assertEqual(row["target_in_topk"], 1)
        self.assertAlmostEqual(row["coverage"], 2 / 3)
        self.assertAlmostEqual(row["nll"], -math.log(0.4 * 0.05 * 0.8) / 3, places=6)
        self.assertAlmostEqual(row["nll_ref"], -math.log(0.6 * 0.5 * 0.7) / 3)
        self.assertAlmostEqual(row["nll_cov"], -math.log(0.4 * 0.8) / 2)
        self.assertAlmostEqual(row["nll_ref_cov"], -math.log(0.6 * 0.7) / 2)
        self.assertAlmostEqual(row["dnll"], row["nll_cov"] - row["nll_ref_cov"])
        for key in metrics.NLL_FIELDS:
            self.assertAlmostEqual(row[key.replace("nll", "ppl")], math.exp(row[key]))
        for targets, vocab in (([1, 1, 3], 4), ([2, 1, 1, 4], 4), ([2, 1, 1, 2], 3)):
            with self.assertRaises(ValueError):
                metrics.score_sample(ref, cand, targets, vocab)

    def test_zero_coverage_is_missing_and_ppl_is_exp_of_macro_nll(self):
        dist = topk({1: 0.75, 0: 0.2, 2: 0.05})
        samples = [
            dict(metrics.score_sample(dist, dist, [0, label], 3), source=src, id=i)
            for i, (label, src) in enumerate(((0, "a"), (1, "a"), (2, "b")))
        ]
        self.assertEqual(samples[-1]["coverage"], 0)
        self.assertIsNone(samples[-1]["nll_cov"])
        self.assertIsNone(samples[-1]["ppl_ref_cov"])
        totals = metrics.summarize(samples)
        self.assertIsNone(totals["mean_b"]["dnll"])
        self.assertAlmostEqual(totals["mean_a"]["ppl_cov"], 1 / math.sqrt(0.75 * 0.2), places=6)
        self.assertAlmostEqual(totals["mean"]["ppl_cov"], totals["mean_a"]["ppl_cov"])
        self.assertEqual(totals["mean"]["covered_samples"], 2)
        self.assertEqual(totals["mean"]["dnll"], 0)
        json.dumps(totals, allow_nan=False)

    def test_stable_fkl_is_independent_and_finite_across_chunks(self):
        for p, q in ((0.4, 0.4), (0.5, 0.500001), (0.99, 0.015), (0.1, 1e-280)):
            ref, cand = (topk(*([{0: prob, 1: 1 - prob}] * 257)) for prob in (p, q))
            out = metrics.score_sample(ref, cand)
            self.assertGreaterEqual(out["fkl_stable"], 0)
            self.assertAlmostEqual(out["fkl_stable"], out["fkl"], places=11)
            self.assertLess(out["fkl_formula_err"], 1e-11)
            json.dumps(out, allow_nan=False)
        p, q = np.array([0.5, 0.5]), np.array([0.5 + 1e-10, 0.5 - 1e-10])
        self.assertAlmostEqual(metrics._stable_kl(p, q, np.log(p / q)) / 2e-20, 1, places=5)

    def test_diagnostics_pair_only_the_same_model_and_never_reach_frontier(self):
        dist = topk({0: 0.5, 1: 0.5})
        row = dict(metrics.score_sample(dist, dist, [1, 0], 2), source="local", id="a")
        method = type("UnquantizedLinearMethod", (), {})()
        model = SimpleNamespace(
            named_modules=lambda: [("x", SimpleNamespace(quant_method=method))]
        )
        worker = execution.rank_profile(model, set())
        base = {
            "reference_id": "ref",
            "model_id": "base",
            "protocol": {"tie_break": metrics.TIE_BREAK, "max_tail": 0.1},
            "execution": {"engine": "vllm", "workers": [worker]},
            "samples": [row],
            "bf16_control": True,
        }
        test = dict(base, bf16_control=False, diagnostic_only=True, ablation={"probe": "w"})
        with self.assertRaisesRegex(ValueError, "ablation"):
            report.compare({"test": test}, base)
        tables = report.compare({"test": test}, base, ablation=True)
        self.assertFalse(tables["overall"][0]["frontier"])
        self.assertEqual(tables["overall"][0]["paired_fkl"]["delta"], 0)
        text = report.render(tables, "ref")
        for key in ("ppl_cov", "dnll", "coverage", "fkl_formula_err", "diagnostics only"):
            self.assertIn(key, text)
        with self.assertRaisesRegex(ValueError, "same on-disk"):
            report.compare({"test": dict(test, model_id="other")}, base, ablation=True)


if __name__ == "__main__":
    unittest.main()
