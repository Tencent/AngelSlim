# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The numerical parts of the optional CUDA adapter can be checked on CPU."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from tools.autoquant.judger import emulation, qdq


@unittest.skipUnless(find_spec("torch"), "requires torch")
class ActivationTest(unittest.TestCase):
    def test_mxfp8_rounds_independent_blocks_and_preserves_zero(self):
        import torch

        blocks = torch.tensor([1, 1.0625, 1.1875, 448] * 8)
        ref = torch.tensor([1, 1, 1.25, 448] * 8)
        x = torch.cat((blocks, blocks * 128, torch.zeros_like(blocks)))
        expected = torch.cat((ref, ref * 128, torch.zeros_like(ref)))
        torch.testing.assert_close(qdq.mxfp8_qdq(x), expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "divisible"):
            qdq.mxfp8_qdq(x[:-1])

    def test_routed_linears_are_selected_by_leaf_and_require_execution(self):
        import torch

        torch.manual_seed(6)
        for mode in ("w", "wa"):
            model = torch.nn.Module()
            for name in ("routed_expert_up_proj", "routed_expert_down_proj", "up_proj"):
                layer = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
                layer.quant_method = type("UnquantizedLinearMethod", (), {})()
                setattr(model, name, layer)
            other = model.up_proj.weight.clone()
            original = model.routed_expert_up_proj.weight.clone()
            evidence = qdq.install(model, {"routed_expert_mxfp8": mode})
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                evidence()
            x = torch.randn(5, 32, dtype=torch.bfloat16)
            x_q = qdq.mxfp8_qdq(x) if mode == "wa" else x
            with torch.inference_mode():
                got = model.routed_expert_up_proj(x)
                model.routed_expert_down_proj(x)
                torch.testing.assert_close(got, x_q @ qdq.mxfp8_qdq(original).T)
            self.assertEqual(evidence()["modules"], 2)
            torch.testing.assert_close(model.up_proj.weight, other)
        with self.assertRaisesRegex(ValueError, "no modules"):
            qdq.install(torch.nn.Module(), {"routed_expert_mxfp8": "w"})

    def test_projection_aliases_layout_and_one_scale_per_expert(self):
        import torch

        torch.manual_seed(4)
        w13 = torch.randn(2, 64, 32, dtype=torch.bfloat16)
        w13[1] *= 1024
        w2 = torch.randn(2, 32, 32, dtype=torch.bfloat16)
        w2[0].zero_()
        self.assertEqual(qdq.projections("up,gate"), qdq.projections("gate_up"))
        self.assertEqual(qdq.projections("down,gate_up"), qdq.projections("all"))
        for invalid in ("", "router", "up,", "gate+up"):
            with self.assertRaises(ValueError):
                qdq.projections(invalid)
        for selection in ("gate", "up", "down", "gate_up", "gate,down", "all"):
            a, b = w13.clone(), w2.clone()
            selected = qdq.projections(selection)
            qdq.round_projections(a, b, selected)
            for name, old, new in zip(
                ("gate", "up", "down"),
                (*w13.chunk(2, 1), w2),
                (*a.chunk(2, 1), b),
            ):
                self.assertEqual(torch.equal(new, old), name not in selected)
            self.assertTrue(torch.isfinite(b).all())
            self.assertEqual(b[0].count_nonzero().item(), 0)
            if selection == "all":
                for j in range(2):
                    expected = emulation.per_token_nvfp4(w13[j].reshape(1, -1))
                    torch.testing.assert_close(a[j], expected.reshape_as(a[j]))

    def test_explicit_mixed_expert_modes(self):
        with patch.object(emulation, "expert_formats", return_value={"NVFP4", "MXFP8"}):
            for mode in ("emulation", "emulation_pertoken"):
                for skip in (None, "all", "nvfp4", "mxfp8"):
                    worker = emulation.expert_worker("model", mode, skip)
                    nv, mx = emulation.WORKERS[worker.split(".")[-1]]
                    self.assertEqual(mx == "none", skip in ("mxfp8", "all"))
                    self.assertEqual(nv == "none", skip in ("nvfp4", "all"))
                    layers = [
                        dict(
                            kind="moe",
                            format=fmt,
                            backend="EMULATION",
                            activation_scale=scale,
                            precision=f"W{bits}A{16 if scale == 'none' else bits}",
                        )
                        for fmt, scale, bits in (("NVFP4", nv, 4), ("MXFP8", mx, 8))
                    ]
                    actual = {"workers": [{"layers": layers}]}
                    emulation.verify_expert_worker(actual, worker, "model")
                    layers.pop()
                    with self.assertRaisesRegex(ValueError, "every rank"):
                        emulation.verify_expert_worker(actual, worker, "model")

    def test_activation_evidence_is_not_inferred_from_the_weight_format(self):
        from tools.autoquant.judger import execution

        method = type("Mxfp8EmulatedMethod", (), {})()
        kernel = SimpleNamespace(autoquant_scale="block", autoquant_ran=False)
        method.fp8_backend = "EMULATION"
        method.moe_kernel = SimpleNamespace(fused_experts=kernel)
        layer = SimpleNamespace(quant_method=method)
        with self.assertRaisesRegex(ValueError, "both GEMMs"):
            execution.describe(layer)
        kernel.autoquant_ran = True
        self.assertEqual(execution.describe(layer)[5:], ("W8A8", "block"))
        kernel.autoquant_scale = "none"
        self.assertEqual(execution.describe(layer)[5:], ("W8A16", "none"))

    def test_swiglu_clips_asymmetrically(self):
        import torch

        for dtype in (torch.float32, torch.bfloat16):
            gate = torch.tensor([-13, -3, 0, 7, 14], dtype=dtype)
            up = torch.tensor([16, 2, 0, -15, 13], dtype=dtype)
            ref = torch.nn.functional.silu(torch.minimum(gate, gate.new_tensor(10)))
            ref *= torch.tensor([10, 2, 0, -10, 10], dtype=dtype)
            actual = emulation.clamped_swiglu(torch.cat([gate, up]), 10)
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
            with self.assertRaises(ValueError):
                emulation.clamped_swiglu(gate, 10)

    def test_e2m1_ties_and_zero_rows(self):
        import torch

        x = torch.tensor([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 5.5, 6])
        rounded = torch.tensor([0, 0, 0.5, 1, 1, 1, 1.5, 2, 2, 2, 3, 4, 4, 4, 6, 6])
        for dtype in (torch.float32, torch.bfloat16):
            rows = torch.stack((x, -x * 256, x * 0)).to(dtype)
            ref = torch.stack((rounded, -rounded * 256, x * 0)).to(dtype)
            torch.testing.assert_close(emulation.per_token_nvfp4(rows), ref, atol=0, rtol=0)
            self.assertEqual(emulation.per_token_nvfp4(rows[:0]).shape, (0, 16))
            with self.assertRaises(ValueError):
                emulation.per_token_nvfp4(rows[:, :15])

    def test_block_scales_and_row_independence(self):
        import torch

        generator = torch.Generator().manual_seed(48)
        x = torch.randn((5, 64), generator=generator) * torch.tensor([1, 1e-4, 100, 0, 1])[:, None]
        x[0, :16] = 0
        x[1, 32:] *= 0.01
        actual = emulation.per_token_nvfp4(x)
        # Independent oracle: enumerate the eight representable magnitudes instead
        # of computing a bin spacing. Prefer the even code at exact midpoints.
        levels = x.new_tensor([0, 1, 2, 4, 0.5, 1.5, 3, 6])
        for row, got in zip(x, actual):
            torch.testing.assert_close(emulation.per_token_nvfp4(row[None])[0], got)
            global_scale = 2688 / row.abs().max().clamp_min(1e-30)
            for block, out in zip(row.split(16), got.split(16)):
                packed = (block.abs().max() / 6 * global_scale).clamp_max(448)
                scale = packed.to(torch.float8_e4m3fn).float() / global_scale
                distances = (levels * scale - block.abs()[:, None]).abs()
                ref = block.sign() * levels[distances.argmin(-1)] * scale
                torch.testing.assert_close(out, ref)
