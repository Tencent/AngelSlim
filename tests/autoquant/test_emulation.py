# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""The numerical parts of the optional CUDA adapter can be checked on CPU."""

import subprocess
import sys
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.autoquant.judger import emulation, engine, execution
from tools.autoquant.judger.emulation import ablation, nvfp4
from tools.autoquant.judger.emulation.mxfp8 import mxfp8_qdq
from tools.autoquant.judger.emulation.nvfp4_pertoken import per_token_nvfp4


class WorkerTest(unittest.TestCase):
    def test_emulation_imports_without_site_packages(self):
        # CPU tooling and CLI help must not load torch, Triton or vLLM.
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-E",
                "-S",
                "-c",
                "from tools.autoquant.judger import engine; "
                "from tools.autoquant.judger.emulation import (LinearQDQWorker, "
                "probe_expert_worker, is_quantized, ablation, mxfp8, mxfp4, "
                "nvfp4, nvfp4_pertoken)",
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
        )

    def test_explicit_mixed_expert_modes(self):
        with patch.object(emulation, "expert_formats", return_value={"NVFP4", "MXFP8"}):
            for mode in ("emulation", "emulation_pertoken"):
                for skip in (None, "all", "nvfp4", "mxfp8"):
                    args = SimpleNamespace(
                        model="model",
                        moe_backend=mode,
                        linear_backend="auto",
                        moe_weight_only=skip,
                        mxfp8_linear_qdq=False,
                    )
                    options = engine.kernel_options(args)
                    self.assertTrue(options["worker_cls"].endswith(".experts.EmulationWorker"))
                    scales = options["additional_config"]["autoquant_experts"]
                    nv = "static" if mode == "emulation" else "per_token"
                    if skip in ("nvfp4", "all"):
                        nv = "none"
                    mx = "none" if skip in ("mxfp8", "all") else "block"
                    self.assertEqual(scales, {"NVFP4": nv, "MXFP8": mx})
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
                    execution.check_expert_scales({"layers": layers}, scales)
                    with self.assertRaisesRegex(ValueError, "every rank"):
                        execution.check_expert_scales({"layers": layers[:1]}, scales)
        with self.assertRaisesRegex(ValueError, "not present"):
            emulation.expert_scales({"MXFP8"}, "emulation", "nvfp4")

    def test_activation_evidence_is_not_inferred_from_the_weight_format(self):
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


@unittest.skipUnless(find_spec("torch"), "requires torch")
class ActivationTest(unittest.TestCase):
    def test_mxfp8_rounds_independent_blocks_and_preserves_zero(self):
        import torch

        blocks = torch.tensor([1, 1.0625, 1.1875, 448] * 8)
        ref = torch.tensor([1, 1, 1.25, 448] * 8)
        x = torch.cat((blocks, blocks * 128, torch.zeros_like(blocks)))
        expected = torch.cat((ref, ref * 128, torch.zeros_like(ref)))
        torch.testing.assert_close(mxfp8_qdq(x), expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "divisible"):
            mxfp8_qdq(x[:-1])

    @unittest.skipUnless(find_spec("vllm"), "requires vLLM MXFP8 experts")
    def test_mxfp8_compensates_down_input_before_rounding(self):
        import torch
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation

        from tools.autoquant.judger.emulation.mxfp8 import expert_method_cls

        moe = SimpleNamespace(swiglu_limit=7.0)
        cls = expert_method_cls()(moe, weight_only=False).experts_cls
        experts = cls.__new__(cls)
        experts.moe_config = moe
        x = torch.linspace(-3, 5, 64).view(1, -1)
        activation = emulation.clamped_swiglu(x, moe.swiglu_limit)
        output = torch.empty_like(activation)
        experts.activation(MoEActivation.SILU, output, x)
        torch.testing.assert_close(output, mxfp8_qdq(activation))
        experts._angelslim_down_input = lambda y: y.mul_(3)
        experts.activation(MoEActivation.SILU, output, x)
        torch.testing.assert_close(output, mxfp8_qdq(activation * 3))

    def test_linear_hooks_count_only_executed_emulation_kernels(self):
        import torch

        kernel = type("EmulationMxfp8LinearKernel", (), {})
        model = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
        model[0].scheme = SimpleNamespace(kernel=kernel())
        model[1].scheme = SimpleNamespace(kernel=object())
        worker = emulation.LinearQDQWorker()
        worker.get_model = lambda: model
        module = "vllm.model_executor.kernels.linear.mxfp8.emulation"
        with patch.dict(sys.modules, {module: SimpleNamespace(EmulationMxfp8LinearKernel=kernel)}):
            self.assertEqual(worker.autoquant_install_linear_qdq(), 1)
        x = torch.linspace(0, 1, 32)
        model[0](x[:0])
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            worker.evaluation_kernel_profile()
        with self.assertRaisesRegex(ValueError, "already installed"):
            worker.autoquant_install_linear_qdq()
        torch.testing.assert_close(model[1](x), x)
        torch.testing.assert_close(model[0](x), mxfp8_qdq(x))
        model[0](x)
        profile = worker.evaluation_kernel_profile()
        self.assertEqual(profile["layers"][0]["precision"], "W8A8")

    def test_mxfp4_rounds_only_mxfp8_inputs_and_rejects_double_rounding(self):
        import torch

        model = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
        for layer, method in zip(
            model, ("CompressedTensorsW4A4Mxfp4", "CompressedTensorsW4A8Mxfp4")
        ):
            layer.scheme = type(method, (), {})()
            kernel = layer.scheme.kernel = type("EmulationMxfp4LinearKernel", (), {})()
            kernel.config = SimpleNamespace(activation_quant_key=None)
            kernel.executed_activation_key = lambda requested: requested
        worker = emulation.LinearQDQWorker()
        worker.get_model = lambda: model
        control = worker.evaluation_kernel_profile()
        module = "vllm.model_executor.kernels.linear.mxfp8.emulation"
        with patch.dict(sys.modules, {module: SimpleNamespace(EmulationMxfp8LinearKernel=type)}):
            self.assertEqual(worker.autoquant_install_linear_qdq(), 1)
            kernel.config.activation_quant_key = object()
            with self.assertRaisesRegex(ValueError, "weight-only"):
                emulation.mxfp8.install_linear_hooks(model, set())
            kernel.config.activation_quant_key = None
        x = torch.linspace(0, 1, 32)
        torch.testing.assert_close(model[0](x), x)
        torch.testing.assert_close(model[1](x), mxfp8_qdq(x))
        treated = worker.evaluation_kernel_profile()
        self.assertEqual([r["precision"] for r in treated["layers"]], ["W4A16", "W4A8"])
        results = [
            {
                "kernels": {"mxfp8_linear_qdq": active},
                "execution": {"engine": "vllm", "workers": [profile]},
            }
            for active, profile in ((False, control), (True, treated))
        ]
        self.assertEqual(execution.check_candidates(results, ablation=True), "linear_act")
        treated["layers"][1]["activation_scale"] = "block_fp32"
        with self.assertRaisesRegex(ValueError, "requested rounding"):
            execution.check_candidates(results, ablation=True)

    @staticmethod
    def routed_linear():
        import torch

        layer = torch.nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
        layer.quant_method = type("UnquantizedLinearMethod", (), {})()
        return layer

    def test_routed_linears_are_selected_by_leaf_and_require_execution(self):
        import torch

        torch.manual_seed(6)
        for mode in ("w", "wa"):
            model = torch.nn.Module()
            for name in ("routed_expert_up_proj", "routed_expert_down_proj", "up_proj"):
                setattr(model, name, self.routed_linear())
            other = model.up_proj.weight.clone()
            original = model.routed_expert_up_proj.weight.clone()
            worker = emulation.LinearQDQWorker()
            worker.get_model = lambda model=model: model
            modes = {"routed_expert_mxfp8": mode}
            worker.autoquant_install_ablation(modes)
            with self.assertRaisesRegex(ValueError, "fresh worker"):
                worker.autoquant_install_ablation(modes)
            with self.assertRaisesRegex(ValueError, "coverage mismatch"):
                worker.evaluation_kernel_profile()
            x = torch.randn(5, 32, dtype=torch.bfloat16)
            x_q = mxfp8_qdq(x) if mode == "wa" else x
            with torch.inference_mode():
                got = model.routed_expert_up_proj(x)
                model.routed_expert_down_proj(x)
                torch.testing.assert_close(got, x_q @ mxfp8_qdq(original).T)
            evidence = worker.evaluation_kernel_profile()["ablation"]
            self.assertEqual(evidence["modes"], modes)
            self.assertEqual(evidence["modules"], 2)
            self.assertEqual(evidence["algorithm"], "block_mxfp8")
            torch.testing.assert_close(model.up_proj.weight, other)
        with self.assertRaisesRegex(ValueError, "no modules"):
            ablation.install(torch.nn.Module(), {"routed_expert_mxfp8": "w"})

    def test_incomplete_routed_pair_does_not_change_weights(self):
        import torch

        model = torch.nn.Module()
        layer = self.routed_linear()
        model.routed_expert_up_proj = layer
        before = layer.weight.clone()
        with self.assertRaisesRegex(ValueError, "missing or duplicate"):
            ablation.install(model, {"routed_expert_mxfp8": "wa"})
        self.assertTrue(torch.equal(before, layer.weight))
        self.assertFalse(layer._forward_pre_hooks)

    def test_projection_aliases_layout_and_one_scale_per_expert(self):
        import torch

        torch.manual_seed(4)
        w13 = torch.randn(2, 64, 32, dtype=torch.bfloat16)
        w13[1] *= 1024
        w2 = torch.randn(2, 32, 32, dtype=torch.bfloat16)
        w2[0].zero_()
        self.assertEqual(ablation.projections("up,gate"), ablation.projections("gate_up"))
        self.assertEqual(ablation.projections("down,gate_up"), ablation.projections("all"))
        for invalid in ("", "router", "up,", "gate+up"):
            with self.assertRaises(ValueError):
                ablation.projections(invalid)
        for selection in ("gate", "up", "down", "gate_up", "gate,down", "all"):
            a, b = w13.clone(), w2.clone()
            selected = ablation.projections(selection)
            ablation.round_projections(a, b, selected)
            for name, old, new in zip(
                ("gate", "up", "down"),
                (*w13.chunk(2, 1), w2),
                (*a.chunk(2, 1), b),
            ):
                self.assertEqual(torch.equal(new, old), name not in selected)
            self.assertTrue(torch.isfinite(b).all())
            self.assertEqual(b[0].count_nonzero().item(), 0)
            if selection == "all":
                self.assertTrue(torch.equal(a, self.matrix_reference(w13)))
                self.assertTrue(torch.equal(b, self.matrix_reference(w2)))

    @staticmethod
    def matrix_reference(weights):
        """Enumerate E2M1 levels independently, with even codes first on a tie."""
        import torch

        levels = weights.float().new_tensor([0, 1, 2, 4, 0.5, 1.5, 3, 6])
        output = torch.zeros_like(weights)
        for w, out in zip(weights, output):
            matrix = w.float()
            if matrix.abs().max() == 0:
                continue
            gs = 2688 / matrix.abs().max()
            x = matrix.reshape(-1, 16)
            packed = (gs * x.abs().amax(1, keepdim=True) * (1 / 6)).to(torch.float8_e4m3fn)
            scale = packed.float() / gs
            normalized = x.abs() / torch.where(scale == 0, 1, scale)
            closest = (normalized[..., None] - levels).abs().argmin(dim=-1)
            out.copy_((levels[closest] * x.sign() * scale).view_as(w))
        return output

    def test_matrix_rounding_keeps_zero_blocks_and_midpoint_order(self):
        import torch

        rng = torch.Generator().manual_seed(36)
        weights = torch.randn((4, 128, 256), dtype=torch.bfloat16, generator=rng)
        weights[1, :8, :16] = 0
        weights[2] *= 1000
        expected = self.matrix_reference(weights)
        nvfp4.round_experts(weights)
        torch.testing.assert_close(weights, expected, rtol=0, atol=0)

    def test_mxfp4_probe_matches_the_exported_blocks_and_leaves_other_projections_untouched(self):
        import torch

        from angelslim.compressor.quant.ckpt_convert.formats import MXFP4

        generator = torch.Generator().manual_seed(17)
        w13 = torch.randn(2, 64, 64, dtype=torch.bfloat16, generator=generator)
        w13[0, :4, :32].zero_()
        w13[..., 32:] *= 512
        w2 = torch.randn(2, 64, 32, dtype=torch.bfloat16, generator=generator)
        model = torch.nn.Module()
        model.mlp = torch.nn.Module()
        layer = model.mlp.experts = torch.nn.Module()
        layer.w13_weight = torch.nn.Parameter(w13.clone())
        layer.w2_weight = torch.nn.Parameter(w2.clone())
        layer.quant_method = SimpleNamespace(unquantized_backend="TRITON")
        layer.moe_config = SimpleNamespace(is_act_and_mul=True)
        layer.activation = "silu"
        evidence = ablation.install(model, {"moe_mxfp4_proj": ["gate"]})()
        self.assertEqual((evidence["modules"], evidence["algorithm"]), (1, "block_mxfp4"))
        fmt = MXFP4()
        packed, exponents = fmt.rtn(w13[:, :32])
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).reshape(-1, 32)
        scales = torch.exp2(exponents.float().reshape(-1, 1) - 127)
        expected = (fmt._decode(codes) * scales).reshape_as(w13[:, :32]).bfloat16()
        self.assertTrue(torch.equal(layer.w13_weight[:, :32], expected))
        self.assertTrue(torch.equal(layer.w13_weight[:, 32:], w13[:, 32:]))
        self.assertTrue(torch.equal(layer.w2_weight, w2))
        with self.assertRaisesRegex(ValueError, "aligned"):
            ablation.round_projections(w13[:, :, :16], w2[:, :16], ["gate"], "mxfp4")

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
            torch.testing.assert_close(per_token_nvfp4(rows), ref, atol=0, rtol=0)
            self.assertEqual(per_token_nvfp4(rows[:0]).shape, (0, 16))
            with self.assertRaises(ValueError):
                per_token_nvfp4(rows[:, :15])

    def test_block_scales_and_row_independence(self):
        import torch

        generator = torch.Generator().manual_seed(48)
        x = torch.randn((5, 64), generator=generator) * torch.tensor([1, 1e-4, 100, 0, 1])[:, None]
        x[0, :16] = 0
        x[1, 32:] *= 0.01
        actual = per_token_nvfp4(x)
        # Independent oracle: enumerate the eight representable magnitudes instead
        # of computing a bin spacing. Prefer the even code at exact midpoints.
        levels = x.new_tensor([0, 1, 2, 4, 0.5, 1.5, 3, 6])
        for row, got in zip(x, actual):
            torch.testing.assert_close(per_token_nvfp4(row[None])[0], got)
            global_scale = 2688 / row.abs().max().clamp_min(1e-30)
            for block, out in zip(row.split(16), got.split(16)):
                packed = (block.abs().max() / 6 * global_scale).clamp_max(448)
                scale = packed.to(torch.float8_e4m3fn).float() / global_scale
                distances = (levels * scale - block.abs()[:, None]).abs()
                ref = block.sign() * levels[distances.argmin(-1)] * scale
                torch.testing.assert_close(out, ref)
