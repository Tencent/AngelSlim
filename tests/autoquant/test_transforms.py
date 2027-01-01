# SPDX-License-Identifier: Apache-2.0
"""Exercise mixed transform planning, fitting, export and activation replay on CPU."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml
from safetensors.torch import load_file, save_file
from torch import nn

from angelslim.compressor.quant.ckpt_convert import ConvertSpec
from angelslim.compressor.quant.ckpt_convert.convert import Converter, build_groups
from angelslim.compressor.quant.modules.gptq.hessian_store import HessianStore
from angelslim.compressor.transform.flatquant_replay import block_groups, routed_replay
from angelslim.compressor.transform.linear_transforms import (
    SIDECAR,
    export_online,
    install_online,
    right_blocks,
)
from angelslim.compressor.transform.reconstruction import Projection, fit_nmse, solve
from angelslim.compressor.transform.smooth.core.stats_search import (
    TensorReader,
    load_smooth_plan,
    offline_group_specs,
    search_offline_plan,
)
from evaluation.data_utils import write_json
from tools.autoquant.quant import genconfig, run_ptq

ATTN = "model.layers.1.self_attn."
MOE = "model.layers.1.mlp.experts."


class MixedTransforms(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "source"
        self.config = {"model_type": "hy_v4", "num_hidden_layers": 2, "architectures": ["Model"]}
        write_json(self.model / "config.json", self.config)
        rng = torch.Generator().manual_seed(25)
        self.x = torch.randn(8, 32, generator=rng).bfloat16()
        self.weights = {
            "model.layers.0.input_layernorm.weight": torch.ones(32).bfloat16(),
            "model.layers.1.input_layernorm.weight": torch.ones(32).bfloat16(),
            ATTN + "linear_gate.weight": torch.randn(8, 32, generator=rng).bfloat16(),
            ATTN + "q_a_proj.weight": torch.randn(16, 32, generator=rng).bfloat16(),
            ATTN + "compressed_indexer.token_key_projection.weight": self.x.clone(),
            ATTN + "compressed_indexer.head_weight_projection.weight": self.x.clone(),
            MOE + "gate_up_proj": torch.randn(2, 64, 32, generator=rng).bfloat16(),
            MOE + "down_proj": torch.randn(2, 32, 32, generator=rng).bfloat16(),
        }
        save_file(self.weights, self.model / "model.safetensors")
        self.samples = self.root / "smooth"
        self.samples.mkdir()

    def fit(self, groups, samples, model_name="hy4", **options):
        save_file(samples, self.samples / "samples.safetensors")
        stats = {k: {"absmax": x.float().abs().amax(0).tolist()} for k, x in samples.items()}
        write_json(self.samples / "stats.json", {"stats": stats})
        path = search_offline_plan(
            dict(
                model_path=str(self.model),
                model_name=model_name,
                config_groups=groups,
                run_root=str(self.root),
                device="cpu",
                alphas=[0, 0.5, 1],
                minimum_gain=0,
                smooth_min=0.125,
                smooth_max=2,
                **options,
            )
        )
        return ConvertSpec(
            str(self.model), str(self.root), groups, model_name=model_name, smooth_plan=path
        )

    def test_awq_compensates_other_consumers_and_rejects_a_different_plan(self):
        group = {"format": "fp8_block", "targets": ["linear_gate"], "algorithm": ["awq", "rtn"]}
        spec = self.fit({"gate": group}, {ATTN + "linear_gate": self.x})
        converter = Converter(spec, "cpu")
        norm = converter.read("model.layers.1.input_layernorm.weight")
        for leaf in (
            "linear_gate",
            "q_a_proj",
            "compressed_indexer.token_key_projection",
            "compressed_indexer.head_weight_projection",
        ):
            key = ATTN + leaf + ".weight"
            self.assertIn(key, converter.smooth_ops)
            before = self.x.float() @ self.weights[key].float().T
            after = (self.x * norm).float() @ converter.read(key).float().T
            torch.testing.assert_close(after, before)
        group["algorithm"] = ["smooth", "rtn"]
        with self.assertRaisesRegex(ValueError, "plan differs"):
            Converter(spec, "cpu")

    def test_checkpoint_routing_precedes_runtime_aliases(self):
        source = "model.language_model.layers.1.self_attn.o_proj"
        save_file(
            {
                "model.language_model.layers.0.input_layernorm.weight": torch.ones(32),
                source + ".weight": self.x,
            },
            self.model / "model.safetensors",
        )
        reader = TensorReader(self.model, "qwen3_5")
        group = {"format": "mxfp8", "targets": [source], "algorithm": ["ostquant", "rtn"]}
        (plan,) = offline_group_specs(reader, config_groups={"attention": group})
        self.assertEqual(plan["name"], ATTN + "o_proj")
        self.assertEqual(plan["targets"], [source + ".weight"])

    def test_latent_experts_require_separate_replay(self):
        reader = SimpleNamespace(model_name="hy4", config={"routed_expert_hidden_size": 16})
        shared = MOE.replace(".experts.", ".shared_experts.")
        specs = [
            dict(method="flatquant", name=name, targets=[name])
            for name in (MOE + "gate_up_proj", MOE + "down_proj", shared + "down_proj")
        ]
        specs.append(
            dict(
                method="flatquant",
                name=shared + "gate_proj",
                targets=[shared + "gate_proj.weight", shared + "up_proj.weight"],
            )
        )
        with self.assertRaisesRegex(ValueError, "subblock"):
            list(block_groups(reader, specs))
        self.assertEqual(
            set(dict(block_groups(reader, specs, joint_mlp=False))), {"routed_moe", "shared_mlp"}
        )

    def test_learned_sidecar_round_trip(self):
        name = ATTN + "linear_gate"
        group = {"format": "mxfp8", "targets": [name], "algorithm": ["ostquant", "rtn"]}
        spec = self.fit({"linear": group}, {name: self.x}, ostquant={"block_size": 8, "steps": 2})
        converter = Converter(spec, "cpu")
        export_online(spec, self.config)
        meta = self.config["angelslim_linear_transforms"]
        self.assertEqual(meta["architectures"], ["Model"])
        self.assertNotEqual(self.config["architectures"], ["Model"])
        layer = nn.Linear(32, 8, bias=False)
        layer.weight.data.copy_(converter.read(name + ".weight"))
        model = SimpleNamespace(named_modules=lambda: [(name, layer)])
        with self.assertRaisesRegex(ValueError, "targets disagree"):
            install_online(model, checkpoint=self.root, targets=[], model_name="hy4")
        self.assertEqual(
            install_online(model, checkpoint=self.root, targets=meta["targets"], model_name="hy4"),
            1,
        )
        blocks = load_file(self.root / SIDECAR)[name]
        torch.testing.assert_close(
            layer(self.x.float()), right_blocks(self.x.float(), blocks) @ layer.weight.T
        )

    def test_flatquant_routed_block_and_split_expert_basis(self):
        group = {"format": "mxfp8", "targets": [MOE], "algorithm": ["flatquant", "gptq"]}
        gate = MOE + "gate_up_proj"
        samples = {
            gate: self.x,
            gate + ".topk_ids": torch.tensor([[0, 1]] * 8),
            gate + ".topk_weights": torch.tensor([[0.75, 0.25]] * 8),
        }
        options = dict(block_size=8, steps=1, reconstruction="block", block_tokens=4)
        spec = self.fit({"moe": group}, samples, flatquant=options)
        _, _, plan = load_smooth_plan(spec.smooth_plan)
        self.assertEqual({g["reconstruction"] for g in plan["groups"]}, {"routed_moe"})
        converter = Converter(spec, "cpu")
        units = converter.layout.units(gate, gate, converter.read(gate))
        self.assertEqual(len(units), 4)
        for unit in units:
            self.assertEqual(unit.source_key, gate)
            self.assertIs(
                converter._input_basis(unit.source_key)["input_blocks"],
                converter.smooth_scales[gate],
            )
        with self.assertRaisesRegex(ValueError, "valid Hessian"):
            converter._hinv(converter.groups[0], units[0], {})

    def test_split_experts_share_replay_plan_and_online_basis(self):
        gate, down = MOE + "gate_up_proj", MOE + "down_proj"
        groups = {"moe": dict(format="mxfp8", targets=[MOE], algorithm=["flatquant", "gptq"])}
        count = 11
        write_json(self.model / "config.json", dict(self.config, num_experts=count))
        rng = torch.Generator().manual_seed(19)
        w1 = torch.randn(count, 64, 32, generator=rng).bfloat16()
        w2 = torch.randn(count, 32, 32, generator=rng).bfloat16()
        norm = "model.layers.0.input_layernorm.weight"
        save_file({norm: self.weights[norm], gate: w1, down: w2}, self.model / "model.safetensors")
        ids = torch.tensor([[10, 2], [0, -1]] * 4)
        scores = torch.tensor([[0.25, 0.75], [1.0, 0.0]] * 4)

        def replay():
            reader = TensorReader(self.model, "qwen")
            specs = offline_group_specs(reader, config_groups=groups)
            ((_, members),) = block_groups(reader, specs)
            run = routed_replay(reader, members, self.x.float(), ids, scores)
            return run(nn.functional.linear, nn.functional.linear), [
                reader.reconstruction_weight(s) for s in members
            ]

        expected = replay()
        index = {norm: "model.safetensors"}
        for part, weights in zip(("gate", "up", "down"), (*w1.chunk(2, dim=1), w2)):
            shard = {f"{MOE}{i}.{part}_proj.weight": w.contiguous() for i, w in enumerate(weights)}
            save_file(shard, self.model / f"{part}.safetensors")
            index.update(dict.fromkeys(shard, f"{part}.safetensors"))
        write_json(self.model / "model.safetensors.index.json", {"weight_map": index})
        torch.testing.assert_close(replay(), expected, rtol=0, atol=0)

        samples = {gate: self.x, gate + ".topk_ids": ids, gate + ".topk_weights": scores}
        options = dict(block_size=8, steps=1, reconstruction="subblock", block_tokens=4)
        with self.assertRaisesRegex(ValueError, "at least two tokens"):
            self.fit(groups, {k: v[:1] for k, v in samples.items()}, "qwen", flatquant=options)
        spec = self.fit(groups, samples, "qwen", flatquant=options)
        converter = Converter(spec, "cpu")
        self.assertEqual(set(converter.smooth_ops), index.keys() - {norm})
        for key in converter.smooth_ops:
            basis = converter._input_basis(key)["input_blocks"]
            self.assertIs(basis, converter.smooth_scales[down if ".down_proj." in key else gate])
        export_online(spec, self.config)
        self.assertEqual(set(load_file(self.root / SIDECAR)), {gate, down})
        del index[MOE + "10.up_proj.weight"]
        write_json(self.model / "model.safetensors.index.json", {"weight_map": index})
        with self.assertRaisesRegex(ValueError, "complete split experts"):
            replay()

    def test_validation_selects_or_reverts_clipping_and_basis_together(self):
        # Clipping helps positive rows and hurts negative rows under this biased quantizer.
        x, w = torch.ones(2, 8), torch.eye(8)
        qdq = dict(format_name="mxfp8", group_size=32, act=None)
        cases = [(1, 0, True), (-1, 0, False), (1, 0.99, False), (-2, 0, False)]
        for sign, minimum_gain, accept in cases:
            p = Projection("flatquant", 8, "cpu", 8, qdq, True)
            p.qx = lambda x: torch.where(
                x < -1.5, torch.inf, torch.where(x > 0, x * 1.25, x * 0.75)
            )
            p.qw = lambda w: w
            ((matrix, metrics),) = fit_nmse(
                [p],
                lambda linear: linear(x, w),
                steps=2,
                lr=0.002,
                validation=lambda rows=sign * x: (lambda linear: linear(rows, w), len(rows)),
                minimum_gain=minimum_gain,
            )
            self.assertLess(metrics["validation"]["train_error"], metrics["baseline"])
            self.assertEqual(metrics["improved"], accept)
            if accept:
                self.assertLess(metrics["clipping"]["activation"], 1)
            else:
                torch.testing.assert_close(matrix, w.unsqueeze(0))
                self.assertEqual(metrics["clipping"]["activation"], 1)
                self.assertEqual(metrics["clipping"]["weight"], 1)
                self.assertEqual(metrics["fallback"], "insufficient_validation_gain")

    def test_basis_before_damping_and_cache_isolation(self):
        h = torch.diag(torch.arange(1.0, 5.0))
        save_file({"H": h}, self.root / "h.safetensors")
        write_json(
            self.root / "hessian_meta.json",
            {"modules": {"proj": {"group": "g"}}, "groups": {"g": {"file": "h.safetensors"}}},
        )
        store = HessianStore(self.root)
        raw = store.get_hinv("proj", "cpu")
        blocks = torch.tensor([[[1.0, 0.5], [0.0, 1.0]], [[1.0, 0.0], [1.0, 2.0]]])
        p = torch.block_diag(*blocks)
        expected = p.T @ h @ p
        expected.diagonal().add_(0.05 * expected.diagonal().mean())
        factor = store.get_hinv("proj", "cpu", input_blocks=blocks)
        torch.testing.assert_close(factor.T @ factor, torch.linalg.inv(expected))
        self.assertIs(store.get_hinv("proj", "cpu"), raw)

    def test_fit_keeps_identity_when_no_step_improves(self):
        for method in ("ostquant", "flatquant"):
            for fmt in ("fp8_block", "mxfp8", "int4_group"):
                act = "fp8" if fmt == "int4_group" else None
                blocks, report = solve(
                    method,
                    self.x,
                    self.x,
                    block_size=8,
                    format_name=fmt,
                    group_size=32,
                    act=act,
                    steps=0,
                )
                self.assertEqual(report["selected"], "identity")
                torch.testing.assert_close(right_blocks(self.x.float(), blocks), self.x.float())

    def test_transform_only_calibration_and_cache_isolation(self):
        data = self.root / "data.jsonl"
        data.write_text(json.dumps({"applied_message": "A short example."}) + "\n")
        groups = {
            "linear_mxfp8": {"algorithm": ["ostquant", "rtn"]},
            "moe_fp8": {"algorithm": "rtn"},
        }
        variant = {
            "groups": groups,
            "calibrate": {"args": {"smooth": {"ostquant": {"block_size": 8}}}},
        }
        cfg = genconfig.generate(
            {"base": {"model_path": "source"}, "variants": {"trial": variant}},
            self.root,
            data=data,
        )["trial"]
        path = self.root / "trial.yaml"
        path.write_text(yaml.safe_dump(cfg))
        with patch.object(run_ptq, "check_config", return_value={}):
            parsed, manifest = run_ptq.preflight(path, False)
        self.assertEqual(manifest["inputs"]["collector"], "vllm")
        self.assertFalse(manifest["inputs"]["collect_hessian"])
        self.assertNotIn("smooth", manifest["inputs"]["calibrate"]["args"])
        with patch.object(run_ptq, "collect"), patch(
            "angelslim.compressor.quant.ckpt_convert.run_smoothing"
        ) as fit:
            fit.side_effect = lambda _, p, **kwargs: self.assertEqual(
                yaml.safe_load(Path(p).read_text())["compression"]["calibrate"]["args"]["smooth"],
                variant["calibrate"]["args"]["smooth"],
            )
            run_ptq.calibrate(parsed, manifest)
            fit.assert_called_once()

    def test_invalid_chains(self):
        base = {"format": "fp8_block", "targets": ["linear_gate"]}
        for algorithm in (["awq"], ["ostquant", "flatquant", "rtn"], ["gptq", "awq"]):
            with self.assertRaises(ValueError):
                build_groups({"g": dict(base, algorithm=algorithm)})
        with self.assertRaisesRegex(ValueError, "r1_rot"):
            build_groups(
                {
                    "g": dict(base, algorithm=["r1_rot", "rtn"]),
                    "other": dict(base, algorithm=["flatquant", "gptq"]),
                }
            )
