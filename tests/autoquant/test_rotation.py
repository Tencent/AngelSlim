# SPDX-License-Identifier: Apache-2.0
"""CPU checks for offline R1 folding."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from angelslim.compressor.quant.ckpt_convert import ConvertSpec
from angelslim.compressor.quant.ckpt_convert.convert import build_groups
from angelslim.compressor.transform.rotation import r1_rot
from angelslim.models.vlm.hy4 import Hy4R1

LAYER = "model.layers.0."
GATE = LAYER + "mlp.experts.gate_up_proj"
DOWN = LAYER + "mlp.experts.down_proj"


class RotationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = {"hidden_size": 8, "num_hidden_layers": 1, "mlp_layer_types": ["sparse"]}
        shapes = {
            "model.embed_tokens.weight": (12, 8),
            "lm_head.weight": (12, 8),
            "model.norm.weight": (8,),
            LAYER + "input_layernorm.weight": (8,),
            LAYER + "post_attention_layernorm.weight": (8,),
            LAYER + "self_attn.q_a_proj.weight": (3, 8),
            LAYER + "self_attn.kv_a_proj_with_mqa.weight": (5, 8),
            LAYER + "self_attn.o_proj.weight": (8, 5),
            LAYER + "mlp.gate.weight": (2, 8),
            GATE: (2, 10, 8),
            DOWN: (2, 8, 5),
        }
        gen = torch.Generator().manual_seed(42)
        self.state = {k: torch.randn(shape, generator=gen) for k, shape in shapes.items()}
        self.state[GATE] = self.state[GATE].bfloat16()
        self.rotation = torch.block_diag(*r1_rot.hadamard_blocks(8, 4))

    def write(self, **config):
        (self.root / "config.json").write_text(json.dumps(dict(text_config=self.cfg, **config)))
        save_file(self.state, self.root / "model.safetensors")

    def test_block_axes_and_chunking(self):
        torch.testing.assert_close(self.rotation.T @ self.rotation, torch.eye(8))
        for size in (True, 1, 3, 16):
            with self.assertRaisesRegex(ValueError, "block_size"):
                r1_rot.hadamard_blocks(8, size)
        block = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
        r = torch.block_diag(block, block)
        w = torch.arange(32.0).view(2, 4, 4)
        with patch.object(r1_rot, "_CHUNK_ELEMENTS", 9):
            actual = r1_rot.rotate_weight(w, block, "cpu", left=True, right=True)
        torch.testing.assert_close(actual, r.T @ w @ r)
        with self.assertRaisesRegex(ValueError, "rotated axis"):
            r1_rot.rotate_weight(w[:, :3], block, "cpu", left=True)

    def test_global_fold_and_routing(self):
        self.write()
        groups = {"moe": {"format": "fp8_block", "targets": [GATE]}}
        spec = ConvertSpec(str(self.root), "", groups, model_name="hy4", r1_block_size=4)
        self.assertIsNone(r1_rot.make_r1(spec, build_groups(groups)))
        selected = build_groups(groups, ["r1_rot", "rtn"])
        plan = r1_rot.make_r1(spec, selected)
        r, w = self.rotation, self.state
        norm = LAYER + "post_attention_layernorm.weight"
        scale, size = plan.input_transform("language_model." + GATE)
        self.assertEqual(size, 4)
        torch.testing.assert_close(scale, w[norm])
        torch.testing.assert_close(plan.apply(norm, w[norm], "cpu"), torch.ones(8))
        source = w[GATE].clone()
        folded = (source.float() * scale).bfloat16().float()
        actual = plan.apply(GATE, w[GATE], "cpu")
        self.assertTrue(torch.equal(actual, (folded @ r).bfloat16()))
        self.assertTrue(torch.equal(w[GATE], source))
        self.assertIsNone(plan.input_transform(DOWN))
        torch.testing.assert_close(plan.apply(DOWN, w[DOWN], "cpu"), r.T @ w[DOWN])
        x, head = w["model.embed_tokens.weight"], w["lm_head.weight"]
        y = plan.apply("model.embed_tokens", x, "cpu") @ plan.apply("lm_head", head, "cpu").T
        torch.testing.assert_close(y, (x * w["model.norm.weight"]) @ head.T)
        spec.ignore = [GATE]
        with self.assertRaisesRegex(ValueError, "trunk module"):
            r1_rot.make_r1(spec, selected)
        spec.model_name = "unknown"
        with self.assertRaisesRegex(ValueError, "model.name"):
            r1_rot.make_r1(spec, selected)

    def test_mtp_shared_head(self):
        prefix = "model.mtp_layers.0."
        draft = {
            k.replace(LAYER, prefix): w.clone()
            for k, w in self.state.items()
            if k.startswith(LAYER)
        }
        draft[prefix + "final_layernorm.weight"] = torch.ones(8)
        draft[prefix + "enorm.weight"] = torch.ones(8)
        draft[prefix + "hnorm.weight"] = torch.full((8,), 2.0)
        weight = draft[prefix + "eh_proj.weight"] = torch.arange(128.0).view(8, 16)
        self.cfg["num_nextn_predict_layers"] = 1
        self.state.update(draft)
        self.write()
        with self.assertRaisesRegex(ValueError, "disable_mtp"):
            Hy4R1(self.root, block_size=4)
        disabled = Hy4R1(self.root, block_size=4, disable_mtp=True)
        self.assertIsNone(disabled.input_transform(prefix + "eh_proj"))
        self.state["model.norm.weight"] = torch.tensor([1.0] * 4 + [2.0] * 4)
        self.write()
        plan = Hy4R1(self.root, block_size=4)
        scale, _ = plan.input_transform("model.layers.1.mtp_block.eh_proj")
        torch.testing.assert_close(scale, torch.tensor([1.0] * 8 + [2.0] * 8))
        r = self.rotation
        expected = r.T @ (weight * scale) @ torch.block_diag(r, r)
        torch.testing.assert_close(plan.apply(prefix + "eh_proj", weight, "cpu"), expected)

    def test_vision_output(self):
        prefix = "vit.perceive."
        weight = self.state[prefix + "proj.2.weight"] = torch.arange(24.0).view(8, 3, 1, 1)
        self.state[prefix + "proj.2.bias"] = torch.ones(8)
        self.state[prefix + "image_newline"] = torch.arange(8.0)
        self.write(vision_config={"projector_type": "rmsnorm_mlp_adapter"})
        plan = Hy4R1(self.root, block_size=4)
        rotated = plan.apply("visual.perceive.proj.2.weight", weight, "cpu")
        torch.testing.assert_close(rotated.squeeze(), self.rotation.T @ weight.squeeze())
        for key in ("proj.2.bias", "image_newline"):
            x = self.state[prefix + key]
            torch.testing.assert_close(plan.apply(prefix + key, x, "cpu"), x @ self.rotation)

    def test_hyperconnection_and_flash_boundaries(self):
        self.cfg.update(enable_ihc=True, hc_mult=2)
        gen = torch.Generator().manual_seed(32)
        for branch in ("attn", "mlp"):
            key = LAYER + f"hc_{branch}_layer.hc_pre.hc_fn"
            self.state[key] = torch.randn(4, 16, generator=gen)
        self.state["model.hc_head.hc_head_fn"] = torch.randn(2, 16, generator=gen)
        self.write()
        plan = Hy4R1(self.root, block_size=4)
        x = torch.randn(3, 2, 8, generator=gen)
        for key, w in self.state.items():
            if key.endswith(("hc_fn", "hc_head_fn")):
                gates = F.linear(x.flatten(1), w)
                rotated = F.linear((x @ self.rotation).flatten(1), plan.apply(key, w, "cpu"))
                torch.testing.assert_close(rotated, gates)

        # A post-projection scale does not commute with the residual rotation.
        scale = torch.arange(1.0, 9.0)
        self.assertFalse(torch.allclose((x * scale) @ self.rotation, (x @ self.rotation) * scale))
        self.cfg.update(model_type="hy_v4_flash", sandwich_norm=True, engram_layer_ids=[1])
        self.write(architectures=["HYV4FlashForConditionalGeneration"], dfly_num_hidden_layers=5)
        for disabled in (False, True):
            with self.assertRaisesRegex(ValueError, "sandwich RMSNorm or Engram"):
                Hy4R1(self.root, block_size=4, disable_mtp=disabled)

    def test_reject_incomplete_or_unknown_edges(self):
        self.state[LAYER + "self_attn.o_proj.bias"] = torch.ones(8)
        self.write()
        with self.assertRaisesRegex(ValueError, "Unsupported.*o_proj.bias"):
            Hy4R1(self.root, block_size=4)
        del self.state[DOWN]
        self.write()
        with self.assertRaisesRegex(ValueError, "Missing.*down_proj"):
            Hy4R1(self.root, block_size=4)


class QwenRotationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = dict(
            architectures=["Qwen3MoeForCausalLM"],
            model_type="qwen3_moe",
            hidden_size=8,
            vocab_size=12,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=2,
            num_experts=3,
            moe_intermediate_size=5,
            decoder_sparse_step=1,
        )
        shapes = {
            "model.embed_tokens": (12, 8),
            "lm_head": (12, 8),
            "model.norm": (8,),
            LAYER + "input_layernorm": (8,),
            LAYER + "post_attention_layernorm": (8,),
            LAYER + "self_attn.q_norm": (2,),
            LAYER + "self_attn.k_norm": (2,),
            LAYER + "self_attn.q_proj": (8, 8),
            LAYER + "self_attn.k_proj": (4, 8),
            LAYER + "self_attn.v_proj": (4, 8),
            LAYER + "self_attn.o_proj": (8, 8),
            LAYER + "mlp.gate": (3, 8),
        }
        for i in range(3):
            expert = LAYER + f"mlp.experts.{i}."
            shapes[expert + "gate_proj"] = shapes[expert + "up_proj"] = (5, 8)
            shapes[expert + "down_proj"] = (8, 5)
        gen = torch.Generator().manual_seed(13)
        self.w = {k: torch.randn(shape, generator=gen) * 0.5 for k, shape in shapes.items()}

    def plan(self):
        (self.root / "config.json").write_text(json.dumps(self.cfg))
        save_file({k + ".weight": v for k, v in self.w.items()}, self.root / "model.safetensors")
        groups = {"attn": {"format": "fp8_block", "targets": ["self_attn.q_proj"]}}
        spec = ConvertSpec(str(self.root), "", groups, model_name="Qwen", r1_block_size=4)
        return r1_rot.make_r1(spec, build_groups(groups, ["r1_rot", "rtn"]))

    @staticmethod
    def forward(w):
        def norm(x, name):
            return F.rms_norm(x, (x.shape[-1],), w[name], eps=1e-6)

        x = w["model.embed_tokens"][:5]
        a = norm(x, LAYER + "input_layernorm")
        attn = LAYER + "self_attn."
        q, k, v = [F.linear(a, w[attn + p + "_proj"]).view(5, -1, 2) for p in "qkv"]
        q = norm(q, attn + "q_norm").transpose(0, 1)
        k = norm(k, attn + "k_norm").repeat_interleave(2, dim=1).transpose(0, 1)
        v = v.repeat_interleave(2, dim=1).transpose(0, 1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + F.linear(out.transpose(0, 1).reshape(5, 8), w[attn + "o_proj"])
        a = norm(x, LAYER + "post_attention_layernorm")
        router = F.linear(a, w[LAYER + "mlp.gate"])
        scores, ids = router.topk(2, dim=-1)
        probs = torch.zeros_like(router).scatter_(1, ids, scores.softmax(-1))
        for i in range(3):
            expert = LAYER + f"mlp.experts.{i}."
            gated = F.silu(F.linear(a, w[expert + "gate_proj"])) * F.linear(
                a, w[expert + "up_proj"]
            )
            x = x + probs[:, i : i + 1] * F.linear(gated, w[expert + "down_proj"])
        return router, x, F.linear(norm(x, "model.norm"), w["lm_head"])

    def test_full_residual_equivalence(self):
        plan = self.plan()
        rotated = {k: plan.apply(k + ".weight", v, "cpu") for k, v in self.w.items()}
        router, hidden, logits = self.forward(self.w)
        actual_router, actual_hidden, actual_logits = self.forward(rotated)
        r = torch.block_diag(*r1_rot.hadamard_blocks(8, 4))
        torch.testing.assert_close(actual_router, router)
        torch.testing.assert_close(actual_hidden, hidden @ r)
        torch.testing.assert_close(actual_logits, logits)
        scale, _ = plan.input_transform(LAYER + "mlp.experts.2.gate_proj.weight")
        torch.testing.assert_close(scale, self.w[LAYER + "post_attention_layernorm"])
        self.assertIsNone(plan.input_transform(LAYER + "mlp.experts.2.down_proj"))

    def test_batched_experts_and_dense_layer(self):
        separate = self.plan()
        inputs, outputs = [], []
        for i in range(3):
            prefix = LAYER + f"mlp.experts.{i}."
            inputs.append(torch.cat([self.w.pop(prefix + p) for p in ("gate_proj", "up_proj")]))
            outputs.append(self.w.pop(prefix + "down_proj"))
        self.w[GATE], self.w[DOWN] = torch.stack(inputs), torch.stack(outputs)
        batched = self.plan()
        r = torch.block_diag(*r1_rot.hadamard_blocks(8, 4))
        scale = self.w[LAYER + "post_attention_layernorm"]
        torch.testing.assert_close(
            batched.apply(GATE, self.w[GATE], "cpu"), self.w[GATE] * scale @ r
        )
        torch.testing.assert_close(batched.apply(DOWN, self.w[DOWN], "cpu"), r.T @ self.w[DOWN])

        self.cfg.update(mlp_only_layers=[0], intermediate_size=5)
        del self.w[GATE], self.w[DOWN], self.w[LAYER + "mlp.gate"]
        gate, up = inputs[0].chunk(2)
        for leaf, w in (("gate_proj", gate), ("up_proj", up), ("down_proj", outputs[0])):
            self.w[LAYER + "mlp." + leaf] = w
        dense = self.plan()
        key = LAYER + "mlp.up_proj"
        expected = separate.apply(LAYER + "mlp.experts.0.up_proj", up, "cpu")
        torch.testing.assert_close(dense.apply(key, up, "cpu"), expected)

    def test_incompatible_checkpoints(self):
        for field, value in (
            ("tie_word_embeddings", True),
            ("quantization_config", {}),
            ("angelslim_r1", {"block_size": 4}),
            ("model_type", "qwen3_5"),
        ):
            with patch.dict(self.cfg, {field: value}), self.assertRaisesRegex(ValueError, "Qwen"):
                self.plan()
        self.w[LAYER + "unexpected"] = torch.ones(8)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.plan()
        del self.w[LAYER + "mlp.experts.2.up_proj"]
        with self.assertRaisesRegex(ValueError, "Missing.*up_proj"):
            self.plan()
