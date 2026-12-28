# SPDX-License-Identifier: Apache-2.0
"""HY4 residual edges for offline R1 folding."""

import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

from ...compressor.transform.rotation.r1_rot import R1Plan
from ...compressor.transform.smooth.struct import MODEL_PAIRS

_MTP = "model.mtp_layers."
_NORMS = (
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    ".final_layernorm.weight",
    ".enorm.weight",
    ".hnorm.weight",
)
_PASSTHROUGH = re.compile(
    r"model\.(?:layers|mtp_layers)\.\d+\.(?:"
    r"self_attn\.(?:q_b_proj|kv_b_proj|q_a_layernorm|kv_a_layernorm|indexer\.wq_b"
    r"|indexer\.k_norm(?:\.bias)?|learnable_sink_param)"
    r"|mlp\.gate\.e_score_correction_bias|hc_(?:attn|mlp)_layer\.hc_pre\.hc_(?:scale|base))"
    r"|model\.hc_head\.hc_head_(?:scale|base)"
)


def _canonical(key, depth):
    key = key.removeprefix("model.language_model.").removeprefix("language_model.")
    if key.startswith(("model.model.", "model.lm_head.", "model.visual.", "model.vit.")):
        key = key[6:]
    if key.startswith(("layers.", "mtp_layers.", "embed_tokens.", "norm.", "hc_head.")):
        key = "model." + key
    if key.startswith("visual."):
        key = "vit." + key[7:]
    # vLLM appends draft layers after the trunk.
    match = re.match(r"model\.layers\.(\d+)\.", key)
    if match and int(match[1]) >= depth:
        key = f"{_MTP}{int(match[1]) - depth}." + key[match.end() :]
    if key.startswith(_MTP):
        key = key.replace(".mtp_block.", ".", 1)
    return key.removesuffix(".weight")


class Hy4R1(R1Plan):
    """Validate the graph from tensor headers and retain only the RMSNorm scales."""

    def __init__(self, model_path, mtp_file=None, block_size=128, disable_mtp=False):
        root = Path(model_path)
        cfg = json.loads((root / "config.json").read_text())
        text = cfg.get("text_config") or {}
        for field in ("hidden_size", "num_hidden_layers", "num_nextn_predict_layers"):
            if field in text and field in cfg and text[field] != cfg[field]:
                raise ValueError(f"HY4: inconsistent {field} in config and text_config")
        arch = cfg.get("architectures")
        if text.get("model_type", cfg.get("model_type")) == "hy_v4_flash" and (
            text.get("sandwich_norm") or text.get("engram_layer_ids")
        ):
            raise ValueError(
                "HY4 Flash offline R1 cannot commute a block Hadamard through channel-wise "
                "sandwich RMSNorm or Engram updates; disabling draft layers does not fix this"
            )
        if arch and arch not in (["HYV4VLForConditionalGeneration"], ["HYV4ForCausalLM"]):
            raise ValueError(f"Unsupported HY4 R1 architecture: {arch}")
        for config in (cfg, text):
            kind = config.get("model_type")
            if kind and not re.fullmatch(r"hy_v4(?:_vl)?(?:_v\d+)?", kind):
                raise ValueError(f"Unsupported HY4 R1 model_type: {kind}")
            if config.get("quantization_config") is not None or config.get("angelslim_r1"):
                raise ValueError("HY4 R1 requires an unquantized, unrotated checkpoint")
            if config.get("tie_word_embeddings"):
                raise ValueError("HY4 R1 requires tie_word_embeddings=false")
        if not isinstance(disable_mtp, bool):
            raise ValueError("disable_mtp must be a boolean")
        self._cfg = {**cfg, **text}
        h = self._cfg.get("hidden_size")
        self.depth = self._cfg.get("num_hidden_layers")
        if type(h) is not int or type(self.depth) is not int or self.depth < 1:
            raise ValueError("HY4 requires a valid hidden_size and num_hidden_layers")
        for field in ("layer_types", "indexer_types", "mlp_layer_types"):
            layers = self._cfg.get(field)
            if layers is not None and (not isinstance(layers, list) or len(layers) != self.depth):
                raise ValueError(f"Invalid HY4 {field} length")
        super().__init__(h, block_size)
        self.disable_mtp = disable_mtp
        self._read_headers(root, mtp_file)

        self._expect("model.embed_tokens", (self._cfg.get("vocab_size"), h))
        self._expect("lm_head", self._shapes["model.embed_tokens"])
        mtp = not disable_mtp and (
            self._cfg.get("num_nextn_predict_layers")
            or any(k.startswith(_MTP) for k in self._shapes)
        )
        if mtp:
            self._plan_mtp()
        else:
            self._inputs["lm_head"] = self._norm("model.norm")
        hc = self._cfg.get("hc_mult", 1)
        if self._cfg.get("enable_ihc", hc > 1 or "model.hc_head.hc_head_fn" in self._shapes):
            self._input("model.hc_head.hc_head_fn", None, (hc, hc * h))
            for i in range(self.depth):
                for branch in ("attn", "mlp"):
                    name = f"model.layers.{i}.hc_{branch}_layer.hc_pre.hc_fn"
                    self._input(name, None, (2 * hc, hc * h))
        for i in range(self.depth):
            self._layer(f"model.layers.{i}", i)
        if cfg.get("vision_config") or any(k.startswith("vit.") for k in self._shapes):
            self._vision(cfg.get("vision_config") or {})

        # An unaccounted residual edge invalidates even the unquantized graph.
        planned = self._outputs | self._ones | self._inputs.keys() | {"model.embed_tokens"}
        if mtp:
            planned.update(("model.norm", _MTP + "0.final_layernorm"))
        for name in self._shapes.keys() - planned:
            if not name.startswith("vit.") and not _PASSTHROUGH.fullmatch(name):
                raise ValueError(f"Unsupported HY4 R1 tensor: {name}")

    def _name(self, key):
        return _canonical(key, self.depth)

    def _read_headers(self, root, mtp_file):
        from ...compressor.quant.ckpt_convert.convert import ckpt_keys

        mapping = ckpt_keys(root)
        if mtp_file and not self.disable_mtp:
            with safe_open(mtp_file, framework="pt") as f:
                draft = set(f.keys())
            if not draft or any(not k.startswith(_MTP) for k in draft):
                raise ValueError("mtp_file must contain only model.mtp_layers.* tensors")
            for key in mapping:
                if key.startswith(_MTP) and key not in draft:
                    raise ValueError(f"mtp_file lacks {key}")
            mapping.update(dict.fromkeys(draft, Path(mtp_file).resolve()))
        shards = defaultdict(list)
        for key, shard in mapping.items():
            if not (self.disable_mtp and self._name(key).startswith(_MTP)):
                shards[root / shard].append(key)
        self._load_headers(shards, _NORMS)

    def _plan_mtp(self):
        prefix = _MTP + "0"
        if self._cfg.get("num_nextn_predict_layers", 1) != 1:
            raise ValueError("HY4 R1 supports one MTP layer; use disable_mtp=True")
        # The shared head and recurrent hnorm both consume the post-norm state.
        for name in ("model.norm", prefix + ".final_layernorm"):
            if name not in self._norms:
                raise ValueError(f"Missing {name} for shared MTP lm_head; use disable_mtp=True")
            blocks = self._norm(name, fold=False).view(-1, self.block_size)
            if not (blocks == blocks[:, :1]).all():
                raise ValueError(
                    f"HY4 MTP shared lm_head and recurrent hnorm require block-constant "
                    f"{name}; use disable_mtp=True"
                )
        self._inputs["lm_head"] = None
        scale = torch.cat([self._norm(prefix + "." + n) for n in ("enorm", "hnorm")])
        self._input(prefix + ".eh_proj", scale, (self.hidden_size, 2 * self.hidden_size))
        self._outputs.add(prefix + ".eh_proj")
        self._layer(prefix, self.depth)

    def _layer(self, prefix, layer):
        cfg = self._cfg
        attn = prefix + ".self_attn."
        rule = MODEL_PAIRS["hy4"]["attn_input"]
        scale = self._norm(prefix + "." + rule["first"])
        types = cfg.get("indexer_types") or []
        full = layer >= len(types) or types[layer] == "full"
        layers = cfg.get("layer_types") or []
        sparse = layer >= len(layers) or layers[layer] in ("sparse_attention", "sparse")
        indexer = (full and sparse and "index_topk" in cfg) or any(
            attn + "indexer." + k in self._shapes for k in ("wk", "weights_proj", "wq_b")
        )
        for leaf in rule["second"]:
            if leaf == "linear_gate" and not (cfg.get("gated_mla") or attn + leaf in self._shapes):
                continue
            if leaf.startswith("indexer.") and not indexer:
                continue
            self._input(attn + leaf, scale)
        self._output(attn + "o_proj")

        scale = self._norm(prefix + ".post_attention_layernorm")
        mlp = prefix + ".mlp."
        kinds = cfg.get("mlp_layer_types") or []
        if kinds:
            kind = kinds[min(layer, self.depth - 1)]
            if kind not in ("dense", "sparse"):
                raise ValueError(f"Unsupported HY4 MLP type: {kind}")
            dense = kind == "dense"
        elif "first_k_dense_replace" in cfg:
            dense = layer < cfg["first_k_dense_replace"]
        else:
            dense = mlp + "gate_proj" in self._shapes
        if not dense:
            n = cfg.get("n_routed_experts", cfg.get("num_experts"))
            self._experts(mlp, scale, n, cfg.get("moe_intermediate_size"))
            mlp += "shared_experts."
            if not cfg.get("n_shared_experts") and mlp + "gate_proj" not in self._shapes:
                return
        self._mlp(mlp, scale)

    def _vision(self, cfg):
        p, h = "vit.perceive.", self.hidden_size
        if cfg.get("out_hidden_size", h) != h:
            raise ValueError("HY4 vision out_hidden_size must equal text hidden_size")
        if cfg.get("projector_type") == "rmsnorm_mlp_adapter":
            self._output(p + "proj.2", (h, None, 1, 1))
            self._output(p + "proj.2.bias", (h,))
            if cfg.get("use_image_newline_token", True):
                self._output(p + "image_newline", (h,))
        elif not cfg.get("projector_type") and not cfg.get("perceive_post_norm", True):
            self._output(p + "mlp")
            self._output(p + "mlp.bias", (h,))
        else:
            raise ValueError("Unsupported HY4 vision projector or post-norm")
        if cfg.get("cat_extra_token"):
            for token in ("image_begin", "image_end"):
                self._output(p + token, (h,))
