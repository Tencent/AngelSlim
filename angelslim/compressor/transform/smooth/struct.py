"""Per-model offline Smooth pairs and runtime collection boundaries."""

import re
from dataclasses import dataclass

LAYER_PREFIXES = ("model.layers", "language_model.model.layers", "model.language_model.layers")
DEFAULT_MODULES = r"^model\.layers\.\d+\.self_attn\.(linear_gate|o_proj)$"


def _down_input(owner):
    return dict(first=f"{owner}.up_proj", second=("down_proj",), owner=owner, producer=True)


MODEL_PAIRS = {
    "hy4": {
        "attn_input": dict(
            first="input_layernorm",
            second=(
                "q_a_proj",
                "kv_a_proj_with_mqa",
                "linear_gate",
                "indexer.wk",
                "indexer.weights_proj",
            ),
            optional=(
                "compressed_indexer.token_key_projection",
                "compressed_indexer.head_weight_projection",
            ),
        ),
        "q_input": dict(
            first="self_attn.q_a_layernorm",
            second=("q_b_proj", "indexer.wq_b"),
            optional=("compressed_indexer.query_projection",),
        ),
        "kv_input": dict(first="self_attn.kv_a_layernorm", second=("kv_b_proj",)),
        "o_input": dict(first="self_attn.kv_b_proj", second=("o_proj",)),
        "down_input": _down_input("mlp"),
        "shared_down_input": _down_input("mlp.shared_experts"),
    },
    "qwen": {
        "attn_input": dict(first="input_layernorm", second=("q_proj", "k_proj", "v_proj")),
        "mlp_input": dict(
            first="post_attention_layernorm", second=("gate_proj", "up_proj"), owner="mlp"
        ),
        "down_input": _down_input("mlp"),
    },
    # Qwen3.5 uses offset RMSNorm weights; only compensate direct up/down pairs.
    "qwen3_5": {
        "down_input": _down_input("mlp"),
        "shared_down_input": _down_input("mlp.shared_expert"),
    },
}


@dataclass(frozen=True)
class LearnedLayout:
    """Logical projections and their physical input boundaries, relative to a layer."""

    linears: tuple
    experts: tuple
    fused_inputs: dict
    architecture: str
    reconstruction_blocks: dict

    def describe(self, name, depth=None):
        match = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
        if not match or (depth is not None and int(match[1]) >= depth):
            raise ValueError(f"expected a trunk projection, got {name}")
        leaf = match[2]
        if leaf in self.experts:
            return "moe", name
        if leaf not in self.linears:
            raise ValueError(f"unsupported learned transform target: {name}")
        return "linear", name.removesuffix(leaf) + self.fused_inputs.get(leaf, leaf)

    def fused_members(self, source):
        leaf = source.split(".", 3)[-1]
        prefix = source.removesuffix(leaf)
        return {prefix + key for key, value in self.fused_inputs.items() if value == leaf}

    def pre_gate_source(self, name, modules, replay, *, required):
        pair = self.reconstruction_blocks.get("gated_attention")
        if not pair or not name.endswith("." + pair[1]):
            return None
        attn = modules.get(name.rsplit(".", 1)[0])
        if (
            name.removesuffix(pair[1]) + pair[0] in replay
            and getattr(attn, "gated_mla", False)
            and getattr(attn, "mla_attn", None) is not None
            and not getattr(attn, "linear_tp_enabled", False)
            and not getattr(attn, "use_hpc_gated_mla", False)
        ):
            return attn.mla_attn
        if required:
            raise ValueError(f"{name}: FlatQuant attention replay requires unfused gated MLA")
        return None


_ROUTED = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
_QKV = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")
_DENSE = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
_QWEN_FUSED = {
    **dict.fromkeys(_QKV, "self_attn.qkv_proj"),
    **dict.fromkeys(_DENSE[:2], "mlp.gate_up_proj"),
}
LEARNED_LAYOUTS = {
    "hy4": LearnedLayout(
        linears=(
            "self_attn.linear_gate",
            "self_attn.o_proj",
            "self_attn.q_a_proj",
            "self_attn.kv_a_proj_with_mqa",
            "self_attn.q_b_proj",
            *_DENSE,
            "mlp.shared_experts.gate_proj",
            "mlp.shared_experts.up_proj",
            "mlp.shared_experts.down_proj",
        ),
        experts=_ROUTED,
        fused_inputs={
            "self_attn.q_a_proj": "self_attn.fused_qkv_a_proj",
            "self_attn.kv_a_proj_with_mqa": "self_attn.fused_qkv_a_proj",
            **dict.fromkeys(_DENSE[:2], "mlp.gate_up_proj"),
            "mlp.shared_experts.gate_proj": "mlp.shared_experts.gate_up_proj",
            "mlp.shared_experts.up_proj": "mlp.shared_experts.gate_up_proj",
        },
        architecture="AngelSlimTransformedHY4",
        reconstruction_blocks={
            "gated_attention": ("self_attn.linear_gate", "self_attn.o_proj"),
            "shared_mlp": ("mlp.shared_experts.gate_up_proj", "mlp.shared_experts.down_proj"),
            "routed_moe": _ROUTED,
        },
    ),
    "qwen": LearnedLayout(
        linears=(*_QKV, "self_attn.o_proj", *_DENSE),
        experts=_ROUTED,
        fused_inputs=_QWEN_FUSED,
        architecture="AngelSlimTransformedQwen",
        reconstruction_blocks={
            "shared_mlp": ("mlp.gate_up_proj", "mlp.down_proj"),
            "routed_moe": _ROUTED,
        },
    ),
    "qwen3_5": LearnedLayout(
        linears=(
            *_QKV,
            "self_attn.o_proj",
            "linear_attn.in_proj_qkv",
            "linear_attn.in_proj_z",
            "linear_attn.out_proj",
            *_DENSE,
            "mlp.shared_expert.gate_proj",
            "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj",
        ),
        experts=_ROUTED,
        fused_inputs={
            **_QWEN_FUSED,
            "linear_attn.in_proj_qkv": "linear_attn.in_proj_qkvz",
            "linear_attn.in_proj_z": "linear_attn.in_proj_qkvz",
            "mlp.shared_expert.gate_proj": "mlp.shared_expert.gate_up_proj",
            "mlp.shared_expert.up_proj": "mlp.shared_expert.gate_up_proj",
        },
        architecture="AngelSlimTransformedQwen3_5",
        reconstruction_blocks={"routed_moe": _ROUTED},
    ),
}


def learned_layout(model_name):
    name = resolve_model_name(model_name)
    if name not in LEARNED_LAYOUTS:
        raise ValueError(f"no learned transform layout for {name}")
    return LEARNED_LAYOUTS[name]


def resolve_model_name(model_name=None, *, profile=None):
    if not model_name:
        raise ValueError("Offline Smooth requires model.name from the YAML config")
    name = model_name.lower()
    if name not in MODEL_PAIRS and name not in LEARNED_LAYOUTS:
        raise ValueError(f"Offline Smooth is not supported for model.name={name!r}")
    if profile not in (None, "offline", f"{name}_attention"):
        raise ValueError(f"Smooth profile {profile!r} does not match model.name={name!r}")
    return name


def layer_prefix(weight_map):
    prefixes = [p for p in LAYER_PREFIXES if f"{p}.0.input_layernorm.weight" in weight_map]
    if len(prefixes) != 1:
        raise ValueError("expected one main input_layernorm")
    return prefixes[0]


def input_name(weight_name):
    name = weight_name.removesuffix(".weight").removeprefix("language_model.")
    name = name.replace("model.language_model.layers.", "model.layers.", 1)
    # Split checkpoint experts share two routed activation boundaries.
    match = re.fullmatch(r"(model\.layers\.\d+\.mlp\.experts\.)\d+\.(gate|up|down)_proj", name)
    if match:
        return match[1] + ("down_proj" if match[2] == "down" else "gate_up_proj")
    return name


def get_smooth_pairs(model_name, reader):
    """Expand the model's pairs to the existing per-layer group dictionary format."""
    rules = MODEL_PAIRS.get(resolve_model_name(model_name))
    if not rules:
        raise ValueError(f"no offline Smooth compensation pairs for {model_name}")
    pairs = []
    for layer in range(int(reader.config["num_hidden_layers"])):
        base = f"{reader.layer_prefix}.{layer}"
        for kind, rule in rules.items():
            first = f"{base}.{rule['first']}.weight"
            if not reader.has(first):
                continue
            owner = f"{base}.{rule.get('owner', 'self_attn')}"
            consumers = [
                f"{owner}.{leaf}.weight"
                for leaf in rule["second"] + rule.get("optional", ())
                if reader.has(f"{owner}.{leaf}.weight")
            ]
            if not consumers:
                continue
            pair = dict(
                name=f"layer{layer}.{kind}",
                consumers=consumers,
            )
            if kind == "o_input":
                # The number of heads can vary across decoder layers.
                width = int(reader.config["qk_nope_head_dim"]) + int(reader.config["v_head_dim"])
                rows = reader.shape(first)[0]
                if width <= 0 or rows % width:
                    raise ValueError(f"{first}: {rows} rows do not tile a {width}-wide head")
                pair.update(
                    producer=first,
                    selector=dict(
                        kind="head_strided_rows",
                        heads=rows // width,
                        head_width=width,
                        offset=int(reader.config["qk_nope_head_dim"]),
                        length=int(reader.config["v_head_dim"]),
                    ),
                )
            elif rule.get("producer"):
                pair.update(producer=first, selector=None)
            else:
                pair["norm"] = first
            pairs.append(pair)
    return pairs


def get_hook_spec(model_name, name, modules):
    """Resolve a target input to a callable module boundary in the running model."""
    layout = LEARNED_LAYOUTS.get(resolve_model_name(model_name))
    match = re.fullmatch(r"(model\.layers\.\d+)\.(.+)", name)
    if match is None:
        raise ValueError(f"Unsupported Smooth input: {name}")
    base, leaf = match.groups()
    attn = base + ".self_attn"
    source, output = name, False
    if leaf == "self_attn.linear_gate" and getattr(modules.get(attn), "use_hpc_gated_mla", False):
        source = attn
    elif leaf == "self_attn.kv_b_proj" and attn + ".mla_attn" in modules:
        # MLA receives normalized KV even when normalization is fused into rotary embedding.
        source = attn + ".mla_attn"
    elif layout and leaf in layout.fused_inputs:
        source = name if name in modules else layout.describe(name)[1]
    elif not leaf.startswith("self_attn.") and (not layout or leaf not in layout.linears):
        raise ValueError(f"Unsupported Smooth input: {name}")
    elif name not in modules and leaf.startswith("self_attn."):
        leaf = leaf.removeprefix("self_attn.")
        aliases = {
            "q_a_proj": "fused_qkv_a_proj",
            "kv_a_proj_with_mqa": "fused_qkv_a_proj",
            "indexer.wk": "indexer.wk_weights_proj",
            "indexer.weights_proj": "indexer.wk_weights_proj",
            "q_b_proj": "q_a_layernorm",
            "kv_b_proj": "kv_a_layernorm",
        }
        source = attn + "." + aliases.get(leaf, leaf)
        output = leaf in ("q_b_proj", "kv_b_proj")
    if source not in modules:
        raise ValueError(f"No runtime input source for Smooth target {name}: {source}")
    module = modules[source]
    sharded = getattr(module, "input_is_parallel", False) and getattr(module, "tp_size", None) != 1
    return source, output, "concat" if sharded else "max"


def trunk_modules(model, num_hidden_layers):
    """Yield logical decoder names, excluding auxiliary stacks and draft layers."""
    for path, module in model.named_modules():
        if any(p.startswith(("mtp", "draft", "dfly", "visual", "vit")) for p in path.split(".")):
            continue
        match = re.search(r"(?:^|\.)(model\.layers\.(\d+)\..+)$", input_name(path))
        if match and (num_hidden_layers is None or int(match[2]) < num_hidden_layers):
            yield match[1], module


def get_hook_sources(model_name, model, num_hidden_layers, stat_names):
    model_name = resolve_model_name(model_name)
    layout = LEARNED_LAYOUTS.get(model_name)
    leaves = set(layout.linears).union(layout.fused_inputs.values()) if layout else set()
    modules = {}
    for name, module in trunk_modules(model, num_hidden_layers):
        leaf = name.split(".", 3)[-1]
        if leaf.split(".", 1)[0] != "self_attn" and leaf not in leaves:
            continue
        if name in modules:
            raise ValueError(f"duplicate logical Smooth module: {name}")
        modules[name] = module
    if stat_names is None:
        stat_names = {name for name in modules if re.fullmatch(DEFAULT_MODULES, name)}
        rules = MODEL_PAIRS.get(model_name, {})
        if "o_input" in rules:
            stat_names.update(
                name.removesuffix("o_proj") + "kv_b_proj"
                for name in list(stat_names)
                if name.endswith(".o_proj")
            )
        if shared := rules.get("shared_down_input"):
            stat_names.update(
                name for name in modules if name.endswith(f".{shared['owner']}.down_proj")
            )
    return modules, {
        name: get_hook_spec(model_name, name, modules) for name in sorted(set(stat_names))
    }


def hook_input(source, inputs, kwargs):
    if source.endswith(".mla_attn"):
        return inputs[1] if len(inputs) > 1 else kwargs.get("kv_c_normed")
    if source.endswith(".self_attn"):
        return inputs[1] if len(inputs) > 1 else kwargs.get("hidden_states")
    return inputs[0] if inputs else kwargs.get("x", kwargs.get("hidden_states"))
