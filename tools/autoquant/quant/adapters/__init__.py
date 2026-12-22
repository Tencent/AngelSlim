# SPDX-License-Identifier: Apache-2.0
"""Select an adapter from the local HF config; never infer a model from a path."""

from .base import TRUNK
from .glm import GLM
from .hy4 import HY4
from .qwen import Qwen

FAMILIES = (HY4, Qwen, GLM)


def detect(config, index):
    text = config.get("text_config") or {}
    types = [
        config.get("model_type"),
        *(config.get("architectures") or []),
        text.get("model_type"),
        *(text.get("architectures") or []),
    ]
    types = [t.lower() for t in types if isinstance(t, str) and t]
    matches = {cls for cls in FAMILIES if any(cls.matches(t) for t in types)}
    if len(matches) != 1:
        raise ValueError(f"unsupported or conflicting checkpoint architecture: {types}")
    (cls,) = matches
    depth = int(text.get("num_hidden_layers") or config.get("num_hidden_layers") or 0)
    moe = any(
        ".mlp.experts." in k and (m := TRUNK.match(k)) and (not depth or int(m[1]) < depth)
        for k in index
    )
    if not moe and any(
        int(c.get(k) or 0) > 1
        for c in (config, text)
        for k in ("num_experts", "num_local_experts", "n_routed_experts")
    ):
        raise ValueError("config declares MoE but no supported routed expert weights were found")
    vision = (
        config.get("vision_config") is not None
        or config.get("image_token_id") is not None
        or any("_vl" in t or "vlforconditionalgeneration" in t for t in types)
    )
    return cls(next(t for t in types if cls.matches(t)), depth, moe, vision)
