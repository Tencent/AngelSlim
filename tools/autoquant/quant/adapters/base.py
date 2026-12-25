# SPDX-License-Identifier: Apache-2.0
"""Checkpoint topology and model policies shared by the local search tools."""

import re
from dataclasses import dataclass

TRUNK = re.compile(r"(?:model(?:\.language_model)?|language_model\.model)\.layers\.(\d+)\.")
EXPERT = re.compile(
    TRUNK.pattern + r"mlp\.experts\.(?:(\d+)\.)?(gate_up_proj|gate_proj|up_proj|down_proj)$"
)
VISION = r"(?:model\.)?(?:visual|vit|vision_tower|vision_model)\."


@dataclass(frozen=True)
class Adapter:
    model_type: str
    depth: int
    moe: bool
    vision: bool

    family = ""
    prefixes = ()
    dense_template = None
    moe_template = None
    protect_first = False
    require_experts = False
    allowed_formats = None
    fallback_cap = None
    fallback_format = None
    supports_images = False
    calibration_keys = frozenset()
    text_model_check = None

    def check_format(self, fmt):
        if self.allowed_formats is not None and fmt not in self.allowed_formats:
            raise ValueError(f"{self.family}: expected one of {self.allowed_formats}")

    @classmethod
    def matches(cls, name):
        return re.sub("[^a-z0-9]", "", name.lower()).startswith(cls.prefixes)

    def default_template(self):
        path = self.moe_template if self.moe else self.dense_template
        if self.vision or path is None:
            raise ValueError(f"{self.model_type}: specify a compatible base.template")
        return path

    @staticmethod
    def calibration_args(cfg, args):
        return args

    def prepare(self, cfg, index):
        """Protect the visual encoder and flat draft blocks outside the text stack."""
        quant = cfg["compression"]["quantization"]
        if cfg["compression"]["name"] != "PTQWeightOnly":
            return
        ignore = quant.setdefault("ignore_layers", [])
        protected = ["re:" + VISION] if self.vision else []
        if self.depth:
            draft = {m[0] for key in index if (m := TRUNK.match(key)) and int(m[1]) >= self.depth}
            protected.extend("re:" + re.escape(prefix) for prefix in sorted(draft))
        ignore.extend(pattern for pattern in protected if pattern not in ignore)

    def trunk_layer(self, name):
        match = TRUNK.match(name)
        if match:
            layer = int(match[1])
            if (not self.depth or layer < self.depth) and (layer != 0 or not self.protect_first):
                return layer
        return None

    def budget(self, count, maximum=None, ratio=None):
        """A model cap is an upper bound, not a requirement to use the whole budget."""
        limits = []
        if self.fallback_cap is not None:
            limits.append(int(count * self.fallback_cap))
        if maximum is not None:
            if type(maximum) is not int or maximum < 0:
                raise ValueError("max_fallback_layers must be a nonnegative integer")
            limits.append(maximum)
        if ratio is not None:
            if type(ratio) not in (float, int) or not 0 <= ratio <= 1:
                raise ValueError("max_fallback_ratio must be between 0 and 1")
            limits.append(int(count * ratio))
        return min(limits, default=0)


class Qwen(Adapter):
    family = "qwen"
    prefixes = ("qwen",)
    dense_template = "configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml"
    moe_template = "configs/qwen3/ptq/mixed/qwen3_moe_mxfp8_nvfp4_gptq.yaml"

    def default_template(self):
        if self.model_type.startswith("qwen3_5"):
            return "configs/qwen3_5/int8_channel/qwen3_5_int8_channel.yaml"
        return super().default_template()


class GLM(Adapter):
    family = "glm"
    prefixes = ("glm",)
    dense_template = "configs/glm4/fp8_dynamic/glm4_6-fp8_dynamic.yaml"
    moe_template = "configs/glm5/ptq/mixed/glm5_fp8_nvfp4_gptq.yaml"
