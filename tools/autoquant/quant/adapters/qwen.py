# SPDX-License-Identifier: Apache-2.0
from .base import Adapter


class Qwen(Adapter):
    family = "qwen"
    prefixes = ("qwen",)

    def default_template(self):
        if self.model_type.startswith("qwen3_5"):
            return "configs/qwen3_5/int8_channel/qwen3_5_int8_channel.yaml"
        if self.vision:
            return super().default_template()
        if self.moe:
            return "configs/qwen3/ptq/mixed/qwen3_moe_mxfp8_nvfp4_gptq.yaml"
        return "configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml"
