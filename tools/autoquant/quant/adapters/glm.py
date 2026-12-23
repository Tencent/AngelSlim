# SPDX-License-Identifier: Apache-2.0
from .base import Adapter


class GLM(Adapter):
    family = "glm"
    prefixes = ("glm",)

    def default_template(self):
        if self.vision:
            return super().default_template()
        if self.moe:
            return "configs/glm5/ptq/mixed/glm5_fp8_nvfp4_gptq.yaml"
        return "configs/glm4/fp8_dynamic/glm4_6-fp8_dynamic.yaml"
