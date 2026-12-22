# SPDX-License-Identifier: Apache-2.0
"""Model-independent AutoQuant method and checkpoint layout contracts."""

# Whole-recipe methods supported by the native HF pipeline.
PTQ_METHODS = {
    "fp8_static",
    "fp8_dynamic",
    "int8_dynamic",
    "int4_gptq",
    "int4_gptaq",
    "int4_awq",
    "nvfp4",
    "nvfp4_weight_only",
    "nvfp4_gptq",
    "nvfp4_gptaq",
}

# Four-bit source formats supported by mixed export and whole-layer promotion.
PACKED_FIELDS = {
    "nvfp4": ("weight_packed", "weight_scale", "weight_global_scale", "input_global_scale"),
    "int4_group": ("weight_packed", "weight_scale", "weight_shape"),
    "mxfp4": ("weight_packed", "weight_scale"),
}
