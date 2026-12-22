# AngelSlim mcore QAD backend

This package provides AngelSlim's isolated mcore backend for distributed,
scale-only quantization-aware training and distillation.

For supported recipes, use the model-specific examples for
[Qwen3-MoE](../../../configs/qwen3/mcore_qad/) or [HunYuan-3](../../../configs/Hy3/mcore_qad/).

AngelSlim's YAML runner automatically creates a missing reshardable mcore checkpoint
from the configured Hugging Face model before scale-only training starts.

This package is distributed under AngelSlim's Apache-2.0 license.
