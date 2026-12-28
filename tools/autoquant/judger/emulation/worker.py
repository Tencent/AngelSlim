# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-rank vLLM instrumentation, independent of the selected expert backend."""


class LinearQDQWorker:
    """Mixin registered as tools.autoquant.judger.emulation.LinearQDQWorker."""

    def autoquant_hy4_text_profile(self):
        from tools.autoquant.quant.adapters.hy4 import verify_text_model

        profile = verify_text_model(self.get_model())
        if profile["sink_layers"] and not self.vllm_config.attention_config.sparse_mla_force_mqa:
            raise ValueError("HY4 sparse prefill would not apply attention sinks")
        return profile

    def evaluation_kernel_profile(self):
        from tools.autoquant.judger.execution import rank_profile

        seen = getattr(self, "_autoquant_seen", set())
        expected = getattr(self, "_autoquant_linear_count", 0)
        if len(seen) != expected:
            raise ValueError(f"MXFP8 activation QDQ coverage mismatch: {len(seen)} of {expected}")
        profile = rank_profile(self.get_model(), seen)
        if hasattr(self, "_autoquant_probe"):
            profile["ablation"] = self._autoquant_probe()
        return profile

    def autoquant_install_ablation(self, modes):
        from .ablation import install

        if hasattr(self, "_autoquant_probe"):
            raise ValueError("runtime QDQ requires a fresh worker")
        self._autoquant_probe = install(self.get_model(), modes)

    def autoquant_install_transforms(self, checkpoint, targets, model_name):
        from angelslim.compressor.transform.linear_transforms import install_online

        if not self.vllm_config.model_config.enforce_eager:
            raise ValueError("online activation transforms require eager execution")
        return install_online(
            self.get_model(), checkpoint=checkpoint, targets=targets, model_name=model_name
        )

    def autoquant_install_linear_qdq(self):
        from .mxfp8 import install_linear_hooks

        if hasattr(self, "_autoquant_linear_count"):
            raise ValueError("Linear QDQ already installed on this worker")
        self._autoquant_seen = set()
        self._autoquant_linear_count = install_linear_hooks(self.get_model(), self._autoquant_seen)
        return self._autoquant_linear_count
