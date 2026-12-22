# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-rank vLLM instrumentation, independent of the selected expert backend."""


class LinearQDQWorker:
    """Mixin for vLLM's worker_extension_cls. Methods run once per TP rank."""

    def autoquant_hy4_text_profile(self):
        from angelslim.compressor.quant.vllm_calib.hy4_text import verify_text_model

        profile = verify_text_model(self.get_model())
        if profile["sink_layers"] and not self.vllm_config.attention_config.sparse_mla_force_mqa:
            raise ValueError("HY4 sparse prefill would not apply attention sinks")
        return profile

    def autoquant_execution_profile(self):
        from tools.autoquant.judger.execution import rank_profile

        profile = rank_profile(self.get_model(), getattr(self, "_autoquant_seen", set()))
        if hasattr(self, "_autoquant_probe"):
            profile["ablation"] = self._autoquant_probe()
        return profile

    def autoquant_install_ablation(self, modes):
        from tools.autoquant.judger.qdq import install

        if hasattr(self, "_autoquant_probe"):
            raise ValueError("runtime QDQ requires a fresh worker")
        self._autoquant_probe = install(self.get_model(), modes)

    def autoquant_install_linear_qdq(self):
        from vllm.model_executor.kernels.linear.mxfp8.emulation import (
            EmulationMxfp8LinearKernel,
        )

        from tools.autoquant.judger.qdq import mxfp8_qdq

        self._autoquant_seen = set()

        def pre_hook(layer, inputs):
            x = inputs[0]
            if not x.numel():
                return
            out = mxfp8_qdq(x)
            self._autoquant_seen.add(id(layer))
            return (out, *inputs[1:])

        count = 0
        for layer in self.get_model().modules():
            kernel = getattr(getattr(layer, "scheme", None), "kernel", None)
            if isinstance(kernel, EmulationMxfp8LinearKernel):
                layer.register_forward_pre_hook(pre_hook)
                count += 1
        return count

    def autoquant_linear_qdq_hits(self):
        return len(self._autoquant_seen)
