# Copyright 2025 Tencent Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import List

from ..observers import (
    AbsMaxChannelWiseWeightObserver,
    AbsMaxGroupWiseWeightObserver,
    AbsmaxPerchannelObserver,
    AbsmaxPertensorObserver,
)

ACT_OBSERVERS_CLASS = {
    "per-tensor": AbsmaxPertensorObserver,
    "per-channel": AbsmaxPerchannelObserver,
}
WEIGHT_OBSERVERS_CLASS = {
    "per-tensor": AbsmaxPertensorObserver,
    "per-channel": AbsMaxChannelWiseWeightObserver,
    "per-group": AbsMaxGroupWiseWeightObserver,
}

KVCACHE_OBSERVERS_CLASS = {
    "per-channel": AbsmaxPerchannelObserver,
    "per-tensor": AbsmaxPertensorObserver,
}


class QuantConfig:
    r"""
    Configure how to quantize a model or a part of the model. It will map each layer to
    an instance of observers by the settings.

    Args:
        config: The quant config.
    Examples:
        .. code-block:: python

            >>> from slim.quant import QuantConfig
            >>> q_config = QuantConfig(yaml_config)
    """

    def __init__(self, config, global_config=None):
        # quant_algo change
        self.act_observer = None
        self.weight_observer = None
        self.kv_cache_observer = None

        quantization_args = config.quantization
        self.quant_algo = quantization_args.name
        self.quant_bit = quantization_args.bits
        self.quant_helpers = quantization_args.quant_helpers
        act_quant_method = quantization_args.quant_method.get("activation", None)
        weight_quant_method = quantization_args.quant_method["weight"]
        kv_cache_quant_method = quantization_args.quant_method.get("kv_cache", None)
        self.cpu_convert = quantization_args.cpu_convert
        self.save_name = quantization_args.save_name
        self.quant_talker = getattr(quantization_args, "quant_talker", False)
        self.quant_analyse = bool(getattr(quantization_args, "quant_analyse", False))
        raw_report_path = getattr(quantization_args, "error_report_path", None)
        if isinstance(raw_report_path, str):
            raw_report_path = raw_report_path.strip() or None
        self.error_report_path = raw_report_path

        if global_config:
            self.max_seq_length = global_config.max_seq_length
            self.hidden_size = global_config.hidden_size
            self.model_arch_type = global_config.model_arch_type

        if "fp8" in self.quant_algo:
            is_dynamic = "dynamic" if "dynamic" in self.quant_algo else "static"
            assert (
                is_dynamic or act_quant_method is not None
            ), "[Error] fp8_static need act_quant_method"
            self.act_observer = (
                ACT_OBSERVERS_CLASS[act_quant_method] if "static" in is_dynamic else None
            )
            self.weight_observer = WEIGHT_OBSERVERS_CLASS[weight_quant_method]
            self.kv_cache_observer = (
                KVCACHE_OBSERVERS_CLASS[kv_cache_quant_method]
                if kv_cache_quant_method is not None
                else None
            )

            if "w4a8" in self.quant_algo:
                group_size = (
                    128
                    if quantization_args.quant_method["group_size"] == -1
                    else quantization_args.quant_method["group_size"]
                )
                self.quant_algo_info = {
                    "w": f"int4_{weight_quant_method}",
                    "w_group_size": group_size,
                    "ignore_layers": quantization_args.ignore_layers,
                }
            else:
                self.quant_algo_info = {
                    "w": f"fp8_{weight_quant_method}",
                    "ignore_layers": quantization_args.ignore_layers,
                }

            if act_quant_method is not None:
                self.quant_algo_info["a"] = f"fp8_{act_quant_method}-{is_dynamic}"
            if kv_cache_quant_method is not None:
                self.quant_algo_info["c"] = f"fp8_{kv_cache_quant_method}"
            self.low_memory = config.quantization.low_memory
            self.quant_vit = config.quantization.quant_vit
        elif "w4a8i8" in self.quant_algo:
            group_size = quantization_args.quant_method["group_size"]
            self.quant_algo_info = {
                "group_size": group_size,
                "ignore_layers": quantization_args.ignore_layers,
            }
            self.low_memory = config.quantization.low_memory
        elif "int8" in self.quant_algo:
            is_dynamic = "dynamic" if "dynamic" in self.quant_algo else "static"
            assert (
                is_dynamic or act_quant_method is not None
            ), "[Error] int8_static need act_quant_method"
            self.act_observer = (
                ACT_OBSERVERS_CLASS[act_quant_method] if "static" in is_dynamic else None
            )
            self.weight_observer = WEIGHT_OBSERVERS_CLASS[weight_quant_method]
            self.kv_cache_observer = (
                KVCACHE_OBSERVERS_CLASS[kv_cache_quant_method]
                if kv_cache_quant_method is not None
                else None
            )
            self.quant_algo_info = {
                "w": f"int8_{weight_quant_method}",
                "ignore_layers": quantization_args.ignore_layers,
            }
            if act_quant_method is not None:
                self.quant_algo_info["a"] = f"int8_{act_quant_method}-{is_dynamic}"
            if kv_cache_quant_method is not None:
                self.quant_algo_info["c"] = f"int8_{kv_cache_quant_method}"
            self.low_memory = config.quantization.low_memory
        elif "int4_awq" in self.quant_algo:
            self.act_observer = None
            self.weight_observer = None
            self.kv_cache_observer = None
            group_size = (
                128
                if quantization_args.quant_method["group_size"] == -1
                else quantization_args.quant_method["group_size"]
            )
            self.quant_algo_info = {
                "zero_point": quantization_args.quant_method["zero_point"],
                "group_size": int(group_size),
                "mse_range": quantization_args.quant_method["mse_range"],
            }
            self.low_memory = config.quantization.low_memory
        elif "int4_gptq" in self.quant_algo or "int4_gptaq" in self.quant_algo:
            self.act_observer = None
            self.weight_observer = None
            self.kv_cache_observer = None
            group_size = (
                128
                if quantization_args.quant_method["group_size"] == -1
                else quantization_args.quant_method["group_size"]
            )
            self.quant_algo_info = {
                "group_size": group_size,
                "ignore_layers": quantization_args.ignore_layers,
                "checkpoint_format": "gptq",
                "dequant_to_bf16": quantization_args.quant_method.get("dequant_to_bf16", False),
                "actorder": quantization_args.quant_method.get("actorder", True),
            }
        elif "nvfp4_gptq" in self.quant_algo or "nvfp4_gptaq" in self.quant_algo:
            # NVFP4 weight format optimized with the GPTQ error-compensation
            # loop (weight-only). Shares the GPTQ runner with int4_gptq; the
            # weight_format flag routes the per-format quant primitives. The
            # NVFP4 micro-scaling block is fixed at 16. act-order may stay on:
            # the GPTQ runner folds the input permutation into the previous
            # layer's output channels, so the 16-element block stays physically
            # contiguous along K even when columns are reordered.
            self.act_observer = None
            self.weight_observer = None
            self.kv_cache_observer = None
            block_size = (
                16
                if quantization_args.quant_method["group_size"] == -1
                else quantization_args.quant_method["group_size"]
            )
            self.quant_algo_info = {
                # ``group_size`` is read by the GPTQ runner; ``block_size`` by
                # the NVFP4 packing path. Keep them in sync.
                "group_size": block_size,
                "block_size": block_size,
                "ignore_layers": quantization_args.ignore_layers,
                "weight_format": "nvfp4",
                "checkpoint_format": "nvfp4",
                "dequant_to_bf16": quantization_args.quant_method.get("dequant_to_bf16", False),
                "actorder": quantization_args.quant_method.get("actorder", True),
                "share_gate_up_weight_scale_2": quantization_args.quant_method.get(
                    "share_gate_up_weight_scale_2", True
                ),
                "w": f"nvfp4_{weight_quant_method}",
            }
        elif "nvfp4" in self.quant_algo:
            is_weight_only = "weight_only" in self.quant_algo
            is_dynamic = "dynamic" if "dynamic" in self.quant_algo else "static"
            if not is_weight_only:
                assert (
                    is_dynamic or act_quant_method is not None
                ), "[Error] nvfp4 need act_quant_method"
            self.act_observer = (
                AbsmaxPertensorObserver
                if (not is_weight_only and "static" in is_dynamic)
                else None
            )
            self.weight_observer = AbsmaxPertensorObserver
            self.kv_cache_observer = None
            block_size = (
                16
                if quantization_args.quant_method["group_size"] == -1
                else quantization_args.quant_method["group_size"]
            )

            self.quant_algo_info = {
                "w": f"nvfp4_{weight_quant_method}",
                "ignore_layers": quantization_args.ignore_layers,
                "block_size": block_size,
                "weight_only": is_weight_only,
            }

            if not is_weight_only and act_quant_method is not None:
                self.quant_algo_info["a"] = f"nvfp4_{act_quant_method}-{is_dynamic}"
        elif "daq" in self.quant_algo:
            self.quant_algo_info = {
                "ignore_layers": quantization_args.ignore_layers,
            }
            self.low_memory = False
            self._quantization_config = quantization_args

        if "smooth" in self.quant_helpers:
            self.smooth_alpha = quantization_args.smooth_alpha
            self.smooth_observer = ACT_OBSERVERS_CLASS["per-channel"]
        self.custom_observe_layers_names = "default"

    def custom_observe_layers(
        self,
        names: List,
        act_observer="default",
        weight_observer="default",
        kv_cache_observer="default",
    ):
        """
        name supports fuzzy search.
        """
        self.custom_observe_layers_names = names
        self.act_observer = (
            act_observer if act_observer in ACT_OBSERVERS_CLASS else self.act_observer
        )
        self.weight_observer = (
            weight_observer if weight_observer in WEIGHT_OBSERVERS_CLASS else self.weight_observer
        )
        self.kv_cache_observer = (
            kv_cache_observer
            if kv_cache_observer in KVCACHE_OBSERVERS_CLASS
            else self.kv_cache_observer
        )
