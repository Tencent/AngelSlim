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

import json
import os
import warnings

import torch
import torch.distributed as dist
from safetensors.torch import load_file
from transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextExperts

from ...utils import (
    decide_device_for_distributed,
    find_parent_layer_and_sub_name,
    print_info,
)
from ..compressor_factory import CompressorFactory
from ..transform import TransformFactory
from .core import (
    PTQHook,
    QuantDiagnosticReporter,
    capture_ref_weight,
    effective_scale_dicts,
    merge_distributed_reports,
    record_qdq_weight_error,
)
from .modules import AWQ, FP8, GPTQ, INT8, NVFP4, W4A8INT8, LeptoFP8, SmoothQuant

__all__ = ["PTQ"]


@CompressorFactory.register
class PTQ:
    def __init__(self, model, slim_config=None):
        """
        Args:
            model(nn.Moudle, required): the model to be quant.
            slim_config(dict, required): the configuration for quantization.
                - compress_config: the configuration for compression.
                - transform_config: the configuration for transform.
                - global_config: the global configuration for the model.
        """
        self.quant_model = model
        # init ptq config of model
        self.quant_model.init_ptq(slim_config)
        self.absolute_model_path = slim_config["global_config"].absolute_model_path
        self.quant_algo = self.quant_model.quant_config.quant_algo

        quant_config = self.quant_model.quant_config
        raw_report_path = getattr(quant_config, "error_report_path", None)
        if isinstance(raw_report_path, str):
            raw_report_path = raw_report_path.strip() or None
        diagnostics_enabled = bool(
            getattr(quant_config, "quant_analyse", False) or raw_report_path
        )
        self.diagnostic_reporter = (
            QuantDiagnosticReporter(
                quant_algo=self.quant_algo,
                report_path=raw_report_path,
            )
            if diagnostics_enabled
            else None
        )

        # init transform
        # TODO(gavinlee) will be deprecated, and move to transform, now only for smoothquant
        self.quant_helpers = self.quant_model.quant_config.quant_helpers

        # create transform, for example, smoothquant
        self.transform_runner = TransformFactory.create(self.quant_model, slim_config)
        # trasform first, then run quantization
        self.transform_runner.run()

        # NVFP4 weight-only GPTQ (``nvfp4_gptq``) is driven by the GPTQ runner
        # and computes its scales directly from weights, so it must NOT install
        # the activation/weight observer hook even though "nvfp4" is in algo.
        is_gptq = "gptq" in self.quant_algo or "gptaq" in self.quant_algo
        if (
            "fp8" in self.quant_algo
            or "int8" in self.quant_algo
            or ("nvfp4" in self.quant_algo and not is_gptq)
        ):
            # Add ptq observer hook
            self.ptq_hook = PTQHook(self.quant_model)
            self.ptq_hook.apply_hook()

        if is_gptq:
            max_seq_length = self.quant_model.quant_config.max_seq_length
            hidden_size = self.quant_model.quant_config.hidden_size
            self.gptq = GPTQ(
                self.quant_model,
                seq_length=max_seq_length,
                hidden_size=hidden_size,
                actorder=self.quant_model.quant_config.quant_algo_info.get("actorder", True),
                diagnostic_reporter=self.diagnostic_reporter,
            )
        elif "w4a8i8" in self.quant_algo:
            max_seq_length = self.quant_model.quant_config.max_seq_length
            hidden_size = self.quant_model.quant_config.hidden_size
            self.w4a8i8 = W4A8INT8(
                self.quant_model,
                seq_length=max_seq_length,
                hidden_size=hidden_size,
                diagnostic_reporter=self.diagnostic_reporter,
            )
        elif "awq" in self.quant_algo:
            max_seq_length = self.quant_model.quant_config.max_seq_length
            hidden_size = self.quant_model.quant_config.hidden_size
            model_arch_type = self.quant_model.quant_config.model_arch_type
            self.awq = AWQ(
                self.quant_model,
                seq_length=max_seq_length,
                hidden_size=hidden_size,
                model_arch_type=model_arch_type,
                mse_range=self.quant_model.quant_config.quant_algo_info["mse_range"],
                observer_layer_classes=self.quant_model.observer_layer_classes,
                low_memory=self.quant_model.quant_config.low_memory,
                diagnostic_reporter=self.diagnostic_reporter,
            )
        elif "fp8" in self.quant_algo:
            max_seq_length = self.quant_model.quant_config.max_seq_length
            hidden_size = self.quant_model.quant_config.hidden_size
            model_arch_type = self.quant_model.quant_config.model_arch_type
            if "lepto" in self.quant_algo:
                self.fp8 = LeptoFP8(
                    self.ptq_hook,
                    self.quant_model,
                    seq_length=max_seq_length,
                    hidden_size=hidden_size,
                    model_arch_type=model_arch_type,
                    low_memory=self.quant_model.quant_config.low_memory,
                    diagnostic_reporter=self.diagnostic_reporter,
                )
            else:
                self.fp8 = FP8(
                    self.quant_model,
                    seq_length=max_seq_length,
                    hidden_size=hidden_size,
                    model_arch_type=model_arch_type,
                    low_memory=self.quant_model.quant_config.low_memory,
                )
        elif "int8" in self.quant_algo:
            max_seq_length = self.quant_model.quant_config.max_seq_length
            hidden_size = self.quant_model.quant_config.hidden_size
            model_arch_type = self.quant_model.quant_config.model_arch_type
            self.int8 = INT8(
                self.quant_model,
                seq_length=max_seq_length,
                hidden_size=hidden_size,
                model_arch_type=model_arch_type,
                low_memory=self.quant_model.quant_config.low_memory,
            )
        elif "nvfp4" in self.quant_algo:
            self.nvfp4 = NVFP4(self.quant_model)
        else:
            raise NotImplementedError(f"[AngelSlim Error] algo {self.quant_algo} is not support")

        if "smooth" in self.quant_helpers:
            self.smooth = SmoothQuant(
                self.quant_model,
                self.ptq_hook,
                alpha=self.quant_model.quant_config.smooth_alpha,
            )

    def calibrate(self, dataloader):
        if "gptq" in self.quant_algo or "gptaq" in self.quant_algo:
            self.gptq.run(dataloader)
        elif "w4a8i8" in self.quant_algo:
            self.w4a8i8.run(dataloader)
        elif "awq" in self.quant_algo:
            self.awq.run(dataloader)
        elif "fp8" in self.quant_algo:
            self.fp8.run(dataloader)
        elif "int8" in self.quant_algo:
            self.int8.run(dataloader)
        elif "nvfp4" in self.quant_algo:
            self.nvfp4.run(dataloader)
        else:
            raise AssertionError(
                f"[AngelSlim Error] algo {self.quant_algo} is not support calibrate"
            )

    def convert(self):
        """
        Saves scales and inserts QDQ modules.
        """
        print_info("Start convert model...")
        if "gptq" in self.quant_algo or "gptaq" in self.quant_algo:
            self.gptq.convert()
        elif "w4a8i8" in self.quant_algo:
            self.w4a8i8.convert()
        elif "awq" in self.quant_algo:
            self.awq.convert()
        elif "lepto" in self.quant_algo:
            self.fp8.convert()
        else:
            if "smooth" in self.quant_helpers:
                self.smooth.convert()
            self._convert()

        self.transform_runner.convert()
        print_info("convert model done.")

    def _export_diagnostics(self, save_path: str):
        if self.diagnostic_reporter is None:
            return
        eff_act_scales, eff_weight_scales = effective_scale_dicts(
            self.quant_model, self.quant_algo
        )
        self.diagnostic_reporter.record_scale_analysis(eff_act_scales, eff_weight_scales)
        # Gather rank-local diagnostics onto Rank 0 strictly BEFORE save_func.save()
        # or gptq.save() can tear down the distributed process group.
        is_writer = merge_distributed_reports(self.diagnostic_reporter)
        err_box = [None]
        if is_writer:
            try:
                report_file = self.diagnostic_reporter.export(save_path)
                if report_file:
                    print_info(f"Quantization error report saved to: {report_file}")
            except Exception as exc:
                err_box[0] = f"{type(exc).__name__}: {exc}"
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            dist.broadcast_object_list(err_box, src=0)
        if err_box[0] is not None:
            raise OSError(f"Failed to export quantization error report: {err_box[0]}")

    def save(self, save_path: str):
        """
        Save PTQ scales or ckpt.
        """
        self.transform_runner.save()

        if (
            hasattr(self.quant_model.quant_config, "quant_analyse")
            and self.quant_model.quant_config.quant_analyse
        ):
            # scale analyse
            # Scales are not always 0-dim: per-channel / group-wise quantization
            # keeps one scale per channel or group, so these tensors usually hold
            # more than one element (the int8_dynamic configs default to
            # `weight: "per-channel"`). `if tensor > 1.5` then raises
            # "Boolean value of Tensor with more than one value is ambiguous".
            # Using effective float32 scales also avoids CPU float8_e4m3fn gt_cpu
            # errors and unscaled NVFP4 level-1 code false positives.
            eff_act_scales, eff_weight_scales = effective_scale_dicts(
                self.quant_model, self.quant_algo
            )
            for k, act_scales_data in eff_act_scales.items():
                if torch.any(act_scales_data > 1.5):
                    print_info(
                        f"[AngelSlim Warning] Act_scales {k}: "
                        f"The weight is too high:{act_scales_data.max().item()}. "
                        f"It is recommended to clip it to 1.5 "
                    )
            for k, weight_scales_data in eff_weight_scales.items():
                if torch.any(weight_scales_data > 1.5):
                    print_info(
                        f"[AngelSlim Warning] Weight_scales {k}: "
                        f"The weight is too high:{weight_scales_data.max().item()}. "
                        f"It is recommended to clip it to 1.5 "
                    )

        self._export_diagnostics(save_path)

        print_info("Start save PTQ ckpt to: {}".format(save_path))
        if "gptq" in self.quant_algo or "gptaq" in self.quant_algo:
            self.gptq.save(save_path)
        elif "w4a8i8" in self.quant_algo:
            self.w4a8i8.save(save_path)
        elif "awq" in self.quant_algo:
            self.awq.save(save_path)
        else:
            save_func = self.quant_model.get_save_func()(self.quant_model)
            save_func.save(save_path)

    def get_meta_weights_info(self, model):
        """Get detailed information of all meta weights."""
        meta_params = []

        for name, param in model.named_parameters():
            if param.device.type == "meta":
                meta_params.append(
                    {
                        "name": name,
                    }
                )
        return meta_params

    def set_meta_weights_info(self, model):
        """Replace all meta weights with the real ones loaded from disk."""
        orign_w_dict = {}
        for name, param in model.named_parameters():
            if param.device.type == "meta":
                with open(
                    os.path.join(self.absolute_model_path, "model.safetensors.index.json"),
                    "r",
                ) as f:
                    model_index = json.load(f)
                orign_w_file = os.path.join(
                    self.absolute_model_path,
                    model_index["weight_map"][name],
                )
                if orign_w_file in orign_w_dict.keys():
                    orign_w = orign_w_dict[orign_w_file]
                else:
                    orign_w = load_file(orign_w_file, device="cpu")
                    orign_w_dict[orign_w_file] = orign_w

                empty_tensor = torch.empty(param.data.shape, dtype=param.data.dtype, device="cpu")
                new_param = torch.nn.Parameter(empty_tensor)
                new_param.data = orign_w[name]
                parts = name.split(".")
                current_module = model

                # Navigate to the module that owns the parameter
                for part in parts[:-1]:
                    current_module = getattr(current_module, part)

                # Set the new parameter on the target module
                setattr(current_module, parts[-1], new_param)

        del orign_w_dict

    def _convert(self):
        self.set_meta_weights_info(self.quant_model.model)
        print_info(f"Meta weight:{self.get_meta_weights_info(self.quant_model.model)}")

        # For nvfp4 weight-only, skip observer-based scale collection
        # (scales are computed directly from weights in post_process)
        is_nvfp4_weight_only = (
            "nvfp4" in self.quant_algo
            and self.quant_model.quant_config.quant_algo_info.get("weight_only", False)
        )

        if not is_nvfp4_weight_only:
            # 1. get act, weight and kv-cache scale
            for name, sub_layer in self.ptq_hook.quant_layers_dict.items():
                if (
                    getattr(self.ptq_hook.observer_dict[sub_layer], "act_observer")  # noqa: B009
                    is not None
                ):
                    try:
                        self.quant_model.act_scales_dict[name] = self.ptq_hook.observer_dict[
                            sub_layer
                        ].act_observer.scales()
                    except ValueError:
                        self.quant_model.act_scales_dict[name] = torch.tensor(
                            1.0, device=torch.cuda.current_device()
                        )
                        warnings.warn(
                            f"Not calibrated for {name}. Using default act scale 1.0.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                if (
                    getattr(self.ptq_hook.observer_dict[sub_layer], "kv_cache_observer", None)
                    is not None
                ):
                    self.quant_model.kv_cache_scales_dict[name] = self.ptq_hook.observer_dict[
                        sub_layer
                    ].kv_cache_observer.scales()
                if (
                    getattr(self.ptq_hook.observer_dict[sub_layer], "weight_observer", None)
                    is not None
                ):
                    if sub_layer.weight.device.type == "meta":
                        with open(
                            os.path.join(self.absolute_model_path, "model.safetensors.index.json"),
                            "r",
                        ) as f:
                            model_index = json.load(f)
                        orign_w_file = os.path.join(
                            self.absolute_model_path,
                            model_index["weight_map"][name + ".weight"],
                        )
                        orign_w = load_file(orign_w_file, device="cpu")
                        print_info(f"Load meta weight {name} from file {orign_w_file}")
                        sub_layer.to_empty(device="cpu")
                        sub_layer.weight.data = orign_w[name + ".weight"]

                        if hasattr(sub_layer, "bias"):
                            if (name + ".bias") in model_index["weight_map"]:
                                orign_b_file = os.path.join(
                                    self.absolute_model_path,
                                    model_index["weight_map"][name + ".bias"],
                                )
                                orign_b = load_file(orign_b_file, device="cpu")
                                print_info(f"Load meta bias {name} from file {orign_b_file}")
                                sub_layer.bias.data = orign_b[name + ".bias"]
                            else:
                                print_info(f"{name + '.bias'} not found. Set bias to None.")
                                sub_layer.bias = None

                    weight_scales = self.quant_model.get_weight_scales(
                        sub_layer, self.ptq_hook.observer_dict[sub_layer].weight_observer
                    )
                    self.quant_model.weight_scales_dict[name] = weight_scales

        self.ptq_hook.remove_hook()
        torch.cuda.empty_cache()

        self.ptq_hook.post_process()

        quant_convert_module = self.quant_model.get_quant_convert_module()
        if "nvfp4" in self.quant_algo:
            if is_nvfp4_weight_only:
                # Populate weight_observer_amax_dict for fuse_observer_amax in weight-only mode
                self.quant_model.weight_observer_amax_dict = {}
                total_layers = len(self.ptq_hook.quant_layers_dict)
                for idx, (name, sub_layer) in enumerate(self.ptq_hook.quant_layers_dict.items()):
                    weight = sub_layer.weight.detach()
                    self.quant_model.weight_observer_amax_dict[name] = weight.abs().max()
                    if (idx + 1) % 10 == 0 or (idx + 1) == total_layers:
                        print_info(f"[weight_observer_amax] {idx + 1}/{total_layers} layers done.")
            else:
                self.quant_model.get_observer_values()
        # 2. insert qdq module

        pack_on_gpu = not self.quant_model.quant_config.cpu_convert and torch.cuda.is_available()
        pack_device = decide_device_for_distributed() if pack_on_gpu else None
        total_convert_layers = len(self.ptq_hook.quant_layers_dict)
        for convert_idx, (name, sub_layer) in enumerate(self.ptq_hook.quant_layers_dict.items()):
            parent_layer, sub_name = find_parent_layer_and_sub_name(quant_convert_module, name)

            if self.quant_model.quant_config.cpu_convert:
                sub_layer = sub_layer.to("cpu")
            elif pack_on_gpu:
                sub_layer = sub_layer.to(pack_device)

            ref_weight = (
                capture_ref_weight(sub_layer) if self.diagnostic_reporter is not None else None
            )

            if "nvfp4" in self.quant_algo:
                self.nvfp4.post_process(sub_layer, name)
                qdq_module = self.quant_model.get_nvfp4_qdq_module(sub_layer, name)
            else:
                qdq_module = self.quant_model.get_qdq_module(sub_layer, name)

            if self.diagnostic_reporter is not None and ref_weight is not None:
                record_qdq_weight_error(
                    self.diagnostic_reporter,
                    name,
                    sub_layer,
                    qdq_module,
                    self.quant_model,
                    self.quant_algo,
                    ref_weight,
                )
                del ref_weight

            if pack_on_gpu:
                qdq_module = qdq_module.to("cpu")
                sub_layer.to("cpu")
                for scales in (
                    self.quant_model.weight_scales_dict,
                    self.quant_model.weight_scales_dict_2,
                    self.quant_model.act_scales_dict,
                ):
                    if name in scales and isinstance(scales[name], torch.Tensor):
                        scales[name] = scales[name].to("cpu")
                torch.cuda.empty_cache()

            if qdq_module is not sub_layer:
                setattr(parent_layer, sub_name, qdq_module)

            if (convert_idx + 1) % 10 == 0 or (convert_idx + 1) == total_convert_layers:
                print_info(f"[convert/qdq] {convert_idx + 1}/{total_convert_layers} layers done.")

        # 3. insert moe qdq module
        # For qwen3_vl_moe models, we need to insert MoEQDQModule for MOE experts,
        # since these modules contain gate_up_proj and down_proj, which are defined as
        # nn.Parameters, not nn.Linear.
        if Qwen3VLMoeTextExperts in self.quant_model.observer_layer_classes:
            for name, sub_layer in self.quant_model.model.named_modules():
                parent_layer, sub_name = find_parent_layer_and_sub_name(quant_convert_module, name)
                moe_qdq_module = self.quant_model.get_moe_qdq_module(sub_layer, name)
                if moe_qdq_module is not sub_layer:
                    setattr(parent_layer, sub_name, moe_qdq_module)

        self.quant_model.quantized = True

    def __getattr__(self, item):
        return super().__getattr__(item)
