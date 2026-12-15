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

from ....utils import print_info
from ..observers import ParentObserver, PTQObserver
from .quant_func import get_fp_maxval, get_fp_search_maxval

__all__ = ["PTQHook"]


class PTQHook:
    def __init__(self, model):
        self.quant_model = model
        self._forward_hook_list = []
        # {name: layer}
        self.quant_layers_dict = {}
        # {layer: observer}
        self.observer_dict = {}
        self.kv_names = []

    def apply_hook(self):
        print_info("Searching observer layers...")
        self.quant_layers_dict = self._get_quant_layers()
        print_info(f"Find {len(self.quant_layers_dict)} quant layers.")
        self.kv_names = self.quant_model.get_kvcache_observer_layers_names(
            self.quant_layers_dict.keys()
        )
        act_observer = self.quant_model.quant_algo_dict["act_observer"]
        weight_observer = self.quant_model.quant_algo_dict["weight_observer"]
        kv_cache_observer = self.quant_model.quant_algo_dict["kv_cache_observer"]

        quant_parent_dict = self.quant_model.get_parent_dict(self.quant_layers_dict)
        parent_observers = {v: ParentObserver() for v in set(quant_parent_dict.values())}

        # apply observers
        for name, sub_layer in self.quant_layers_dict.items():
            extra_kwargs = (
                {"parent_observer": parent_observers[quant_parent_dict[name]]}
                if name in quant_parent_dict
                else {}
            )
            observer = PTQObserver(
                sub_layer,
                act_observer,
                weight_observer,
                # kv_cache_observer is now handled by monkey patching at attention level
                # so we pass None here
                None,
                self.quant_model.quant_algo_dict,
                **extra_kwargs,
            )
            forward_hook_handle = sub_layer.register_forward_hook(self._forward_hook)
            self.observer_dict[sub_layer] = observer
            self._forward_hook_list.append(forward_hook_handle)
        print_info(f"Applied {len(self.observer_dict)} observers.")

        # Apply KV cache observers using monkey patching (for attention-level observation)
        if kv_cache_observer is not None and hasattr(self.quant_model, "apply_kvcache_observers"):
            quant_bits = self.quant_model.quant_algo_dict.get("c_quant_bits", 8)
            self.quant_model.apply_kvcache_observers(
                kv_cache_observer_class=kv_cache_observer,
                quant_bits=quant_bits,
            )

    def _get_quant_layers(self):
        """Layers to quantize, without those matching the user's ``ignore_layers``.

        Ignored layers are added to ``ignore_layers`` by full name, because the
        loaders match the exported list by exact name.
        """
        # Imported here: ckpt_convert imports modules, which imports this package.
        from ..ckpt_convert.convert import compile_pattern

        # Read first: adapters append every layer they skip to this same list.
        matchers = [compile_pattern(p) for p in self.quant_model.skip_layer_names() or []]
        layers = self.quant_model.get_observer_layers()
        kept = {
            name: layer
            for name, layer in layers.items()
            if not any(match(name) for match in matchers)
        }
        ignored = [name for name in layers if name not in kept]
        if ignored:
            print_info(f"Skip {len(ignored)} layers matching ignore_layers: {ignored}")
            self.quant_model.quant_config.quant_algo_info["ignore_layers"] = (
                self.quant_model.skip_layer_names() + ignored
            )
        return kept

    def apply_smooth_hook(self, smooth_mapping_layers, smooth_observer):
        for smooth_layer, _ in smooth_mapping_layers.values():
            observer = PTQObserver(
                smooth_layer,
                act_observer=None,
                weight_observer=None,
                kv_cache_observer=None,
                quant_algo_dict=self.quant_model.quant_algo_dict,
                smooth_act_observer=smooth_observer,
            )
            forward_hook_handle = smooth_layer.register_forward_hook(self._forward_hook)
            self.observer_dict[smooth_layer] = observer
            self._forward_hook_list.append(forward_hook_handle)

    def _forward_hook(self, layer, input, output):
        x = input[0].clone() if isinstance(input, tuple) else input.clone()
        y = output[0].clone() if isinstance(output, tuple) else output.clone()
        if hasattr(self.quant_model, "apply_layer_norm_list"):
            if layer in self.quant_model.apply_layer_norm_list:
                x = self.quant_model.apply_layer_norm(layer, x)
        self.observer_dict[layer](x, y)
        return output

    def remove_hook(self):
        for hook in self._forward_hook_list:
            hook.remove()
        self._forward_hook_list = []
        # Remove KV cache observer patches if available
        if hasattr(self.quant_model, "remove_kvcache_observers"):
            self.quant_model.remove_kvcache_observers()

    def post_process(self):
        maxval = get_fp_maxval(bits=8)
        if self.quant_model.quant_algo_dict["w_quant_algo"] == "fp8":
            for k, v in self.quant_model.weight_scales_dict.items():
                self.quant_model.weight_scales_dict[k] = v / maxval.type(v.dtype)
        if self.quant_model.quant_algo_dict["a_quant_algo"] == "fp8":
            for name, sub_layer in self.quant_layers_dict.items():
                if sub_layer in self.observer_dict:
                    if name in self.quant_model.act_scales_dict.keys():
                        act_dtype = self.quant_model.act_scales_dict[name].dtype
                        if "Search" in str(self.observer_dict[sub_layer]):
                            tmp_maxval = get_fp_search_maxval(
                                self.observer_dict[sub_layer].sampled_input
                            )
                            self.quant_model.act_scales_dict[name] = (
                                self.quant_model.act_scales_dict[name] / tmp_maxval.type(act_dtype)
                            )
                        else:
                            self.quant_model.act_scales_dict[name] = (
                                self.quant_model.act_scales_dict[name] / maxval.type(act_dtype)
                            )
        if self.quant_model.quant_algo_dict["c_quant_algo"] == "fp8":
            # Process KV cache scales from attention-level observers
            if hasattr(self.quant_model, "get_kvcache_scales"):
                kv_scales = self.quant_model.get_kvcache_scales()
                for k, v in kv_scales.items():
                    self.quant_model.kv_cache_scales_dict[k] = v / maxval.type(v.dtype)
