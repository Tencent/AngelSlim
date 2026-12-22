# SPDX-License-Identifier: Apache-2.0
from .base import Adapter


class HY4(Adapter):
    family = "hy4"
    prefixes = ("hy4", "hyv4", "hunyuanv4")
    protect_first = True
    require_experts = True
    allowed_formats = ("fp8_block", "mxfp8")
    fallback_format = "mxfp8"
    fallback_cap = 0.10
    supports_images = True

    def default_template(self):
        return "configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml"

    def prepare(self, cfg, index):
        super().prepare(cfg, index)
        comp = cfg["compression"]
        if comp["name"] != "PTQWeightOnly" or comp["quantization"]["name"] != "mixed":
            raise ValueError("HY4 search requires a PTQWeightOnly mixed template")
        groups = comp["quantization"]["config_groups"]
        for kind in ("mtp", "dfly"):
            if not any(k.startswith(f"model.{kind}_layers.") for k in index):
                for name in list(groups):
                    if name.startswith(kind + "_"):
                        del groups[name]
        # The bundled draft groups use RTN and do not need a separate statistics pass.
        if not any(name.startswith("mtp_") for name in groups):
            comp.setdefault("calibrate", {}).setdefault("args", {})["enable_mtp"] = False

    @staticmethod
    def prepare_text_only(cfg):
        """Specialize only the bundled template; never drop an explicit draft request."""
        comp = cfg["compression"]
        quant = comp["quantization"]
        groups = quant["config_groups"]
        for name in list(groups):
            if name.startswith(("mtp_", "dfly_")):
                del groups[name]
        quant["ignore_layers"].extend([r"re:^model\.mtp_layers\.", r"re:^model\.dfly_layers\."])
        comp["calibrate"]["args"]["enable_mtp"] = False
