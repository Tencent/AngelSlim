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
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import List, Optional, Union

from ....utils.config_parser import default_run_dirs

__all__ = [
    "ConvertSpec",
    "fp8_blockwise_spec",
    "spec_from_config",
    "convert_checkpoint",
    "run_calibration",
]


@dataclass
class ConvertSpec:
    model_path: str
    save_path: str
    config_groups: dict
    model_name: str = ""  # YAML model.name; selects the legacy fp8_blockwise suffix table
    ignore: List[str] = field(default_factory=list)
    algorithm: Union[str, List[str]] = "rtn"
    gptq: dict = field(default_factory=dict)
    save_name: str = "compressed-tensors"  # a key of export.SAVE_FORMATS
    split_experts: bool = True
    hessian_dir: Optional[str] = None
    stats_dir: Optional[str] = None
    mtp_file: Optional[str] = None
    num_workers: int = 8
    skip_unquantized_source: bool = False  # FP8 source: keep its BF16 modules unquantized
    smooth_plan: Optional[str] = None
    smooth_modules: Optional[Union[str, List[str]]] = None
    r1_block_size: int = 128
    disable_mtp: bool = False

    @property
    def legacy(self):
        from .export import get_save_format

        return get_save_format(self.save_name).legacy


def smooth_options(quant, options=None, model_name=""):
    """Local transforms share the existing offline Smooth collector and plan."""
    from .convert import build_groups

    groups = (
        build_groups(quant.get("config_groups"), quant.get("algorithm", "rtn"), quant.get("gptq"))
        if quant.get("name") == "mixed"
        else []
    )
    chained = any(g.needs_plan for g in groups)
    options = dict(options or {})
    if chained and options.get("enabled") is False:
        raise ValueError("algorithm requires a transform plan but smooth.enabled is false")
    if not options.get("enabled", chained):
        return None
    from ...transform.smooth.struct import resolve_model_name

    options["model_name"] = resolve_model_name(model_name, profile=options.pop("profile", None))
    if chained:
        options.update(
            config_groups=quant["config_groups"],
            algorithm=quant.get("algorithm", "rtn"),
            gptq=quant.get("gptq"),
            ignore=quant.get("ignore_layers", []),
        )
    return options


def smoothing_options(config):
    calib = config.compression_config.calibrate
    quant = config.compression_config.quantization
    return smooth_options(
        vars(quant) if quant else {},
        (calib.args or {}).get("smooth") if calib else None,
        config.model_config.name,
    )


def hessian_modules(spec, *, include_act_stats=False):
    """Collect GPTQ targets and, if sharing hooks, RTN targets that need input scales."""
    from ..modules.gptq.hessian_store import _FUSED
    from .convert import Layout, Router, build_groups, ckpt_keys, module_name

    router = Router(build_groups(spec.config_groups, spec.algorithm, spec.gptq), spec.ignore)
    layout, names = Layout(spec.model_path), set()
    for key in ckpt_keys(spec.model_path):
        name = module_name(key)
        group = router.route(name)
        if group is None or not (
            group.algorithm == "gptq" or (include_act_stats and group.fmt.needs_act_stats)
        ):
            continue
        runtime = layout.runtime_name(name)
        parent, _, leaf = runtime.rpartition(".")
        for candidate in {runtime, parent + "." + _FUSED.get(leaf, leaf)}:
            candidate = re.sub(r"\.experts\.\d+\.", ".experts.", candidate)
            names.add(re.escape(candidate))
            if ".mtp_layers." in name:
                names.add(
                    re.escape(re.sub(r"^(model\.layers\.\d+\.)", r"\1mtp_block.", candidate))
                )
    return r"^(?:language_model\.)?(?:" + "|".join(sorted(names)) + r")$" if names else r"(?!)"


def run_smoothing(config, config_path, *, model_check=None):
    options = smoothing_options(config)
    if not options:
        return
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([repo, os.environ.get("PYTHONPATH", "")])}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "angelslim.compressor.transform.smooth.vllm.collect",
            "--model-name",
            options["model_name"],
            "-c",
            config_path,
            "--model-path",
            config.model_config.model_path,
            "--output-dir",
            config.global_config.save_path,
            *(["--model-check", model_check] if model_check else []),
        ],
        check=True,
        env=env,
    )


def fp8_blockwise_spec(model_path, save_path, block_size=(128, 128), num_workers=8, ignore=(),
                       model_name=""):  # fmt: skip
    from .export import fp8_blockwise_targets

    group = {"format": "fp8_block", "block_size": list(block_size),
             "targets": fp8_blockwise_targets(model_name)}  # fmt: skip
    return ConvertSpec(
        model_path=model_path,
        save_path=save_path,
        model_name=model_name,
        config_groups={"fp8_blockwise": group},
        ignore=list(ignore),
        save_name="fp8_blockwise",
        # Qwen3.5 stores experts batched and the official FP8 layout splits them per expert.
        split_experts=model_name.lower() == "qwen3_5",
        num_workers=num_workers,
    )


def needs_hessian(quant):
    """True when any group resolves to GPTQ. ``hessian_dir`` also selects the calibration
    entry point, so an RTN run must not get one."""
    if quant is None or quant.name != "mixed":
        return False
    from .convert import build_groups

    groups = build_groups(quant.config_groups, quant.algorithm, dict(quant.gptq or {}))
    return any(g.algorithm == "gptq" for g in groups)


def needs_moe_stats(config_groups):
    """Only schemes consuming expert input scales require MoE statistics."""
    from .formats import FORMATS

    return any(FORMATS[g["format"]].needs_act_stats for g in config_groups.values())


def spec_from_config(config):
    quant = config.compression_config.quantization
    calib = config.compression_config.calibrate
    model_path = config.model_config.model_path
    # save_path is the run root; weights go to out/, calibration dirs default beside them.
    dirs = default_run_dirs(config.global_config.save_path)
    save_path = dirs["save_path"]
    if quant.name == "fp8_blockwise":
        qm = quant.quant_method if isinstance(quant.quant_method, dict) else {}
        return fp8_blockwise_spec(
            model_path, save_path, tuple(qm.get("block_size", [128, 128])),
            int(qm.get("num_workers", 8)), quant.ignore_layers, config.model_config.name,
        )  # fmt: skip
    from .convert import build_groups
    from .export import get_save_format

    save = get_save_format(quant.save_name)
    groups = build_groups(quant.config_groups, quant.algorithm, quant.gptq, save.legacy)
    save.check(groups)
    smooth = smoothing_options(config)
    args = (calib.args or {}) if calib else {}
    r1 = args.get("r1_rot", {})
    if not isinstance(r1, dict) or r1.keys() - {"block_size", "disable_mtp"}:
        raise ValueError("calibrate.args.r1_rot accepts block_size and disable_mtp")
    if any(g.transform == "r1_rot" for g in groups):
        if smooth:
            raise ValueError("r1_rot cannot be combined with an offline transform plan")
    elif r1:
        raise ValueError("r1_rot options require a group with algorithm [r1_rot, rtn/gptq]")
    disable_mtp = r1.get("disable_mtp", False)
    if type(disable_mtp) is not bool or (
        disable_mtp and (args.get("enable_mtp") or quant.mtp_file)
    ):
        raise ValueError("disable_mtp must be a boolean and cannot override explicit MTP inputs")
    spec = ConvertSpec(
        model_path=model_path,
        save_path=save_path,
        model_name=config.model_config.name,
        config_groups=quant.config_groups,
        ignore=list(quant.ignore_layers),
        algorithm=quant.algorithm,
        gptq=dict(quant.gptq or {}),
        save_name=quant.save_name,
        split_experts=save.split_experts,
        hessian_dir=getattr(calib, "hessian_dir", None)
        or (dirs["hessian_dir"] if needs_hessian(quant) else None),
        stats_dir=getattr(calib, "stats_dir", None) or dirs["stats_dir"],
        mtp_file=quant.mtp_file,
        num_workers=quant.num_workers,
        skip_unquantized_source=quant.skip_unquantized_source,
        smooth_plan=(
            os.path.join(config.global_config.save_path, "smooth", "plan", "smooth_plan.json")
            if smooth
            else None
        ),
        smooth_modules=smooth.get("modules") if smooth else None,
        r1_block_size=r1.get("block_size", 128),
        disable_mtp=disable_mtp,
    )
    return spec


def run_calibration(config, config_path, *, model_check=None, fit_plan=True):
    """Stage 1: one vLLM forward collecting MoE absmax, plus Hessians when GPTQ needs them.
    GPTQ runs vllm_calib.hessian_collect, RTN the lighter vllm_calib.calibrate.
    The launcher can supply a trusted ``module:function`` check, never taken from YAML."""
    calib = config.compression_config.calibrate
    if calib is None or calib.backend != "vllm":
        print("calib stage: no compression.calibrate with backend vllm, skipping")
        return
    quant = config.compression_config.quantization
    if (
        not quant
        or quant.name != "mixed"
        or needs_hessian(quant)
        or needs_moe_stats(quant.config_groups)
        or not smoothing_options(config)
    ):
        _collect_statistics(config, config_path, model_check)
    if fit_plan:
        run_smoothing(config, config_path, model_check=model_check)


def _collect_statistics(config, config_path, model_check):
    calib = config.compression_config.calibrate
    dirs = default_run_dirs(config.global_config.save_path)
    stats_dir = calib.stats_dir or dirs["stats_dir"]
    quant = config.compression_config.quantization
    hessian_dir = calib.hessian_dir or (dirs["hessian_dir"] if needs_hessian(quant) else None)
    embeds = (calib.args or {}).get("image_embeds_dir") or dirs["image_embeds_dir"]
    # Dense GPTQ needs H, but cannot produce expert statistics. Keep the
    # explicitly requested calibration-only path independent of conversion.
    collect_moe = (
        not hessian_dir
        or not quant
        or quant.name != "mixed"
        or needs_moe_stats(quant.config_groups)
    )
    outputs = [os.path.join(hessian_dir, "hessian_meta.json")] if hessian_dir else []
    if collect_moe:
        outputs.append(os.path.join(stats_dir, "moe_expert_stats.json"))
        if (calib.args or {}).get("enable_mtp"):
            outputs.append(os.path.join(stats_dir, "mtp_moe_expert_stats.json"))
    if all(os.path.isfile(p) for p in outputs):
        if hessian_dir:
            from ..vllm_calib.hessian_collect import hessian_weighting

            with open(outputs[0], encoding="utf-8") as handle:
                cached = json.load(handle).get("weighting", {})
            if cached != hessian_weighting(calib.args or {}, calib.max_num_seqs):
                raise ValueError("Hessian weighting changed; use a fresh hessian_dir")
        print(f"calib stage: reusing {', '.join(outputs)}")
        return
    if not config.dataset_config or not config.dataset_config.data_path:
        raise ValueError("calib stage needs dataset.data_path")
    module = "hessian_collect" if hessian_dir else "calibrate"
    cmd = [sys.executable, "-m", f"angelslim.compressor.quant.vllm_calib.{module}",
           "-c", config_path, "--model-path",
           (calib.args or {}).get("model_path") or config.model_config.model_path,
           "--image-embeds-dir", embeds]  # fmt: skip
    if model_check:
        cmd.extend(["--model-check", model_check])
    # Passed explicitly: the subprocess re-reads the YAML and would otherwise miss dirs
    # derived from a --save-path given on the command line.
    if hessian_dir:
        if quant and quant.name == "mixed" and not (calib.args or {}).get("modules"):
            modules = hessian_modules(spec_from_config(config), include_act_stats=collect_moe)
            cmd += ["--modules", modules]
        cmd += ["--hessian-dir", hessian_dir]
        if collect_moe:
            cmd += ["--moe-stats-out", os.path.join(stats_dir, "moe_expert_stats.json")]
            if (calib.args or {}).get("enable_mtp"):
                cmd += [
                    "--mtp-moe-stats-out",
                    os.path.join(stats_dir, "mtp_moe_expert_stats.json"),
                ]
    else:
        cmd += ["--output-dir", stats_dir]
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([repo, os.environ.get("PYTHONPATH", "")])}
    print("calib stage: " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)
    missing = [p for p in outputs if not os.path.isfile(p)]
    if missing:
        raise RuntimeError(f"calibration finished without {missing}")


def convert_checkpoint(spec, stage="all", node_rank=0, num_nodes=1, skip_existing=False):
    """``quant``: this node's shards; ``finalize``: index + config.json; ``all``: both."""
    from .export import finalize, run_node

    os.makedirs(spec.save_path, exist_ok=True)
    if stage in ("quant", "all"):
        run_node(spec, node_rank, num_nodes, skip_existing)
    if stage in ("finalize", "all"):
        if stage == "all" and num_nodes > 1:
            print("multi-node run: finalize once with --stage finalize after every node")
            return
        finalize(spec)
