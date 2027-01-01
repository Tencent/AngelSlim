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
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import yaml

from .utils import get_hf_config, get_hf_model_path

# NOTE: ``SpinConfig`` is imported lazily inside the two functions that build it
# (below), NOT at module top. A top-level ``from ..compressor... import
# SpinConfig`` makes this module pull in the ``angelslim.compressor`` package
# during its own import; ``compressor.__init__`` in turn needs
# ``angelslim.utils.print_info``, so if ``config_parser`` is the first thing that
# touches ``angelslim.utils`` (before the package is otherwise warmed) the two
# initialize in a cycle and ``print_info`` is not yet bound. Deferring the import
# to call time breaks that cycle with no behavioral change (SpinConfig is only
# used inside these functions, never at module load).


class CompressionMethod(str, Enum):
    """Enumeration of supported compression methods."""

    CACHE = "Cache"
    PTQ = "PTQ"
    QAT = "QAT"
    QAD = "QAD"
    MCORE_QAD = "MCoreQAD"
    DISTILL = "Distill"
    SPARSITY = "Sparsity"
    SPECULATIVE_DECODING = "speculative_decoding"
    PTQ_WEIGHT_ONLY = "PTQWeightOnly"


class QuantizationMethod(str, Enum):
    """Enumeration of supported quantization methods."""

    FP8_STATIC = "fp8_static"
    FP8_DYNAMIC = "fp8_dynamic"
    FP8_LEPTO = "fp8_lepto"
    FP8_BLOCKWISE = "fp8_blockwise"
    DAQ = "daq"
    INT4_AWQ = "int4_awq"
    INT4_GPTQ = "int4_gptq"
    INT8_DYNAMIC = "int8_dynamic"
    W4A8_FP8 = "w4a8_fp8"
    INT4_GPTAQ = "int4_gptaq"
    NVFP4 = "nvfp4"
    NVFP4_WEIGHT_ONLY = "nvfp4_weight_only"
    NVFP4_GPTQ = "nvfp4_gptq"
    NVFP4_GPTAQ = "nvfp4_gptaq"
    W4A8_INT8 = "w4a8i8"
    MIXED = "mixed"


@dataclass
class TransformConfig:
    """
    Configuration for transform in LLM compression.

    Attributes:
        name: Transform method name, e.g. "SpinQuant"
        spin_config: SpinQuant-specific options
        output_log: Whether to write a transform log file alongside the saved model
    """

    name: str
    spin_config: Optional[Dict[str, Any]] = field(default_factory=dict)
    output_log: bool = field(default=False)


@dataclass
class GlobalConfig:
    """
    Global configuration for LLM compression.
    Attributes:
        save_path: Directory to save compressed models
        max_seq_length: Maximum sequence length for calibration data
        hidden_size: Hidden size of the model
        model_arch_type: Model architecture type
        deploy_backend: Backend for deployment (e.g., "vllm", "huggingface")
    """

    save_path: str = field(default="./output")
    # Shared max_seq_length configuration
    max_seq_length: int = field(default=2048)
    hidden_size: int = field(default=4096)
    model_arch_type: str = field(default=None)
    absolute_model_path: str = field(default=None)
    # The real checkpoint dir at load time. InferEngine.from_pretrained
    # sets this so the sparse pattern_path resolver can anchor relative paths to
    # <checkpoint>/sparse_patterns/ (Engine.save sanitizes model_path in the
    # serialized JSON). Declared as a real field rather than a dynamically-set
    # attribute so it survives if GlobalConfig ever gains slots/frozen/strict
    # serialization.
    model_path: str = field(default=None)
    # Directory containing the parsed YAML config. Set by SlimConfigParser.parse
    # so a relative sparse ``pattern_path`` in the YAML resolves against the
    # config file's own location (not the process CWD) — the natural UX when a
    # user runs ``tools/run.py -c /elsewhere/foo.yaml`` from a different dir.
    config_dir: str = field(default=None)
    deploy_backend: str = field(default="vllm")

    def update(self, model_path: str = None, max_seq_length: int = None):
        """
        Update global configuration with model and dataset properties.

        Args:
            model_path: Path to the model for extracting hidden size and architecture
            max_seq_length: Maximum sequence length for the model

        Returns:
            Updated GlobalConfig object
        """
        if model_path:
            self.set_model_hidden_size(model_path)
            self.set_model_arch_type(model_path)
            self.absolute_model_path = get_hf_model_path(model_path)
        if max_seq_length:
            self.set_max_seq_length(max_seq_length)

    def set_max_seq_length(self, value: int):
        self.max_seq_length = value

    def get_max_seq_length(self) -> int:
        return self.max_seq_length

    def set_model_hidden_size(self, model_path) -> int:
        json_data = get_hf_config(model_path)
        try:
            if json_data["model_type"] in ["qwen3_vl", "qwen3_vl_moe"]:
                self.hidden_size = json_data["text_config"]["hidden_size"]
            elif (
                json_data["architectures"][0]
                if isinstance(json_data["architectures"], list)
                else json_data["architectures"]
            ) == "Qwen3OmniMoeForConditionalGeneration":
                self.hidden_size = json_data["thinker_config"]["text_config"]["hidden_size"]
            else:
                self.hidden_size = json_data["hidden_size"]
        except KeyError:
            print(
                "Warning: Failed to set model hidden size from config.json. "
                f"Using default hidden size {self.hidden_size}."
            )

    def set_model_arch_type(self, model_path) -> str:
        json_data = get_hf_config(model_path)
        self.model_arch_type = json_data["model_type"]


@dataclass
class ModelConfig:
    """
    Configuration for the LLM model to be compressed.

    Attributes:
        name: Model name (e.g., "Qwen3-8B")
        model_path: Path to model weights/directory
        trust_remote_code: Trust remote code for HuggingFace
        torch_dtype: PyTorch dtype for loading (e.g., "bfloat16")
        device_map: Strategy for device placement (e.g., "auto", "cpu", "cuda")
        low_cpu_mem_usage: Use low memory loading for large models
        use_cache: Whether to use cache during model loading
        cache_dir: Directory for caching model files
        use_audio_in_video: Whether to add audio track to a video file
        attn_implementation: The attention implementation to use in the model
    """

    name: str
    model_path: str
    trust_remote_code: bool = field(default=True)
    torch_dtype: str = field(default="auto")
    device_map: str = field(default="auto")
    low_cpu_mem_usage: bool = field(default=True)
    use_cache: bool = field(default=False)
    cache_dir: Optional[str] = field(default=None)
    use_audio_in_video: bool = field(default=False)
    attn_implementation: str = field(default="default")
    enable_expert_parallel: bool = field(default=False)


@dataclass
class DatasetConfig:
    """
    Configuration for LLM dataset used in compression.

    Attributes:
        name: Dataset identifier (e.g., "wikitext")
        data_path: Directory path to dataset files
        max_length: Context length for processing
        max_samples: Maximum samples for calibration
        batch_size: Batch size for processing
        shuffle: whether to shuffle dataset
    """

    name: str
    data_path: str
    max_seq_length: int = field(default=2048)
    num_samples: int = field(default=256)
    batch_size: int = field(default=1)
    shuffle: bool = field(default=False)
    inference_settings: Optional[Dict[str, Any]] = field(default=None)
    is_sft_data: bool = field(default=False)


@dataclass
class QuantizationConfig:
    """
    Quantization-specific configurations for LLMs.

    Attributes:
        name: Quantization method (e.g., "awq", "gptq")
        bits: Quantization bit-width (4/8)
        group_size: Group size for grouped quantization
        quant_method: Algorithm used for quantization
        modules_to_quantize: List of module types to quantize
        ignore_layers: List of layer names to skip
        quant_talker: Whether to quantize Qwen3-Omni talker LLM module
    """

    name: str = field(default="fp8_dynamic")
    save_name: str = field(default="compressed-tensors")
    bits: int = field(default=8)
    quant_method: Dict[str, Any] = field(
        default_factory=lambda: {
            "weight": "per-tensor",
            "activation": "per-tensor",
            "group_size": -1,
        }
    )
    quant_helpers: List[str] = field(default_factory=list)
    smooth_alpha: float = field(default=0.5)
    low_memory: bool = field(default=False)
    cpu_convert: bool = field(default=False)
    modules_to_quantize: List[str] = field(default_factory=list)
    zero_point: bool = field(default=True)
    mse_range: bool = field(default=False)
    ignore_layers: List[str] = field(default_factory=list)
    quant_analyse: bool = field(default=False)
    error_report_path: Optional[str] = field(default=None)
    quant_vit: bool = field(default=False)
    quant_talker: bool = field(default=False)
    # DAQ-specific fields
    base_model_path: Optional[str] = field(default=None)
    base_is_fp8: bool = field(default=False)
    metric: str = field(default="sign")
    quantization_method: str = field(default="blockwise")
    scale_search: Optional[Dict[str, Any]] = field(default=None)
    num_workers: int = field(default=8)
    gpus: Optional[str] = field(default=None)
    # mixed (PTQWeightOnly): {group: {format, targets, algorithm, alpha_list, gptq, ...}}
    config_groups: Dict[str, Any] = field(default_factory=dict)
    algorithm: Union[str, List[str]] = field(default="rtn")
    gptq: Dict[str, Any] = field(default_factory=dict)
    mtp_file: Optional[str] = field(default=None)
    skip_unquantized_source: bool = field(default=False)


@dataclass
class CacheConfig:
    """
    Configuration for caching in LLM compression.

    Attributes:
        name: Cache method (e.g., "DeepCache")
        no_cache_steps: List of steps where caching is disabled
    """

    name: str = field(default="DeepCache")
    use_cache_helper: bool = field(default=False)
    no_cache_steps: List[int] = field(default_factory=list)
    no_cache_block_id: Dict[str, List[int]] = field(
        default_factory=lambda: {
            "single": [],
            "multi": [],
        }
    )
    cnt: int = field(default=0)
    num_steps: int = field(default=50)
    rel_l1_thresh: float = field(default=0.6)  # Threshold for relative L1 distance
    # Accumulated distance for caching decisions
    accumulated_rel_l1_distance: float = field(default=0.0)


@dataclass
class QATTrainingConfig:
    """
    QAT (Quantization-Aware Training) configuration.
    """

    training_mode: str = field(default="end2end")
    dist_mode: str = field(default="hf")
    block_wise_config: Dict[str, Any] = field(default_factory=dict)
    save_format: Optional[str] = None
    plugin_config: Dict[str, Any] = field(default_factory=dict)
    hf_cache_dir: Optional[str] = None
    hf_dataset: Optional[str] = None
    do_train: bool = field(default=True)
    resume_ckpt_dir: Optional[str] = None
    # Optional warm-start directory (a previous ``save_fmt="real"`` output).
    # When set, scales / zero_points / kv-cache scales are loaded from this
    # directory into the freshly-created ``QuantLinear`` quantizers; base
    # ``Linear`` weights still come from ``model.model_path``. Required when
    # DeepSpeed ZeRO-3 is enabled (no calibration is possible on shards).
    from_ptq_ckpt: Optional[str] = None
    loss_type: str = field(default="origin")
    loss_topk: Optional[int] = None
    kd_temperature: float = field(default=1.0)
    kd_alpha: float = field(default=0.5)
    # ---- new loss-weight controls (compose LM + KD loss) ----
    # lm_loss_weight: weight on the HF CausalLM CE loss (labels must be set).
    # kd_loss_weight: weight on the chosen distillation loss (kl / rkl / mse
    #   / kl_top_K / r_kl_top_K / cakld / jsd ...). Only loss components
    #   with a strictly-positive weight are computed AND logged.
    lm_loss_weight: float = field(default=1.0)
    kd_loss_weight: float = field(default=0.0)
    hf_args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DistillTrainingConfig:
    """
    Knowledge distillation training configuration.
    """

    teacher_model_path: str = field(default="")
    teacher_torch_dtype: str = field(default="auto")
    teacher_device_map: Optional[Union[str, Dict[str, Any]]] = field(default=None)
    teacher_trust_remote_code: bool = field(default=True)
    teacher_low_cpu_mem_usage: bool = field(default=True)
    teacher_use_cache: bool = field(default=False)
    teacher_cache_dir: Optional[str] = field(default=None)
    student_type: str = field(default="fp")
    trainable_parameters: str = field(default="all")
    save_format: Optional[str] = None
    plugin_config: Dict[str, Any] = field(default_factory=dict)
    hf_cache_dir: Optional[str] = None
    hf_dataset: Optional[str] = None
    do_train: bool = field(default=True)
    resume_ckpt_dir: Optional[str] = None
    from_ptq_ckpt: Optional[str] = None
    loss_type: str = field(default="kd")
    loss_topk: Optional[int] = None
    kd_temperature: float = field(default=1.0)
    lm_loss_weight: float = field(default=1.0)
    kd_loss_weight: float = field(default=1.0)
    hf_args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QADTrainingConfig(DistillTrainingConfig):
    """
    Quantization-aware distillation configuration.
    """

    student_type: str = field(default="quantized")
    trainable_parameters: str = field(default="quant")


MCORE_QAD_FORMATS = ("nvfp4", "nvfp4a16", "w4a16", "w8a8", "fp8", "w4afp8")


@dataclass
class MCoreQADParallelConfig:
    """Megatron-Core parallel layout for the isolated MCoreQAD backend."""

    tensor_parallel: int = field(default=1)
    pipeline_parallel: int = field(default=1)
    expert_parallel: int = field(default=1)
    context_parallel: int = field(default=1)
    sequence_parallel: bool = field(default=False)

    def __post_init__(self):
        dimensions = {
            "tensor_parallel": self.tensor_parallel,
            "pipeline_parallel": self.pipeline_parallel,
            "expert_parallel": self.expert_parallel,
            "context_parallel": self.context_parallel,
        }
        for name, value in dimensions.items():
            if value < 1:
                raise ValueError(f"MCoreQAD {name} must be at least 1, got {value}.")
        if self.pipeline_parallel != 1:
            raise ValueError("MCoreQAD currently requires pipeline_parallel=1.")
        if self.sequence_parallel and self.tensor_parallel == 1:
            raise ValueError("MCoreQAD sequence_parallel requires tensor_parallel greater than 1.")
        if self.tensor_parallel > 1 and not self.sequence_parallel:
            raise ValueError(
                "MCoreQAD MoE training requires sequence_parallel when "
                "tensor_parallel is greater than 1."
            )


@dataclass
class MCoreQADOptimConfig:
    """Scale-only optimizer settings for MCoreQAD."""

    lr: float = field(default=2e-4)
    weight_decay: float = field(default=0.0)
    betas: tuple = field(default=(0.9, 0.95))
    grad_clip: float = field(default=1.0)

    def __post_init__(self):
        self.betas = tuple(self.betas)
        if self.lr <= 0:
            raise ValueError("MCoreQAD optim.lr must be greater than 0.")
        if len(self.betas) != 2:
            raise ValueError("MCoreQAD optim.betas must contain exactly two values.")
        if self.grad_clip <= 0:
            raise ValueError("MCoreQAD optim.grad_clip must be greater than 0.")


@dataclass
class MCoreQADTrainingConfig:
    """Configuration for the isolated Megatron-Core scale-only QAT/QAD backend."""

    checkpoint_path: str
    checkpoint_conversion_cpu: bool = field(default=False)
    format: str = field(default="nvfp4")
    init_scales_path: Optional[str] = field(default=None)
    lm_weight: float = field(default=1.0)
    distill_weight: float = field(default=0.0)
    distill_type: str = field(default="kl")
    distill_temperature: float = field(default=1.0)
    distill_topk: int = field(default=0)
    experts_only: bool = field(default=False)
    seq_len: int = field(default=256)
    micro_batch_size: int = field(default=1)
    train_iters: int = field(default=100)
    recompute: bool = field(default=True)
    save_every: int = field(default=0)
    parallel: MCoreQADParallelConfig = field(default_factory=MCoreQADParallelConfig)
    optim: MCoreQADOptimConfig = field(default_factory=MCoreQADOptimConfig)

    def __post_init__(self):
        if isinstance(self.parallel, dict):
            self.parallel = MCoreQADParallelConfig(**self.parallel)
        if isinstance(self.optim, dict):
            self.optim = MCoreQADOptimConfig(**self.optim)
        if not self.checkpoint_path:
            raise ValueError("MCoreQAD checkpoint_path must be provided.")
        if self.format not in MCORE_QAD_FORMATS:
            raise ValueError(
                f"Unsupported MCoreQAD format: {self.format}. "
                f"Supported: {list(MCORE_QAD_FORMATS)}"
            )
        if self.distill_type not in ("kl", "rkl", "cakld"):
            raise ValueError("MCoreQAD distill_type must be one of: kl, rkl, cakld.")
        if self.lm_weight < 0 or self.distill_weight < 0:
            raise ValueError("MCoreQAD loss weights must be non-negative.")
        if self.lm_weight == 0 and self.distill_weight == 0:
            raise ValueError("At least one MCoreQAD loss weight must be greater than 0.")
        if self.distill_temperature <= 0:
            raise ValueError("MCoreQAD distill_temperature must be greater than 0.")
        if self.distill_topk < 0:
            raise ValueError("MCoreQAD distill_topk must be non-negative.")
        if self.distill_topk and self.parallel.tensor_parallel > 1:
            raise ValueError("MCoreQAD distill_topk currently requires tensor_parallel=1.")
        if self.seq_len < 1 or self.micro_batch_size < 1 or self.train_iters < 1:
            raise ValueError(
                "MCoreQAD seq_len, micro_batch_size, and train_iters must be at least 1."
            )
        if (
            self.parallel.context_parallel > 1
            and self.seq_len % (2 * self.parallel.context_parallel) != 0
        ):
            raise ValueError("MCoreQAD seq_len must be divisible by 2 * context_parallel.")
        if self.save_every < 0:
            raise ValueError("MCoreQAD save_every must be non-negative.")


@dataclass
class SparsityConfig:
    """Configuration for sparse-attention compression.

    Attributes:
        name: Sparse algorithm name (e.g. "stem", "minference", "a_shape",
            "tri_shape", "xattention", "flexprefill", "flashprefill").
        attn_kwargs: Algorithm-specific keyword arguments (backend, block_size,
            layer_keep_ratios, pattern_path, ...).
        allow_pseudo_sparse: Opt into the slow pseudo-sparse fallback when the
            real kernel is missing. Default False => hard-fail.
        benchmark: Optional eager/fa2/sparse latency-benchmark settings.
    """

    name: str
    attn_kwargs: Dict[str, Any] = field(default_factory=dict)
    allow_pseudo_sparse: bool = False
    benchmark: Optional[Dict[str, Any]] = None


@dataclass
class CompressionConfig:
    """
    Compression configurations container for LLM.

    Attributes:
        method: Selected compression method
        quantization: Quantization configurations
        speculative_decoding: Training settings for quantization-aware compression
    """

    name: Union[str, List[str]]
    quantization: Optional[QuantizationConfig] = None
    cache: Optional[CacheConfig] = None
    calibrate: Optional["CalibrateConfig"] = None
    QAT: Optional[QATTrainingConfig] = None
    QAD: Optional[QADTrainingConfig] = None
    MCoreQAD: Optional[MCoreQADTrainingConfig] = None
    Distill: Optional[DistillTrainingConfig] = None
    sparsity: Optional["SparsityConfig"] = None
    # speculative_decoding: Optional[SpeculativeDecodingConfig] = None

    @property
    def need_dataset(self) -> bool:
        """Check if any of the methods requires a calibration dataset."""
        if not self.name:
            return False

        for method in self.name:
            # PTQ/QAT usually need calibration dataset
            if method in ["Distill", "QAD"]:
                return True
            if method in ["PTQ", "QAT"]:
                # DAQ is data-free, no calibration dataset needed
                if self.quantization and self.quantization.name == "daq":
                    continue
                # NVFP4 weight-only is data-free
                if self.quantization and self.quantization.name == "nvfp4_weight_only":
                    continue
                # Check if specific quantization helpers need dataset
                if (
                    self.quantization
                    and self.quantization.quant_helpers
                    and "smooth" in self.quantization.quant_helpers
                ):
                    return True
                # Check if dynamic quantization (usually doesn't need dataset)
                if self.quantization and "dynamic" in self.quantization.name:
                    continue
                # Default PTQ/QAT needs dataset
                return True
        return False

    @property
    def only_inference(self) -> Union[bool, List[bool]]:
        """
        Check if each method is inference-only. Returns a single boolean
        for single method, or list of booleans for multiple methods.
        """
        if not self.name:
            return False if len(self.name) == 1 else [False]

        # For each method, check if it's Cache (only inference-only method)
        results = []
        for method in self.name:
            results.append(method == CompressionMethod.CACHE.value)

        # Return single boolean for single method, list for multiple methods
        return results

    def __post_init__(self):
        """
        Validates and normalizes the 'name' attribute after initialization.
        """
        # Convert single string to list for consistent processing
        if isinstance(self.name, str):
            self.name = [self.name]

        # Ensure name is now a list
        if not isinstance(self.name, list):
            raise TypeError(f"`name` must be a string or a list of strings, got {type(self.name)}")

        # Validate all elements in the list are strings
        for n in self.name:
            if not isinstance(n, str):
                raise TypeError(f"All elements in `name` must be strings, found {type(n)}")

        # Further validate against predefined enumeration
        try:
            for n in self.name:
                _ = CompressionMethod(n)  # Attempt to convert string to enum
        except ValueError as e:
            raise ValueError(f"Unsupported compression method in 'name': {e}")


def default_run_dirs(save_path):
    """``global.save_path`` is the run root: weights in ``out/``, calibration products beside
    them. Callers take the YAML value when set and fall back to these."""
    return {
        "save_path": os.path.join(save_path, "out"),
        "stats_dir": os.path.join(save_path, "stats"),
        "hessian_dir": os.path.join(save_path, "hessian"),
        "image_embeds_dir": os.path.join(save_path, "image_embeds"),
    }


@dataclass
class CalibrateConfig:
    """Configuration for vLLM-based calibration.

    Attributes:
        backend: Calibration backend ('hf' or 'vllm')
        tp_size: Tensor parallel size for vLLM
        max_num_seqs: Maximum number of sequences per batch for vLLM
        distributed_executor_backend: Distributed executor backend ('ray' or 'mp')
        skip_weight_loading: Use dummy weights for fast debug mode
        verbose: Enable verbose output for debugging
        stats_dir: MoE absmax output (moe_expert_stats.json, mtp_moe_expert_stats.json)
        hessian_dir: Hessian output of vllm_calib.hessian_collect
        args: Extra vllm_calib.hessian_collect options, keyed by argparse dest
    """

    backend: str = field(default="hf")
    tp_size: int = field(default=1)
    max_num_seqs: int = field(default=128)
    distributed_executor_backend: str = field(default="ray")
    skip_weight_loading: bool = field(default=False)
    verbose: bool = field(default=False)
    stats_dir: Optional[str] = field(default=None)
    hessian_dir: Optional[str] = field(default=None)
    args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class InferenceConfig:
    """Configuration for inference parameters.
    Attributes:
        height: Height of the generated image
        width: Width of the generated image
        guidance_scale: Guidance scale for inference
        num_inference_steps: Number of inference steps
        max_sequence_length: Maximum sequence length for the model
        seed: Random seed for reproducibility
        max_new_tokens: (LLM) max tokens to generate
        do_sample: (LLM) sample vs greedy decode
        temperature: (LLM) sampling temperature
        top_p: (LLM) nucleus sampling cutoff
        top_k: (LLM) top-k sampling cutoff
    """

    height: Optional[int]
    width: Optional[int]
    guidance_scale: Optional[float]
    num_inference_steps: Optional[int]
    max_sequence_length: Optional[float]
    seed: Optional[int]
    # LLM text-generation knobs. Defaulted to None so existing diffusion infer
    # YAMLs (which omit them) still construct, while an LLM infer YAML can now
    # actually set them — previously they were absent from the schema, so
    # config-driven LLM inference could not control generation at all (the
    # engine's _NON_GENERATE_KEYS filter passes these through to generate()).
    max_new_tokens: Optional[int] = None
    do_sample: Optional[bool] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None


@dataclass
class FullConfig:
    """
    Top-level configuration container for LLM compression.

    Attributes:
    model_config: Model configuration parameters
    compression_config: Compression configuration parameters
    dataset_config: Dataset configuration parameters
    global_config: Global configuration parameters
    infer_config: Inference configuration parameters
    transform_config: Transform configuration parameters (e.g. SpinQuant)
    """

    model_config: ModelConfig
    compression_config: Optional[CompressionConfig] = field(default=None)
    dataset_config: Optional[DatasetConfig] = field(default=None)
    global_config: Optional[GlobalConfig] = field(default=None)
    infer_config: Optional[InferenceConfig] = field(default=None)
    transform_config: Optional[TransformConfig] = field(default=None)


class SlimConfigParser:
    """
    Parser for LLM compression YAML configurations.

    Methods:
        parse: Load and validate configuration from YAML
    """

    def __init__(self):
        # Supported compression methods
        self.supported_methods = [method.value for method in CompressionMethod]
        # Supported quantization methods
        self.supported_quant_methods = [method.value for method in QuantizationMethod]
        # Supported speculative decoding methods
        self.supported_speculative_decoding_methods = ["EAGLE", "EAGLE2", "EAGLE3"]

    def parse(self, yaml_path: str) -> FullConfig:
        """
        Load and parse YAML configuration file for LLM compression.

        Args:
            yaml_path: Path to YAML configuration file

        Returns:
            Fully populated FullConfig object

        Raises:
            ValueError: On invalid configuration or unsupported methods
        """
        try:
            with open(yaml_path, "r") as f:
                config_dict = yaml.safe_load(f)
        except FileNotFoundError:
            print(f"Warning: Config file '{yaml_path}' not found. Using defaults.")
            return self.get_default_config()

        return self._get_configs(
            config_dict, config_dir=os.path.dirname(os.path.abspath(yaml_path))
        )

    def _get_configs(self, config_dict: dict, config_dir: str = None) -> FullConfig:
        # Parse base configurations
        model_dict = config_dict.get("model", {})
        if not model_dict:
            raise ValueError("Missing 'model' section in configuration")
        # Initialize model config
        model_conf = ModelConfig(**model_dict)

        dataset_conf = None
        if "dataset" in config_dict:
            dataset_dict = config_dict["dataset"]
            dataset_conf = DatasetConfig(**dataset_dict)

        # Get compression section
        compression_dict = config_dict.get("compression", {})
        if compression_dict:

            # Validate compression method
            compress_name = compression_dict.get("name")
            # Convert single method to list for consistent processing
            if isinstance(compress_name, str):
                compress_names = [compress_name]
            elif isinstance(compress_name, list):
                compress_names = compress_name
            else:
                raise TypeError(
                    f"Compress method must be a str or list[str], got {type(compress_name)}"
                )
            for name in compress_names:
                if name not in self.supported_methods:
                    raise ValueError(
                        f"Unsupported compression method: {name}. "
                        f"Supported methods: {self.supported_methods}"
                    )
            if CompressionMethod.MCORE_QAD.value in compress_names and len(compress_names) != 1:
                raise ValueError(
                    "MCoreQAD uses an independent model lifecycle and cannot be combined "
                    "with other compression methods in the same run."
                )

            # Initialize compression config
            compression_conf = CompressionConfig(name=compress_names)
            mcore_qad_dict = compression_dict.get("MCoreQAD", None)
            if CompressionMethod.MCORE_QAD.value in compress_names:
                if not mcore_qad_dict:
                    raise ValueError(
                        "MCoreQAD compression requires a 'compression.MCoreQAD' section."
                    )
                compression_conf.MCoreQAD = MCoreQADTrainingConfig(**mcore_qad_dict)
            qad_dict = compression_dict.get("QAD", None)
            if CompressionMethod.QAD.value in compress_names:
                if not qad_dict:
                    raise ValueError("QAD compression requires a 'compression.QAD' section.")
                compression_conf.QAD = QADTrainingConfig(**qad_dict)

            distill_dict = compression_dict.get("Distill", None)
            if CompressionMethod.DISTILL.value in compress_names:
                if not distill_dict:
                    raise ValueError(
                        "Distill compression requires a 'compression.Distill' section."
                    )
                compression_conf.Distill = DistillTrainingConfig(**distill_dict)

            # Parse the sparse-attention sub-config.
            sparsity_dict = compression_dict.get("sparsity", None)
            if CompressionMethod.SPARSITY.value in compress_names:
                if not sparsity_dict:
                    raise ValueError(
                        "Sparsity compression requires a 'compression.sparsity' section."
                    )
                compression_conf.sparsity = SparsityConfig(**sparsity_dict)

                # Scope decision (2026/06): sparse attention is a
                # standalone transform — it does NOT combine with
                # quantization. Reject a pipeline that lists Sparsity alongside
                # any quantization method, at parse time, with an actionable
                # message (the runtime patcher enforces the same policy on an
                # already-quantized model via _guard_quantization_collision).
                #
                # The quant-method set is DERIVED from CompressionMethod so a
                # new method (e.g. PTQWeightOnly, which the old hard-coded
                # {PTQ,QAT,QAD} set missed) is covered automatically. Sparse is
                # standalone, so we refuse it in ANY multi-method pipeline — not
                # only with quantizers — which also forecloses Sparsity+Distill
                # and is robust to future enum additions.
                _non_quant = {
                    CompressionMethod.SPARSITY.value,
                    CompressionMethod.CACHE.value,
                    CompressionMethod.SPECULATIVE_DECODING.value,
                }
                _quant_methods = (
                    {m.value for m in CompressionMethod}
                    - _non_quant
                    - {CompressionMethod.DISTILL.value}
                )
                _also_quant = _quant_methods.intersection(compress_names)
                _others = [n for n in compress_names if n != CompressionMethod.SPARSITY.value]
                if _also_quant:
                    raise ValueError(
                        "Sparsity cannot be combined with quantization "
                        f"({sorted(_also_quant)}) in the same compression "
                        "pipeline. In the current stage sparse attention is a "
                        "standalone transform: run Sparsity in its own config "
                        "(compression.name: Sparsity), separate from any "
                        "PTQ/PTQWeightOnly/QAT/QAD quantization run."
                    )
                if _others:
                    raise ValueError(
                        "Sparsity is a standalone transform and cannot be "
                        f"combined with other compression methods ({sorted(_others)}) "
                        "in the same pipeline. Use compression.name: Sparsity on "
                        "its own."
                    )

            # Parse method-specific configurations for each specified method
            for method_name in compress_names:
                requires_quantization = method_name in ["PTQ", "QAT", "QAD"]
                if requires_quantization:
                    # Validate quantization type
                    quant_dict = compression_dict.get("quantization", {})
                    quant_method = quant_dict.get("name")

                    # Get supported quantization methods (assuming similar enum exists)
                    if (
                        quant_method not in self.supported_quant_methods
                    ):  # Keep existing or update similarly
                        raise ValueError(
                            f"Unsupported quantization method: {quant_method}. "
                            f"Supported: {self.supported_quant_methods}"
                        )

                    # Parse quantization config (only set if not already set)
                    if compression_conf.quantization is None:
                        compression_conf.quantization = QuantizationConfig(**quant_dict)
                    # DAQ-specific validation: base_model_path is required
                    if quant_method == "daq":
                        if not compression_conf.quantization.base_model_path:
                            raise ValueError(
                                "DAQ quantization (daq) requires 'base_model_path' "
                                "to be specified in the quantization config. "
                                "This should point to the base model directory "
                                "used to compute delta weights."
                            )

                elif method_name == CompressionMethod.DISTILL.value:
                    pass
                elif method_name == CompressionMethod.MCORE_QAD.value:
                    pass
                elif method_name == CompressionMethod.SPARSITY.value:
                    # sparsity sub-config already parsed above.
                    pass
                elif method_name == CompressionMethod.CACHE.value:
                    # Parse cache configuration (only set if not already set)
                    cache_dict = compression_dict.get("cache", {})
                    if compression_conf.cache is None:
                        compression_conf.cache = CacheConfig(**cache_dict)
                elif method_name == CompressionMethod.PTQ_WEIGHT_ONLY.value:
                    # PTQWeightOnly: weight-only quantization without model loading.
                    # Parse quantization config to know which algorithm to use.
                    quant_dict = compression_dict.get("quantization", {})
                    if quant_dict and compression_conf.quantization is None:
                        compression_conf.quantization = QuantizationConfig(**quant_dict)
                else:
                    raise ValueError(
                        f"Unsupported compression method: {method_name}. "
                        f"Supported methods: {self.supported_methods}"
                    )

            if compression_conf.need_dataset and not dataset_conf:
                raise ValueError(
                    "Compressor requires dataset, but 'dataset' section is missing in yaml."
                )

        # Global properties
        global_config = self._get_global_config(config_dict, model_conf, dataset_conf)
        # Record the config file's directory so a relative sparse pattern_path
        # anchors to the YAML location rather than the process CWD.
        if config_dir:
            global_config.config_dir = config_dir

        # Inference configuration
        inference_conf = None
        if "inference" in config_dict:
            inference_dict = config_dict["inference"]
            inference_conf = InferenceConfig(**inference_dict)

        # Calibration configuration (nested under compression)
        calibrate_dict = compression_dict.get("calibrate", None)
        if calibrate_dict:
            compression_conf.calibrate = CalibrateConfig(**calibrate_dict)

        # QAT configuration (nested under compression)
        qat_dict = compression_dict.get("QAT", None)
        if qat_dict:
            compression_conf.QAT = QATTrainingConfig(**qat_dict)

        qad_dict = compression_dict.get("QAD", None)
        if qad_dict and compression_conf.QAD is None:
            compression_conf.QAD = QADTrainingConfig(**qad_dict)

        distill_dict = compression_dict.get("Distill", None)
        if distill_dict and compression_conf.Distill is None:
            compression_conf.Distill = DistillTrainingConfig(**distill_dict)

        # Transform configuration (e.g. SpinQuant)
        transform_conf = None
        if "transform" in config_dict:
            transform_dict = config_dict["transform"]
            spin_dict = transform_dict.pop("spin_config", None)
            transform_conf = TransformConfig(**transform_dict)
            if spin_dict is not None:
                from ..compressor.transform.rotation.spin import SpinConfig

                transform_conf.spin_config = SpinConfig(**spin_dict)

        return FullConfig(
            model_config=model_conf,
            compression_config=compression_conf,
            dataset_config=dataset_conf,
            global_config=global_config,
            infer_config=inference_conf,
            transform_config=transform_conf,
        )

    def _get_global_config(self, config_dict, model_conf, dataset_conf=None) -> GlobalConfig:
        """
        Extract global configuration settings from the provided dictionary.

        Args:
            config_dict: Dictionary containing configuration parameters

        Returns:
            GlobalConfig object with populated fields
        """
        global_dict = config_dict.get("global", {})
        global_config = GlobalConfig(**global_dict)
        return global_config

    @staticmethod
    def get_default_config() -> FullConfig:
        """Return a default configuration for Qwen model"""
        model_config = ModelConfig(
            name="Qwen",
            model_path="Qwen/Qwen2.5-7B-Instruct",
            trust_remote_code=True,
        )
        # Global properties
        global_config = GlobalConfig()
        global_config.set_model_hidden_size(model_config.model_path)
        global_config.set_model_arch_type(model_config.model_path)
        return FullConfig(
            model_config=model_config,
            compression_config=CompressionConfig(
                name="PTQ",
                quantization=QuantizationConfig(
                    name="fp8_dynamic",
                    bits=8,
                    ignore_layers=["lm_head"],
                ),
            ),
            dataset_config=None,
            global_config=global_config,
            infer_config=None,
        )


def parse_json_compression_config_section(compress_config: dict) -> CompressionConfig:
    """
    Parses the compression_config field from a JSON configuration file

    Args:
        compress_config: Dictionary containing compression configuration data

    Returns:
        CompressionConfig instance initialized with the parsed data
    """
    # Extract compression method name (required field)
    names = compress_config["name"]
    if isinstance(names, str):
        comp_names = [names]
    elif isinstance(names, list):
        comp_names = names

    # Parse quantization configuration
    quant_data = compress_config.get("quantization")
    quantization = None
    # Create QuantizationConfig if quantization data exists
    if quant_data:
        quantization = QuantizationConfig(**quant_data)

    # Parse cache configuration
    cache_data = compress_config.get("cache")
    cache = None
    # Create CacheConfig if cache data exists
    if cache_data:
        cache = CacheConfig(**cache_data)

    # Parse the isolated Megatron-Core QAT/QAD configuration.
    mcore_qad_data = compress_config.get("MCoreQAD")
    mcore_qad = None
    if mcore_qad_data:
        mcore_qad = MCoreQADTrainingConfig(**mcore_qad_data)

    # Parse sparsity configuration (must survive the round-trip).
    sparsity_data = compress_config.get("sparsity")
    sparsity = SparsityConfig(**sparsity_data) if sparsity_data else None

    # Create and return the CompressionConfig instance
    return CompressionConfig(
        name=comp_names,
        quantization=quantization,
        cache=cache,
        MCoreQAD=mcore_qad,
        sparsity=sparsity,
    )


def _require_json_section(config_data: dict, section_name: str) -> Any:
    """
    Fetch a required top-level section from a JSON configuration.

    Raises a descriptive ValueError (instead of a bare KeyError) when the
    section is missing, mirroring the validation style of the YAML parser.

    Args:
        config_data: The full parsed JSON configuration dictionary.
        section_name: Name of the required top-level section.

    Returns:
        The section value associated with ``section_name``.
    """
    if section_name not in config_data:
        raise ValueError(f"Missing required '{section_name}' section in JSON configuration.")
    return config_data[section_name]


def parse_json_full_config(json_file_path: str) -> FullConfig:
    """
    Parses a JSON configuration file into a FullConfig instance

    Args:
        json_file_path: Path to JSON configuration file

    Returns:
        Fully populated FullConfig instance containing all configuration sections
    """
    with open(json_file_path, "r") as f:
        config_data = json.load(f)

    # Parse model configuration section
    model_config = ModelConfig(**_require_json_section(config_data, "model_config"))

    # Parse compression configuration section
    comp_config = parse_json_compression_config_section(
        _require_json_section(config_data, "compression_config")
    )

    # Parse other configuration sections with default fallbacks
    dataset_config, global_config, infer_config = (
        None,
        None,
        None,
    )
    if config_data.get("dataset_config", {}):
        dataset_config = DatasetConfig(**config_data["dataset_config"])
    if config_data.get("global_config", {}):
        global_config = GlobalConfig(**config_data["global_config"])
    if config_data.get("infer_config", {}):
        infer_config = InferenceConfig(**config_data["infer_config"])

    # Parse calibration configuration section (nested under compression)
    comp_data = config_data.get("compression_config", {})
    calibrate_data = comp_data.get("calibrate", None)
    if not calibrate_data and config_data.get("calibrate_config"):
        # Backward compatibility: support top-level calibrate_config
        calibrate_data = config_data["calibrate_config"]
    if calibrate_data:
        comp_config.calibrate = CalibrateConfig(**calibrate_data)

    # Parse transform configuration section
    transform_config = None
    transform_data = config_data.get("transform_config", {})
    if transform_data:
        spin_data = transform_data.pop("spin_config", None)
        transform_config = TransformConfig(**transform_data)
        if spin_data is not None:
            from ..compressor.transform.rotation.spin import SpinConfig

            transform_config.spin_config = SpinConfig(**spin_data)

    return FullConfig(
        model_config=model_config,
        compression_config=comp_config,
        dataset_config=dataset_config,
        global_config=global_config,
        infer_config=infer_config,
        transform_config=transform_config,
    )


def print_config(config, indent=0):
    """
    Print the configuration in a structured YAML-like format

    Args:
        config: Configuration object to print
        indent: Current indentation level
    """
    prefix = " " * indent
    next_indent = indent + 2

    # Special handling for FullLLMConfig
    if (
        hasattr(config, "model_config")
        and hasattr(config, "compression_config")
        and hasattr(config, "dataset_config")
        and hasattr(config, "global_config")
        and hasattr(config, "infer_config")
    ):
        print(f"{prefix}model:")
        print_config(config.model_config, next_indent)

        print(f"{prefix}compression:")
        print_config(config.compression_config, next_indent)

        print(f"{prefix}dataset:")
        if config.dataset_config:
            print_config(config.dataset_config, next_indent)
        else:
            print(f"{prefix}None")

        print(f"{prefix}Global:")
        if config.global_config:
            print_config(config.global_config, next_indent)
        else:
            print(f"{prefix}None")

        print(f"{prefix}Inference:")
        if config.infer_config:
            print_config(config.infer_config, next_indent)
        else:
            print(f"{prefix}None")

        print(f"{prefix}Transform:")
        if hasattr(config, "transform_config"):
            print_config(config.transform_config, next_indent)
        else:
            print(f"{prefix}None")

    # Handle dataclass instances
    if hasattr(config, "__dataclass_fields__"):
        for _field in config.__dataclass_fields__:
            value = getattr(config, _field)
            # Skip uninteresting default values
            if value is None or (isinstance(value, list) and len(value) == 0):
                continue

            # Special case for models with path in name
            if _field == "name" and hasattr(config, "path") and config.path != "":
                value = f"{value} @ {config.path}"

            # Print field with appropriate formatting
            if hasattr(value, "__dataclass_fields__"):
                print(f"{prefix}{_field}:")
                print_config(value, next_indent)
            elif isinstance(value, list):
                print(f"{prefix}{_field}:")
                for item in value:
                    print(f"{prefix}- {item}")
            elif isinstance(value, bool):
                print(f"{prefix}{_field}: {'true' if value else 'false'}")
            else:
                print(f"{prefix}{_field}: {value}")
        return

    # Fallback for other types
    print(f"{prefix}{str(config)}")


# Example usage
if __name__ == "__main__":
    parser = SlimConfigParser()
    config = parser.parse("llm_compression_config.yaml")

    # Access configuration values
    print(f"Compressing model: {config.model_config.name}")
    print(f"Device map: {config.model_config.device_map}")

    comp_conf = config.compression_config
    print(f"\nCompression Method: {comp_conf.name}")

    if comp_conf.name == "quantization":
        quant_conf = comp_conf.quantization
        print(f"Quantization Type: {quant_conf.name}")
        print(f"Bit Width: {quant_conf.bits}-bit")

    _dataset_conf = config.dataset_config
    if _dataset_conf:
        print(f"\nDataset: {_dataset_conf.name}")
        print(f"Max Context Length: {_dataset_conf.max_seq_length}")
