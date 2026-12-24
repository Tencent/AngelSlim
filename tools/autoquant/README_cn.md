# AutoQuant：从搜索任务到量化结果

[安装与完整命令](README.md) · [任务模板](PROMPT.md) · [quant-search](../../skills/quant-search/SKILL.md)

**Agent 决定下一轮试什么，AngelSlim 执行量化，评测工具核对证据。** 同一组命令也可以手动运行。
所有模型共用一个 Skill 及 [校准入口](quant/prepare.py)。按实际架构查阅
[Qwen](../../skills/quant-search/SKILL.md#qwen)、
[GLM](../../skills/quant-search/SKILL.md#glm) 或
[HY4](../../skills/quant-search/SKILL.md#hy4-flash) 的模板与限制。
从仓库根目录执行。单个候选只需要一份完整 PTQ YAML，批量生成和逐层扫描才需要 `spec.yaml`。

## 单个候选：直接改模板副本

例如，把 [Qwen3 Dense 模板](../../configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml) 复制到
`RUN_DIR/configs/anchor.yaml`。只在副本里修改：

- `model.model_path` 指向本地 BF16 模型，`global.save_path` 指向 `<SAVE_ROOT>/anchor`。
- 如需校准，设好 `dataset.data_path`、`dataset.max_seq_length` 与 `compression.calibrate`。
- 在 `compression.quantization.config_groups.<组名>` 里增改 `algorithm` 和该算法的参数；
  组内值优先于全局默认。换候选时同时换文件名和 `save_path` 末级目录，保留原对照。

直接执行 `python3 tools/autoquant/quant/run_ptq.py -c "$RUN_DIR/configs/anchor.yaml" --dry-run`。
也可以用 [genconfig.py 单模板命令](README.md#1-prepare-a-new-experiment-and-preflight-without-gpus)
生成填好路径的副本。预检会按权重索引保护非主干层、检查专家覆盖并补全缺失的采集过滤器，不回写 YAML。

## 可选批量示例：Qwen3 Dense 的 GPTQ 和 RTN

`anchor` 继承同一份 INT4 模板，`dense_rtn` 只改算法，
保持目标投影、组大小 128 和保护层一致。替换模型、训练文本和本机工作目录三处路径后执行。
该示例在新目录中准备数据、生成 YAML 和预检。不要用验证题或测试题校准。

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
AQ=tools/autoquant
MODEL=/path/to/qwen3-bf16
CALIB=/path/to/train.jsonl
WORK_DIR=/path/to/local/runs
mkdir -p "$WORK_DIR"
RUN_DIR=$(mktemp -d "$WORK_DIR/qwen3-demo.XXXXXX")
cat > "$RUN_DIR/spec.yaml" <<'YAML'
base:
  template: configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml
  dataset: {data_path: calibration/ptq_data.jsonl, max_seq_length: 2048}
variants:
  anchor: {}
  dense_rtn:
    groups:
      dense: {algorithm: rtn}
YAML
python3 "$AQ/quant/prepare.py" --src "$CALIB" --hf "$MODEL" --ctx 2048 \
  --mode chunked --out "$RUN_DIR/calibration/ptq_data.jsonl"
gen=(python3 "$AQ/quant/genconfig.py" --spec "$RUN_DIR/spec.yaml" --model "$MODEL")
"${gen[@]}" --list
"${gen[@]}" --only anchor dense_rtn
python3 "$AQ/quant/run_ptq.py" --dry-run \
  -c "$RUN_DIR/configs/anchor.yaml" "$RUN_DIR/configs/dense_rtn.yaml"
```

核对 `group_hits` 和 `formats` 是否一致。`anchor` 应为 `collect_hessian: true`、
`collect_moe_stats: false`；`dense_rtn` 应为 `collector: none`。预检不启动 GPU，
也不证明推理可用。正式运行前指定分配到的 `CUDA_VISIBLE_DEVICES`，按
[完整示例](README.md#2-measure-bf16-before-testing-candidates)先测 BF16。

### 预检里的两种统计

在 `PTQWeightOnly / mixed` 中，[recipe.py](quant/recipe.py) 根据算法和格式分别判断：

- `collect_hessian`：GPTQ 需要输入的二阶统计，用于补偿权重量化误差。Dense 模型也可能需要。
- `collect_moe_stats`：需要静态输入尺度的路由专家，要用校准样本跑前向，分别记录
  `gate_up_proj` 和 `down_proj` 的输入范围。导出时用峰值计算激活量化的 scale。
  这不是统计每个专家被选中了几次。动态计算激活尺度的格式可以不需要这份文件。

两项都需要时可在一次前向中采集。两项都不需要时跳过 vLLM 校准。
[llm.py](../../angelslim/compressor/quant/vllm_calib/llm.py) 负责两个采集入口共用的参数、
模型配置和输入处理；[hooks.py](../../angelslim/compressor/quant/vllm_calib/hooks.py)
负责观察前向中的张量。具体模型的保护规则和校验由 [模型适配器](quant/adapters/__init__.py) 选择。

## 对照代码和产物

1. **模型与配方**：[adapters](quant/adapters/__init__.py) 根据模型配置和权重键识别架构。
   [genconfig.py](quant/genconfig.py) 可从模板生成一份或多份 `configs/<候选>.yaml`；
   [recipe.py](quant/recipe.py) 核对实际路由、采集过滤器和专家回退预算。
2. **校准与导出**：[prepare.py](quant/prepare.py) 负责渲染和切分，
   [calib_data.py](quant/calib_data.py) 用 `mix` 按配额混合来源，用 `check` 验证校准输入。
   [run_ptq.py](quant/run_ptq.py) 校验数据、管理统计缓存并执行导出。
   对照 `<候选>/manifest.json` 的 `group_hits`、`quantized_tensors`（如有）、
   `gptq_fallbacks` 和 `ckpt_id`，确认 `checkpoints/<候选>/out/` 是实际产物。
   `--resume` 仅用于输入、配置不变的恢复。
3. **KL 筛选**：[kl_score.py](judger/kl_score.py) 先生成参考，再独立执行 `score --bf16`。
   `baseline/ref/self_check.json` 要求每条前向 KL 和 top-1 翻转率为零。
   只在 `quality.rankable` 为真时比较 `kl/kl_<候选>.json`。
   [report.py](judger/report.py) 按样本配对；[gen_sensitivity.py](judger/gen_sensitivity.py)
   汇总逐层消融。单层改善不能直接相加，组合需要重测。
4. **下游与准入**：[数据准备](../../dataset/README.md)与[评测实现](../../evaluation/README.md)
   可独立使用。[run.py](benchmarks/run.py) 编排实验并产生 `baseline/metrics.json` 和
   `eval/<候选>/metrics.json`。比较同组的题目、解码参数和实际内核。
   [expctl.py](expctl.py) 记录 `state.json` 与上级目录的 `MEMORY.md`；
   [track.py](track.py) 重新核验后生成 `report.md`、`summary.json`。
   `done` 代表跑完，`eligible` 才代表满足预算。未给 `allowed_drop` 只报差值。
   如需[独立复核](benchmarks/README.md#optional-final-holdout)，搜索前建 `holdout/`，
   锁定唯一候选后再测，不让复核结果回流选型。

## HY4 和推理口径

- [HY4 Flash 模板](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml)
  与 [HY V4 VL 纯文本模板](../../configs/Hy4/ptq/mixed/Hy4_autoquant_fp8.yaml)
  是不同入口。后者配合官方 vLLM 0.35.0 的 `--hy4-text-only`，不改源模型，
  不跑视觉塔或 MTP。两份示例都使用 MXFP8 Linear 和分块 FP8 专家。纯文本示例
  两组都用 RTN，无需校准；切换 GPTQ 要准备校准数据并采集 Hessian。
  详见 [HY4 约束](../../skills/quant-search/SKILL.md#hy4-flash)。
- **用 vLLM 重载权重与是否做 QDQ 是两个问题。** `kernels` 是请求值，
  `execution.workers[].layers` 才是各卡实际使用的内核、精度和激活尺度。
  权重相同但激活精度不同的实验不能混排，软件仿真也不能证明原生内核加速。
  见[内核说明](judger/README.md#kernel-semantics)。
- [公开评测数据集](../../dataset/README.md) 的 `question.jsonl` 放在各数据集目录中。
  用同目录的 `prepare_*.py` 或[统一入口](../../evaluation/prepare_eval_data.py)转换后再评测。
  Apex 仅在本地导入；AA-LCR 还需外部文档。AA-LCR、CritPt 的生成记录不等于官方成绩。

## 本地核对

用[离线测试命令](README.md#offline-tests)检查路由、导出、文档链接和准入逻辑。
若已有实验，只读查看状态用 `python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR" ls --json`。
