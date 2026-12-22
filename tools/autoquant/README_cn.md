# AutoQuant：从搜索任务到量化结果

[安装与完整命令](README.md) · [任务模板](PROMPT.md) · [通用 Skill](../../skills/quant-search/SKILL.md) · [HY4 Flash Skill](../../skills/hy4-quant-search/SKILL.md)

**Agent 决定下一轮试什么，AngelSlim 执行量化，评测工具核对证据。** 同一组命令也可以手动运行。
`genconfig.py` 只生成指定候选和显式要求的逐层对照，不会自行遍历全部算法。所有命令从仓库根目录执行。

## 先看一对候选：Qwen3 Dense 的 GPTQ 和 RTN

下面是 [通用 spec](quant/search.auto.yaml) 的双候选示例。`anchor` 继承
[INT4 模板](../../configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml)，`dense_rtn` 只改算法，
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
  template: auto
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

## 对照代码和产物

1. **模型与配方**：[adapters](quant/adapters/__init__.py) 根据模型配置和权重键识别架构。
   [genconfig.py](quant/genconfig.py) 从模板生成 `configs/<候选>.yaml`；
   [recipe.py](quant/recipe.py) 核对实际路由、采集过滤器和专家回退预算。
2. **校准与导出**：[prepare.py](quant/prepare.py) 负责渲染和切分，
   [mix_calib_quota.py](quant/mix_calib_quota.py) 交错混合来源。
   [run_ptq.py](quant/run_ptq.py) 校验数据、管理统计缓存并执行导出。
   对照 `<候选>/manifest.json` 的 `group_hits`、`quantized_tensors`（如有）、
   `gptq_fallbacks` 和 `ckpt_id`，确认 `checkpoints/<候选>/out/` 是实际产物。
   `--resume` 仅用于输入、配置不变的恢复。
3. **KL 筛选**：[kl_score.py](judger/kl_score.py) 先生成参考，再独立执行 `score --bf16`。
   `baseline/ref/self_check.json` 要求每条前向 KL 和 top-1 翻转率为零。
   只在 `quality.rankable` 为真时比较 `kl/kl_<候选>.json`。
   [report.py](judger/report.py) 按样本配对；[gen_sensitivity.py](judger/gen_sensitivity.py)
   汇总逐层消融。单层改善不能直接相加，组合需要重测。
4. **下游与准入**：[run.py](benchmarks/run.py) 产生 `baseline/metrics.json` 和
   `eval/<候选>/metrics.json`。比较同组的题目、解码参数和实际内核。
   [expctl.py](expctl.py) 记录 `state.json` 与上级目录的 `MEMORY.md`；
   [track.py](track.py) 重新核验后生成 `report.md`、`summary.json`。
   `done` 代表跑完，`eligible` 才代表满足预算。未给 `allowed_drop` 只报差值。
   如需[独立复核](benchmarks/README.md#optional-final-holdout)，搜索前建 `holdout/`，
   锁定唯一候选后再测，不让复核结果回流选型。

## HY4 和推理口径

- [HY4 Flash 示例](quant/search.example.yaml) 与 [HY V4 VL 纯文本示例](quant/search.hy4-text.yaml)
  是不同入口。后者配合官方 vLLM 0.35.0 的 `--hy4-text-only`，不改源模型，
  不跑视觉塔或 MTP。两份示例都使用 MXFP8 Linear 和分块 FP8 专家。纯文本示例
  两组都用 RTN，无需校准；切换 GPTQ 要准备校准数据并采集 Hessian。
  详见 [HY4 约束](../../skills/quant-search/references/models/hy4.md)。
- **用 vLLM 重载权重与是否做 QDQ 是两个问题。** `kernels` 是请求值，
  `execution.workers[].layers` 才是各卡实际使用的内核、精度和激活尺度。
  权重相同但激活精度不同的实验不能混排，软件仿真也不能证明原生内核加速。
  见[内核说明](judger/README.md#kernel-semantics)。
- [公开评测适配器](benchmarks/README.md#public-holdout-adapters) 分开处理本地判分和仅生成答案。
  AA-LCR、CritPt 的生成记录不等于官方成绩。仓库不附带题库、模型权重或实验日志。

## 本地核对

用[离线测试命令](README.md#offline-tests)检查路由、导出、旧入口兼容和准入逻辑。
若已有实验，只读查看状态用 `python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR" ls --json`。
旧版 `tools/hy4_calib_data.py` 和两个 Skill 的 `scripts/` 仍可调用同一份实现。
