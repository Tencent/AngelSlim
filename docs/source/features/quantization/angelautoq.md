(angelautoq)=

# AngelAutoQ：Agent 驱动的本地自动量化搜索

**AngelAutoQ** 是 AngelSlim 提供的由 Agent 驱动的本地后训练量化（PTQ）搜索与评测框架。不同模型架构与目标精度下的最优量化配方难以直接迁移，传统人工调参耗时且容易在小规模验证集上过拟合。AngelAutoQ 将量化专家经验沉淀为可移植的搜索 Skill，并与标准化的本地命令行工具解耦，使任意具备 Shell 执行能力的 Coding Agent（或开发者本人）都能在本地完成**敏感度诊断、配方生成、校准导出、多指标 QDQ 仿真筛选与离线基准准入**的完整闭环。

## 核心特性

- **轻量、零基建依赖、Agent 无关**：纯本地 CLI + 可移植 Skill（`skills/quant-search/SKILL.md`）+ 任务提示词模板（`tools/autoquant/PROMPT.md`），不依赖特定 Agent SDK、托管裁判或远端调度器；既可交给 Agent 自动探索，也可用完全相同的命令手动复现与接管。
- **大规模稀疏 MoE 与 VLM 原生支持**：覆盖 **Qwen2/3（Dense & MoE）、Qwen3.5、GLM-4/5 DSA、HY4 / HY4-Flash** 等模型家族，统一封装原生 HF `PTQ` 与 vLLM 校准 + 分片导出 `PTQWeightOnly / mixed` 双管线；内置模型适配器自动保护非主干模块（如 `layer 0`、router、vision tower、MTP/DFly draft、`lm_head`），并支持多模态图文校准配比。
- **诊断驱动的最小可部署改动**：先通过 W/A 敏感度解耦与逐层/逐投影扫描定位退化根因（激活敏感、权重敏感或单域校准缺口），再沿结构化决策树定向尝试前置变换、Scale 搜索、加权 Hessian 或受预算约束的混合精度回退，严格遵循 vLLM / `compressed-tensors` 部署契约。
- **多维打分与防静默失真护栏**：
  - 覆盖**分布散度**（`fkl`、`rkl`、`jsd`）、**决策翻转**（`ent_w_top1_flip`、`top1_flip`）与**似然/覆盖度**（`nll_cov`、`ppl_cov`、`coverage`）等多维仿真指标，同源逐样本配对并计算 **t 统计量（`|t| < 2` 视为平局）**与方向一致性；
  - 强制独立 BF16 零噪声自检（每条样本 `fkl == 0` 且 `top1_flip == 0`）与 top-k 尾部截断质量门禁（`ref_tail`、`cand_tail`、`quality.rankable`）；
  - 逐卡探针核验实际加载的 kernel、激活精度与 scale 策略，避免只看 CLI 参数或混淆仿真速度与原生吞吐；
  - 内容指纹隔离的校准缓存复用、四份数据集（校准 / 分布打分验证 / 下游验证 / Holdout）严格隔离，以及完整的实验状态机与本地模型卡审计。

## 工作流程

```text
模型与预算输入 (MODEL + CALIB + VAL + TASKS + 掉点预算)
                      │
                      ▼
        1. Plan / Preflight（零 GPU）
           数据渲染/混配 → 生成候选 YAML → run_ptq.py --dry-run 校验路由与缓存键
                      │
                      ▼
        2. 建立 BF16 基线与零噪声控制组
           BF16 下游基准评测 + 构建 top-k 参考分布 + 独立 BF16 自检（零噪声门禁）
                      │
                      ▼
        3. 诊断与迭代搜索（Agent 决策 ↔ 本地 CLI 执行）
           ┌───────────────────────────────────────────────────────────┐
           │ W/A 解耦 / 逐层扫描 → 校准与分片量化导出 (run_ptq.py)      │
           │          → 多指标 QDQ 仿真配对打分 (kl_score.py / report.py) │
           │          → 依据决策树调整配方 / 变换 / 加权 H / 层回退      │
           └───────────────────────────────────────────────────────────┘
                      │
                      ▼
        4. 短名单离线评测与准入审计
           benchmarks/run.py 下游评测 → （可选）独立 Holdout 锁单复核
           → track.py 核验实际 Kernel 与预算 → expctl.py 生成本地 Model Card
```

### 三档本地执行模式

- **Plan**：只读检查模型结构、输入数据与资源预算，不写文件、不占用 GPU。
- **Preflight**：准备校准数据、生成候选 YAML，并在 `run_ptq.py --dry-run` 校验路由命中（`group_hits`）、统计采集需求和缓存键后停止，不加载 GPU 权重。
- **Search**：先测 BF16 基线并完成参考分布的独立零噪声自检，再围绕锚点候选做单变量受控对比，按多指标统计显著性与资源/掉点预算推进搜索；预算耗尽或前置条件缺失时及时停止并汇报最近似候选与差距。

## 搜索空间与支持范围

AngelAutoQ 同时支持 AngelSlim 的两条量化管线：

- **`PTQWeightOnly`（`quantization.name: mixed`）**：面向混合精度搜索与大规模 MoE/VLM 的主力路径，使用 vLLM 多卡前向采集统计量并多进程分片导出 `compressed-tensors` checkpoint。
- **原生 `PTQ`（HF 路径）**：面向整模型单一配方对比（如 `int4_awq`、`int4_gptq`、`int4_gptaq`、`fp8_static`/`fp8_dynamic`/`fp8_blockwise`、`fp8_lepto`、`int8_dynamic`、`w4a8_fp8`、`daq`、`SpinQuant`）。

`PTQWeightOnly / mixed` 路径下的主要可搜维度如下：

| 维度 | 支持选项 | 说明与约束 |
|---|---|---|
| 量化格式 | `fp8_block`, `int8_channel`, `int4_group`, `mxfp4`, `mxfp8` | 依模型适配器与目标推理内核决定；`mxfp4`/`mxfp8` 使用 E8M0 2 的幂 block scale |
| 量化器 | `rtn`, `gptq`（`damp`, `batch_rows`, `mode`: `per_column` \| `static_groups`） | `gptq` 需要收集 BF16 Hessian；支持跨兼容候选复用缓存 |
| 前置变换 | `smooth`, `awq`, `r1_rot`, `ostquant`, `flatquant` | 每组最多指定一个变换 `[transform, quantizer]`；`smooth`/`awq`/`r1_rot` 可离线折叠，`ostquant`/`flatquant` 需在线激活 hook |
| Scale 搜索 | `alpha_list` | 适用于可调浮点 scale 格式（`fp8_block`, `int4_group`），不用于 MX E8M0 格式 |
| Hessian 加权 | `gate_weight: router`（AGQ）；`token_weight`: `entropy` \| `high_entropy` \| `fisher` \| `margin` | 分别按 MoE 路由亲和力或预测分布重要性加权 Hessian；变更后自动切分新缓存键 |
| KV Cache 校准 | `kv_granularity`（`per-tensor` \| `per-head`）, `search_kv_scale` | 独立于权重量化，支持 FP8 KV scale 网格搜索 |
| 混合精度与回退 | `config_groups` + `ignore_layers`, `splice.py` 连续块拼接 | `ignore_layers` 优先级最高；路由专家按整层同精度管理以满足 vLLM 约束 |

### 支持的代表性模型族

- **Qwen2 / Qwen3（Dense & MoE）与 Qwen3.5**：覆盖 INT4 GPTQ/RTN、Attention 与 Routed Experts 分组扫描、INT8 per-channel 等模板。
- **GLM-4 / GLM-5（Dense、MoE 与 DSA）**：自动适配动态 FP8 与混合精度模板，并按权重深度排除非主干草稿层。
- **HY4 / HY4-Flash（含纯文本与多模态校准）**：支持 MXFP8 Linear + 分块 FP8 Experts 混合配置、`--hy4-text-only` 纯文本推理路径，以及图文多源配额校准。

## 诊断指标与防失真护栏

1. **多维度分布打分体系与配对统计检验**（完整定义见 `skills/quant-search/references/metrics.md`）：
   - **分布散度指标**：以 `fkl`（前向 KL，衡量候选分布丢失 BF16 参考概率质量的程度，对激活量化与分布形变敏感）为主指标，同时输出 `rkl`（反向 KL，检测候选在参考分布外新生成的概率质量）、`jsd`（对称有界 Jensen-Shannon 散度，用于监控分布坍塌或发散）及 `fkl_stable` / `fkl_formula_err`（数值一致性校验）；
   - **决策翻转指标**：以 `ent_w_top1_flip`（参考熵加权 top-1 翻转率，聚焦高熵关键位置的贪心决策变化，对权重舍入敏感）为主指标，并同步记录 `top1_flip`（贪心预测翻转率）与 `ent_ref`（参考分布平均熵）；
   - **似然与覆盖度指标**：提供共同 top-k 覆盖位置上的 `nll_cov` / `ppl_cov`（以及参考值 `nll_ref_cov` / `ppl_ref_cov`、`coverage`、`target_in_topk`），用于排查灾难性似然退化；
   - **配对统计显著性**：`report.py` 在相同 `source` 的配对样本上计算差值与 **t 统计量**（`|t| < 2` 视为统计平局）及逐样本方向一致性（`improved` / `worsened`），并导出 `sens_per_layer.json`、`sens_block4.json`、`sens_*_ablation.json` 等结构化敏感度表。
2. **零噪声自检与质量门禁**：
   - `kl_score.py score --bf16` 必须与缓存参考满足每条样本 `fkl == 0`、`top1_flip == 0`；
   - 若任意样本缺失的 top-k 尾部概率质量（`ref_tail` / `cand_tail`）超过 `--max-tail`（默认 `0.10`），则标记 `quality.rankable = false`，提示增大 `--k` 并重建参考。
3. **真实执行核验与四集隔离**：
   - `track.py` 逐卡核验实际加载的内核与激活精度，严格区分 `done`（运行完成）与 `eligible`（满足掉点预算且执行口径一致）；
   - 校准集、分布打分验证集、下游验证集与可选 `holdout/` 终审集严格互不重叠；仅在锁定唯一候选 `ckpt_id` 后才运行 Holdout 复核。

## 核心工具一览

所有命令均从仓库根目录运行：

| 路径 | 职责 |
|---|---|
| `skills/quant-search/SKILL.md` | Agent 搜索工作流、状态机守卫与精度掉点诊断决策树 |
| `skills/quant-search/references/` | 算法与格式参考（`algorithms.md`）、管线与 YAML 字段（`pipeline.md`）、多指标打分与统计检验说明（`metrics.md`） |
| `tools/autoquant/PROMPT.md` | 交给 Coding Agent 的结构化搜索任务提示词模板 |
| `tools/autoquant/check_runtime.py` | 依赖、CUDA、模型注册与 worker 导入预检（不加载权重） |
| `tools/autoquant/quant/prepare.py` | 校准数据渲染切片与按 topic 配额交错混配（`--mix`） |
| `tools/autoquant/quant/genconfig.py` & `run_ptq.py` | 从模板或 `spec.yaml` 生成配置、零 GPU `--dry-run` 预检、缓存复用校准与分片导出 |
| `tools/autoquant/quant/splice.py` | 基于已有 checkpoint 低成本拼接连续层回退候选 |
| `tools/autoquant/judger/build_val_set.py`、`kl_score.py`、`report.py` | 构建独立验证集、缓存 BF16 top-k 参考分布、多指标 QDQ 仿真打分与敏感度汇总 |
| `tools/autoquant/benchmarks/run.py` | 离线下游基准评测编排（支持 vLLM / HF 后端，复用 `dataset/` 与 `evaluation/`） |
| `tools/autoquant/expctl.py` & `track.py` | 实验阶段账本（`state.json`、`MEMORY.md`）、准入核验（`report.md`、`summary.json`）与本地 `model_card.md` 生成 |

## 快速开始

### 环境准备

请先参考 [AngelSlim 安装文档](../../getting_started/installation.md) 准备基础环境，并安装与目标模型匹配的 `vllm`、`transformers` 与 `lm_eval`。在启动 GPU 任务前，可运行离线单元测试与运行时预检：

```bash
# 1. 运行纯 CPU 离线自检（不下载模型、不占用 GPU）
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
  python3 -m pytest -q tests/autoquant tests/test_vllm_calibrate_hooks.py

# 2. 预检运行时依赖与本地模型兼容性（不加载权重）
CUDA_VISIBLE_DEVICES=0 python3 tools/autoquant/check_runtime.py --cuda \
  --model /path/to/local-bf16-model
```

### 方式一：由 Coding Agent 自动驱动

1. 打开 `tools/autoquant/PROMPT.md`，填入本地模型路径、校准数据、验证集、下游任务配置 `tasks.yaml`、授权 GPU 及候选数量上限等字段；
2. 将填好的提示词与 `skills/quant-search/SKILL.md` 一并交给具备 Shell 权限的 Coding Agent；
3. 建议先以 `Mode: preflight` 运行完成数据准备、YAML 生成和 `--dry-run` 预检，确认无误后再切换为 `Mode: search` 启动闭环搜索。

### 方式二：手动命令行运行（以 Qwen3 Dense 为例）

#### 1. 准备数据与零 GPU 预检

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1

AQ=tools/autoquant
MODEL=/path/to/local-qwen3-bf16
CALIB=/path/to/calibration.jsonl
VAL_INPUT=/path/to/validation.jsonl
TASKS=/path/to/tasks.yaml
TP=1
RUN_DIR="$PWD/runs/quant-demo"
SAVE_ROOT="$RUN_DIR/checkpoints"
ctl=(python3 "$AQ/expctl.py" --run-dir "$RUN_DIR")

mkdir -p "$RUN_DIR/calibration"
python3 "$AQ/quant/prepare.py" --src "$CALIB" --hf "$MODEL" \
  --out "$RUN_DIR/calibration/ptq_data.jsonl" --mode chunked --ctx 2048

TEMPLATE=configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml
gen=(python3 "$AQ/quant/genconfig.py" --template "$TEMPLATE" --model "$MODEL" \
     --data "$RUN_DIR/calibration/ptq_data.jsonl" --out-dir "$RUN_DIR/configs" \
     --save-root "$SAVE_ROOT" --name anchor)
"${gen[@]}" --list
"${gen[@]}"

python3 "$AQ/quant/run_ptq.py" --dry-run -c "$RUN_DIR/configs/anchor.yaml"
```

#### 2. 测量 BF16 基线并完成参考分布独立自检

```bash
bench=(python3 "$AQ/benchmarks/run.py" --run-dir "$RUN_DIR" --config "$TASKS" --tp "$TP")
"${bench[@]}" --baseline --model "$MODEL"

python3 "$AQ/judger/build_val_set.py" --model "$MODEL" --input "$VAL_INPUT" \
  --out "$RUN_DIR/val.jsonl" --seed 0

kl=(--run-dir "$RUN_DIR" --val "$RUN_DIR/val.jsonl" --tp "$TP" --k 1024)
python3 "$AQ/judger/kl_score.py" ref --model "$MODEL" "${kl[@]}"
python3 "$AQ/judger/kl_score.py" score --bf16 --model "$MODEL" "${kl[@]}"
```

#### 3. 导出候选、多指标配对打分与下游评测

```bash
v=anchor
python3 "$AQ/quant/run_ptq.py" -c "$RUN_DIR/configs/$v.yaml"

"${ctl[@]}" set "$v" --stage scoring
python3 "$AQ/judger/kl_score.py" score --model "$SAVE_ROOT/$v/out" --name "$v" "${kl[@]}"
"${ctl[@]}" set "$v" --stage scored --kl "$RUN_DIR/kl/kl_$v.json"

python3 "$AQ/judger/report.py" --kl-dir "$RUN_DIR/kl" --baseline anchor --per-source \
  --out "$RUN_DIR/kl/comparison.md"

"${ctl[@]}" set "$v" --stage evaluating
"${bench[@]}" --variant "$v" --model "$SAVE_ROOT/$v/out"
"${ctl[@]}" set "$v" --stage done --eval "$RUN_DIR/eval/$v/metrics.json"

# 核验实际执行内核、准入预算并生成 report.md / summary.json
python3 "$AQ/track.py" --run-dir "$RUN_DIR"
```

### 批量变体与逐层敏感度扫描

需要同时比较多个算法、消融投影或扫描逐层敏感度时，可在 `RUN_DIR/spec.yaml` 中声明共享基座与受控变体：

```yaml
base:
  template: configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml
  dataset: {data_path: calibration/ptq_data.jsonl, max_seq_length: 2048, num_samples: 0}
variants:
  anchor: {}
  dense_rtn:
    groups: {dense: {algorithm: rtn}}
  no_o:
    groups: {dense: {skip_modules: [o_proj]}}
linear_scan: {anchor: anchor, group: dense, layers: [1, 3]}
```

随后通过 `genconfig.py --spec "$RUN_DIR/spec.yaml"` 列出并按需生成对应候选 YAML，结合 `judger/report.py --sensitivity-dir` 输出逐层敏感度表。

## 进阶参考

更完整的模型适配细节（含 Qwen、GLM、HY4 / HY4-Flash 纯文本与多模态校准）、内核语义与离线评测数据集准备，请参阅仓库内专项文档：

- 英文完整操作手册：`tools/autoquant/README.md`
- 中文导读与示例：`tools/autoquant/README_cn.md`
- Agent 搜索规范与参考：`skills/quant-search/SKILL.md`、`skills/quant-search/references/`
- 多指标 QDQ 仿真打分与内核语义：`tools/autoquant/judger/README.md`
- 下游评测与 Holdout 门禁：`tools/autoquant/benchmarks/README.md`
- 评测数据集准备与许可：`dataset/README.md`、`evaluation/README.md`
