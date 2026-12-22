---
name: quant-search
description: 对本地 Qwen、GLM 和 HY4 模型执行 AngelSlim 自动量化搜索。用于识别 Dense、MoE、VLM 架构，选择 PTQ 或 PTQWeightOnly 模板，生成与比较候选、逐层消融、KL 打分、下游验证和断点续跑。
disable-model-invocation: true
---

# 本地量化搜索

从 AngelSlim 根目录执行。先读 [任务模板](../../tools/autoquant/PROMPT.md) 和
[中文导读](../../tools/autoquant/README_cn.md)。由 Agent 设计下一轮实验，CLI 负责执行和验证。

**先定判据，再定变量。** 交付的是满足用户约束、能复现的 checkpoint，不是 KL 最低的那一行。
不沿用别的基座、卡型、任务或历史实验的阈值、层号、速度和分数。

## 0. 工具清单

工作目录与源码分开。以下相对路径从 `AQ=tools/autoquant` 起算，优先调用已有工具：

- 环境：`check_runtime.py` 看包版本、架构注册与配置解析。预检不等于权重能加载。
- 数据：`quant/prepare.py` 渲染；`quant/mix_calib_quota.py` 抽样交错；
  `quant/check_calib_data.py` 查来源、长度、图文。不要用自编截断脚本替换 tokenizer。
- 配方：`quant/adapters/` 识别模型，`quant/genconfig.py` 展开候选，
  `quant/recipe.py` 核验路由与采集条件，不负责抽样。`quant/run_ptq.py` 预检、采集、导出及恢复。
  只有分片布局和格式均满足[拼层条件](references/algorithms.md)才用 `quant/splice.py`。
- 打分：`judger/build_val_set.py` 固定输入，`judger/kl_score.py` 建参考、自比和打分；
  `judger/score.sh` 本地串行跑指定候选；`judger/report.py` 给配对差和 t 值，
  `judger/gen_sensitivity.py` 汇总逐层和组合消融。不要重写打分公式。
- 任务：`benchmarks/adapters/prepare.py` 适配本地数据，`benchmarks/run.py` 计算下游分数；
  `benchmarks/generate.py` 只生成待判答卷，不执行模型输出。
- 记录：`expctl.py set/ls/card` 登记进度、查询和建本地卡；`track.py` 核对 KL 与逐项成绩。
  上述工具不会自动申请机器、下载私有数据、上传模型或创建远程任务。

## 搜索闭环与推进条件

先锁定 BF16 模型、目标精度、各任务允许掉点与资源预算。用锚点和单变量对照分析敏感性，
按需补齐校准来源，再量化、打分、验证；根据验证结果选择下一轮。`expctl.py set` 只登记阶段，
不会替你核对下列证据。`--dry-run` 只打印预检结果，不登记候选。

1. `pending`：`genconfig.py --list` 确认每个启用组命中非零，选定 YAML 经
   `run_ptq.py --dry-run` 校验分片、路由和所需数据。正式运行写入 `manifest.json`。
2. `pending → calibrating → quantizing` 仅用于 `inputs.collector: vllm`。按
   `collect_hessian` 核对 `hessian_meta.json` 和引用的分片，按 `collect_moe_stats`
   核对非空 `moe_expert_stats.json`（启用 MTP 时还要对应统计）。Dense GPTQ 只需 H；
   使用静态输入比例的专家即使走 RTN 也要采峰值。无统计需求的全 RTN（`none`）和原生 HF 校准（`hf`）
   都走 `pending → quantizing`，后者在转换作业内校准。
3. `quantizing → quantized`：导出通过检查，`out/config.json`、权重分片、目标覆盖和回退
   符合约束，`manifest.json` 有 `ckpt_id`。这一步及之前由 `run_ptq.py` 登记。
4. `quantized → scoring → scored`：先核对 BF16 下游基线及 `baseline/ref/self_check.json`；
   自比通过才打分。`kl/kl_<variant>.json` 与该权重、参考匹配才记 `scored`。
5. `scored → evaluating → done`：只用 `quality.rankable: true` 的 `fkl` 和
   `ent_w_top1_flip` 配对筛选。可先用单独目录和对应基线检查敏感任务；子集不能代替
   全部约定任务。正式验证成功写入 `eval/<variant>/metrics.json` 才记 `done`。
6. **`done` 不等于 `pass`**。用 `track.py` 核对逐项预算；若约定了 holdout，验证全过后
   锁定唯一 `ckpt_id` 再独立复核。仅全项通过且在 `summary.json` 的 `eligible` 中，
   才能用 `card` 生成本地模型卡。`card` 不是阶段。

**未通过时**：KL 差，按来源和层定位，换算法或覆盖范围；验证掉点，先在独立开发样本上
复核，再试校准来源、`ctx`、`--mode` 或 H 采集上限。改输入用新候选，重新预检并核对缓存键。
命令出错记 `failed` 和原因，修复后仅用相同输入续跑失败步骤。holdout 失败即报告未达标，
不得将题目或结果回流到校准、KL、调参或重选。

## 1. 识别模型和任务

1. 确认用户的本地未量化 HF 模型、精度要求或 YAML、可用 GPU、磁盘、候选数和时间预算。
   只处理用户信任的模型与数据。缺少文件就指出缺项，不自行上传、下载或调度其他机器。
2. 从 [通用 spec](../../tools/autoquant/quant/search.auto.yaml) 派生
   `RUN_DIR=WORK_DIR/<group>` 下的 `spec.yaml`。`base.template: auto` 根据真实
   `config.json`、文本配置及权重键选择起点；用户明确指定模板时优先使用该模板。
   不根据文件夹名猜架构，不改写模型的 `architectures`。
3. 只阅读匹配模型的规则：[Qwen](references/models/qwen.md)、
   [GLM](references/models/glm.md)、[HY4](references/models/hy4.md)。
   识别为 VLM 不等于后端支持图文校准。Dense 没有专家预算；MoE 不一定从第 1 层开始。
4. 计划模式保持只读。预检模式只准备数据、生成配置并执行 `run_ptq.py --dry-run`，
   不申请 GPU、不运行推理。恢复时先读 `WORK_DIR/MEMORY.md` 和候选的 `state.json`、`manifest.json`。

### 1.1 定搜索空间

先确认 `compression.name`，再决定能动哪些参数。详见[算法和字段白名单](references/algorithms.md)。

- `PTQ`：原生 HF 整体配方，按 `quantization.name` 选算法。AWQ、GPTAQ 等不能写成
  `mixed` 下的 `algorithm`；换整体算法需换模板。不要同时指定 `config_groups` 和 vLLM 采集参数。
- `PTQWeightOnly / mixed`：分组目标、保护层和格式来自模板；按组对照 RTN / GPTQ、
  阻尼、列或整组补偿、支持的块 scale、Linear 层号与投影、整层专家回退。
  换格式另存兼容模板。组内算法覆盖全局默认，不能只读外层 `algorithm`。
- `PTQWeightOnly / fp8_blockwise`：使用已有后缀表，允许 Linear 逐层排除，不套用 `mixed` 组。
- 校准维度：来源配额、种子、`ctx`、模式、截断及采集行上限。算法对照固定校准；
  校准对照固定算法。改变权重和激活舍入是两个实验，不能一次全改后给单项归因。
- 搜索前把总预算拆成锚点、单变量对照、敏感层扫描、组合复验和下游验证。预算含失败和消融的成本。
  不把专家可回退上限当目标；先改善数据、算法和 scale。需要回退时从最少层数试起。

### 1.2 写 YAML 的硬约束

1. 在 `RUN_DIR/spec.yaml` 写 `base`、`variants`、可选 `linear_scan`。`anchor: {}` 表示
   量化锚点，不是 BF16。不要改仓库模板、手改导出元数据或沿用同名候选覆盖旧实验。
2. `targets` 对应 checkpoint 模块名；`calibrate.args.modules` 是运行时 Hook 过滤器。
   融合的 `qkv_proj`、`gate_up_proj` 与拆分投影要分别核对。不要手填采集器的旧 `modules`。
3. `ignore_layers` 最高优先级；组按声明顺序首个命中，窄规则在前。`re:` 是正则，其余为子串。
   用 `--list` 查真实命中，0 命中、漏采、部分专家投影未覆盖或把 draft 当主干，立即停。
4. `layers` 是保留量化，`skip_layers` 是从中排除。专家必须按整层、所有专家、所有投影
   使用同一方案；不要用 Linear 排除项规避专家预算。保护层和可用组名以实际适配器为准。
5. `alpha_list` 只对允许的格式生效；不要给 MX 指数 scale 或通道整数格式套倍率搜索。
   未接入此搜索入口的 Smooth、加权 H、加权 scale 网格等能力要报“不支持”，不能静默忽略。

### 1.3 敏感层分析：深度、模块类型、误差来源分别回答

- **第几层**：先用已有权重重建误差或 Hessian 诊断粗筛。代理误差不等于输出误差，
  不把它换算成 KL 预算。以全覆盖锚点生成 `<anchor>_skip_l<N>`，逐层测配对差再精排。
- **哪种投影**：固定专家，先建 Linear 关闭的控制（仅适用含专家的模板），再逐组打开；
  或从同一锚点逐组关闭。说明差值方向，不能把两套对照直接混排。始终检查未改变组的参数。
- **权重还是激活**：同一 checkpoint 分开测原精度、只舍入权重、权重加激活。看后两次
  配对差的增量，不把两条不同的执行路径合成同一候选的结论。见下文 QDQ 规则。
- **组合**：单层收益不能相加。候选区段实测连续块、分散组合，再复核目标设备上 prefill、
  decode 的延迟、吞吐和峰值显存。固定输入输出长度、并发、预热和采样，不能用单层时间之和替代。

## 2. 固定实验口径

- 按 [流水线](references/pipeline.md) 判断需要 HF 校准、Hessian、专家峰值还是无需校准。
  有校准时先检查来源和长度，图文任务必须核对图片与占位符。校准、KL 验证、下游验证和
  holdout 样本互斥。固定评测上下文，单独记录每次校准的长度、拼接/截断策略、配额和采集参数。
- 搜索模式先测本次 BF16 下游基线，或者校验已有基线的模型、任务、指标、样本与推理协议。
  建立固定 token 的参考缓存，执行 `score --bf16`。所有样本 `fkl` 和 `top1_flip` 都必须为零。
  参考失败就停止排序。没有明确 `allowed_drop` 时仅报告变化。
- 用 [check_runtime.py](../../tools/autoquant/check_runtime.py) 核对环境、架构注册与原始配置。
  配置预检不代表实际推理成功。固定种子、top-k、上下文、TP、推理及激活精度，检查
  `execution.workers`。`auto` 在不同运行条件下可能选择不同内核。并发、模型执行器、
  `VLLM_BATCH_INVARIANT` 或内核口径改变时另开一组，重测参考和候选。
  `quality.rankable` 为假时只做诊断；
  若尾部质量超限，增大 `--k` 并重建参考、自比和对照。

### 2.1 可以用的数据集

按[数据集清单](../../dataset/README.md)和[适配器清单](../../tools/autoquant/benchmarks/README.md#dataset-inventory)
选择，不默认运行所有任务。记录来源、许可、版本、split、题号或样本指纹、解码参数及指标键。

- 校准从允许的 train、SFT、rollout 或本地对话取样。按目标业务为代码与工具、STEM、
  科学、数学、逻辑、知识问答、图文分别设最低配额；不相关的领域注明原因，不用缺失样本凑数。
- KL 从相同领域的独立开发语料取固定轨迹；下游验证另取不重叠的开发题。首字母协议先用训练题
  检查输出是否总选同一字母。常规验证可用 ARC-Easy、GSM8K、MMLU 等已有本地叶子任务。
- 专用复核可选 ARC-Challenge、MMLU-Pro、Apex、Pencil、MRCR、AA-LCR、CritPt。
  只有测试集的任务必须留到锁定后。不同版本、思考模式、裁判和长度桶要分开报告。

### 2.2 跑量化的规则

先按[流水线](references/pipeline.md)渲染、混合并预检。`num_samples` 取 0 或最终文件行数；
核对来源行数和 token 占比，短样本、图片缺失或占位不匹配必须先修复。`ctx` 与 YAML 一致，
先小窗口试算法；长上下文开发集确有损失，再单独比较长窗口、`mixed` 或采集上限。

```bash
AQ=tools/autoquant
gen=(python3 "$AQ/quant/genconfig.py" --spec "$RUN_DIR/spec.yaml")
"${gen[@]}" --list
"${gen[@]}" --only "$v"
cfg="$RUN_DIR/configs/$v.yaml"
python3 "$AQ/quant/run_ptq.py" --dry-run -c "$cfg"
```

到此为止是预检。正式运行要先完成本次 BF16 基线和独立自比，再执行
`python3 "$AQ/quant/run_ptq.py" -c "$cfg"`。图文任务两次都带 `--require-images`。
单机使用获准的 `CUDA_VISIBLE_DEVICES`，TP 不超过可见卡数；校准、转换、打分分配资源时避免抢卡。
Hessian 和临时张量不全在 KV 预算内。OOM 先区分加载、采集、激活和 KV，调低采集并发或分块，
不要偷偷缩短验证上下文、切内核或杀其他作业。改评测协议须重建对照。

输入完全一致才 `--resume`；校准目录由输入指纹管理，不能靠文件存在复用。
核对 `group_hits`、`quantized_tensors`、`fallback_layers`、`gptq_fallbacks` 和分片。
融合专家拆出后矩阵数可增加；按每层专家和投影对账。算法回退默认不允许，不能提高限额掩盖缺 H。

### 2.3 Emulation 打分和消融

按[打分器](../../tools/autoquant/judger/README.md)显式选择后端。权重已打包、算子原生执行、
激活也进行了舍入是三个不同的结论。先看 `execution.workers` 的层数、后端、精度和激活比例，
再看统计量。显式仿真失败即停，不能换成 `auto` 继续沿用同一份报告。

- `ref` 和 `score --bf16` 不加消融开关。参考通过后，正式候选 KL 和下游复用相同内核参数。
- 固定 `(source,id)`，按来源同时看 `fkl` 与 `ent_w_top1_flip` 的候选减锚点配对差。
  `|t|<2` 先按分不清处理；零方差、少量样本或多次挑选需复验。两个主指标冲突时看下游。
- `rkl`、`jsd` 辅助查塌缩，`fkl_stable` 和 `fkl_formula_err` 诊断数值；
  `nll_cov`、`ppl_cov`、`dnll` 必须和 `coverage` 一起读。字段定义见[指标](references/metrics.md)。
- 可用 `score.sh` 的 `@act`、`@re_w`、`@re_wa`，或按适用模型选择
  `--moe-weight-only`、`--moe-ablate-proj`。每次一个变量，单独目录、唯一名称，
  用 `report.py --ablation --baseline ... --per-source` 做同权重诊断；不能用于正式准入。

## 3. 搜索与决策

1. 先跑 `genconfig.py --spec "$RUN_DIR/spec.yaml" --list`，读出实际组名和命中数。
   按 [候选规则](references/algorithms.md) 选一个锚点、一个单变量对照。
   首轮确认加载和打分成立后，才在授权预算内扩大搜索。
2. 用 `--only` 生成选定 YAML 并预检；检查模型类型、采集口径、每组目标、跳层与专家回退。
   执行 `run_ptq.py`，审查实际导出和 GPTQ 回退记录；只有 `quantized` 才能打分。
3. 按 [指标与准入](references/metrics.md) 同时比较前向 KL 与熵加权 top-1 翻转率。
   逐层扫描用同一锚点，独立评测候选组合，不把单层收益相加。没有性能测量就标注未测。
4. 通过 `--note` 把实测结果、下一轮假设写入 `MEMORY.md`，一次只改变一项配方或数据假设。
   不得降低用户标准、隐藏报错或反复挑选最高分。
5. 如有独立保留集，搜索开始即建空目录 `RUN_DIR/holdout` 启用双重准入。按
   `validation_verdict` 锁定唯一候选和 `ckpt_id`，再将 BF16 和该方案的最终评测写入该目录，
   对原 `RUN_DIR` 运行 `track.py`。保留集仅供一次最终复核，不得再选型。
   公开套件先用 `tools/autoquant/benchmarks/adapters/prepare.py` 在忽略目录准备数据；
   MRCR 按 needle 与长度分桶；Pencil 用 `--board` 回放终局；Apex 仅支持有限算术比较。
   AA-LCR 和 CritPt 只在本地生成待判答案，未判分不得宣称全量通过。

## 4. 留下可接续的结果

`RUN_DIR/configs/<variant>.yaml`、`SAVE_ROOT/<variant>/out`、`RUN_DIR/kl/kl_<variant>.json`
与 `RUN_DIR/eval/<variant>/metrics.json` 使用同一个变体名。
`run_ptq.py` 自动记录量化阶段；其余阶段用 [expctl.py](../../tools/autoquant/expctl.py)：

```bash
ctl=(python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR")
"${ctl[@]}" ls --json
"${ctl[@]}" set "$v" --stage scoring --ckpt "$SAVE_ROOT/$v/out"
# 实际打分后
"${ctl[@]}" set "$v" --stage scored --kl "$RUN_DIR/kl/kl_$v.json" --note "$decision"
# 仅对入围者
"${ctl[@]}" set "$v" --stage evaluating
# 正式验证执行成功后，尚未判定是否过线
"${ctl[@]}" set "$v" --stage done --eval "$RUN_DIR/eval/$v/metrics.json" --note "$eval_note"
python3 tools/autoquant/track.py --run-dir "$RUN_DIR"
```

命令失败时用 `"${ctl[@]}" set "$v" --stage failed --note "$reason"`，不要把失败当低分。
达到要求、预算耗尽或关键输入缺失时停止。交付 `report.md`、`summary.json`、
已验证的候选及复现命令。如有通过所有必选任务的正式候选，用
`"${ctl[@]}" card "$v" --note "$evidence"` 生成本地卡片；写明性能、限制和选择理由。
复用外部基线时，`track.py` 和 `card` 都传 `--baseline-json`。无合格者注明未达标或
未判定。不自动发布数据或权重。
