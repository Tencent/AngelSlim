---
name: hy4-quant-search
description: 在本地为 HY4 Flash 搜索 MXFP8 Linear 与分块 FP8 专家的 PTQ 配方。用于逐层敏感性分析、生成候选、校准、量化、KL 与熵加权翻转率比较、下游评测及断点续跑。
disable-model-invocation: true
---

# HY4 Flash 本地量化搜索

这是 HY4 专用入口。Qwen、GLM 或需要自动识别架构的实验请使用
[quant-search](../quant-search/SKILL.md)。两个入口共用执行器和实验记录格式。

从 AngelSlim 仓库根目录执行。这个 Skill 由能读文件和运行命令的 Agent 驱动；不需要在线调度服务。
输入示例见 [PROMPT.md](../../tools/autoquant/PROMPT.md)，首轮命令见
[快速开始](../../tools/autoquant/README.md)。示例中的模型和 spec 换成本地 HY4 Flash 及
[HY4 spec](../../tools/autoquant/quant/search.example.yaml)。

**先定判据，再定变量。** 不含历史基线或固定敏感层号。每换一次基座、任务、卡型或执行口径，
在当前模型上重新标定。先做 BF16 自比，再用一组已知有差异的候选检查打分分辨率。

## 0. 工具集合（从仓库根目录运行）

- [check_runtime.py](../../tools/autoquant/check_runtime.py)：确认架构注册、原始配置解析和可选组件。
- [prepare.py](../../tools/autoquant/quant/prepare.py)、[mix_calib_quota.py](../../tools/autoquant/quant/mix_calib_quota.py)、
  [check_calib_data.py](../../tools/autoquant/quant/check_calib_data.py)：渲染、按来源交错、验图和长度。
- [genconfig.py](../../tools/autoquant/quant/genconfig.py)、[recipe.py](../../tools/autoquant/quant/recipe.py)：
  展开指定候选并核对命中、保护层、融合名字和采集过滤器。它们不负责自动选最优配方。
- [run_ptq.py](../../tools/autoquant/quant/run_ptq.py)：预检、校准、打包、逐分片审核和 finalize。
  不绕开导出校验补写 `config.json`。当前公开模板不使用专家分片拼接。
- [build_val_set.py](../../tools/autoquant/judger/build_val_set.py)、[kl_score.py](../../tools/autoquant/judger/kl_score.py)、
  [score.sh](../../tools/autoquant/judger/score.sh)、[report.py](../../tools/autoquant/judger/report.py)：
  固定验证输入、参考、自比、候选打分、本机排队和配对比较。
- [gen_sensitivity.py](../../tools/autoquant/judger/gen_sensitivity.py)：逐层与其他消融按来源输出。
  [下游适配器](../../tools/autoquant/benchmarks/README.md)区分可判分任务和仅生成任务。
- [expctl.py](../../tools/autoquant/expctl.py) 登记阶段及交接；[track.py](../../tools/autoquant/track.py)
  汇总分数并检查准入。模型卡只写在本机，不能代替部署和正式上线评审。

## 搜索闭环与推进条件

从目标精度和逐项掉点预算出发，固定专家对照 Linear，按敏感性选择算法、校准分布和覆盖范围。
用本轮的 BF16 基线、KL、验证分数和性能取舍。以下是 `expctl.py` 已有阶段；`set` 只做记录，
不能代替检查。预检不推进阶段。

1. `pending`：`genconfig.py --list` 的启用组均有命中，专家整层覆盖、回退预算和输入分片
   经 `run_ptq.py --dry-run` 核对。正式运行才登记 YAML 和 `manifest.json`。
2. `pending → calibrating → quantizing`：按 manifest 的 `inputs` 检查采集证据。
   默认 GPTQ 需要 `hessian_meta.json` 及其分片。模板的专家采用动态输入比例，
   不要求独立的专家峰值文件。无统计需求的全 RTN 直接 `pending → quantizing`，
   不能用它代替明确要求的图文校准。
3. `quantizing → quantized`：核对 `out/config.json`、导出分片、专家格式、GPTQ 回退和
   `manifest.json` 中的 `ckpt_id`。到此为止由 `run_ptq.py` 登记。
4. `quantized → scoring → scored`：先有可比下游基线和通过自比的 `baseline/ref/self_check.json`；
   仅在 `kl/kl_<variant>.json` 与该权重及参考匹配后记 `scored`。
5. `scored → evaluating → done`：只用 `quality.rankable: true` 的前向 KL 和熵加权翻转率
   挑选入围者。可在独立目录用对应基线先测敏感任务，过线再跑全部约定任务。
   正式验证写完 `eval/<variant>/metrics.json` 才记 `done`，子集不算全量。
6. **`done` 不等于 `pass`**。对原 `RUN_DIR` 运行 `track.py`；验证全过才可锁定唯一方案，
   如约定 holdout 还要通过独立复核。全部必选项过线且列入 `summary.json` 的 `eligible`
   才能用 `card` 生成本地卡片。`card` 不是阶段。

**失败回路**：KL 不佳先定位层或投影，换算法或 scale。验证掉点先按来源复核，只用开发样本
诊断；怀疑覆盖不足时，换校准配额、`ctx`、`--mode` 或 H 采集上限，新建候选并核对缓存键后
重采。命令出错记 `failed` 并说明原因，修复后从失败步骤恢复。holdout 未通过则报告未达标，
不得回流题目或结果用于校准、KL、调参或重选。

## 1. 明确任务边界

- 确认本地 BF16 Hugging Face 模型、校准源、独立的 KL 验证集、评测任务 YAML、允许的
  GPU/TP、最大候选数和停止条件。路径不可读就列出缺失项，请用户提供可读副本。
  不猜测路径、不上传样本、不自动下载或改动源模型。仅运行用户信任的模型和代码。
- 使用 [HY4 Flash 模板](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml)。
  模板约束目标模块与精度，算法可以实验。独立外置 draft、其他架构或未支持的算法
  必须明确报出限制，不能删掉用户要求的字段后声称已验证。
- `WORK_DIR` 默认为 `$PWD/runs`，`RUN_DIR=$WORK_DIR/<group>`。一个实验组只用一个名称。
  基座、验证数据、推理后端或评测协议变化时新建组。恢复前先读 `WORK_DIR/MEMORY.md`，
  运行 `python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR" ls --json`。
- 如果用户只要求计划，保持只读。`preflight` 模式只执行快速开始第 1 节，完成校准数据准备、
  候选生成和 `run_ptq.py --dry-run` 即停止，不跑基线推理或 GPU 任务。正式执行前估算显存和磁盘；
  不要擅自排队、调用其他主机、停止其他作业、覆盖已有候选，或把单机多卡配置当作单卡保证。

### 1.1 设计搜索空间

1. 这条路线是 `PTQWeightOnly / mixed / compressed-tensors`，不是原生 HF `PTQ`。
   模板规定格式与目标，Agent 选择变量：分组算法、GPTQ 参数、块 scale、Linear 层号与投影、
   校准来源和长度、采集行预算、权重和激活的独立消融。每次只动一组变量。
2. 主干 `linear_mxfp8` 包含 `linear_gate`、`o_proj`、`q_b_proj` 与共享专家投影；
   `moe_fp8` 覆盖全部可量化主干路由专家。视觉塔、第 0 层、路由器和输出头保留源精度。
   没有命中的投影不要假定已量化；扩充目标需新模板并检查 H 过滤器。
3. 专家按整层同一方案处理，`gate/up/down` 不可拆开导出、不能只退少数专家、不能退到 BF16。
   模板已经使用分块 FP8，不设置 `fallback_layers`。显式模板若用 MXFP8 专家替代层，
   仍受 `floor(可量化主干专家层数 × 0.10)` 上限约束；用户上限更严时取较小值。
   上限不是目标。不能删层、扩大保护范围或把 draft 算进分母来绕过预算。
4. 内嵌 `mtp_*` 组跟随模板格式，`dfly_fp8` 仅处理同一 checkpoint 的草稿层；默认都走 RTN，
   不为草稿分配主干 H。输入没有对应权重才移除可选组。明确要求但输入缺失时报告未满足。
5. 块 FP8 专家可比较 `rtn`、`gptq` 与正数 `alpha_list`；MX 指数 scale 不扫倍率。
   Smooth、加权 H、特殊 scale 网格等未在本入口开放的组合，不用别的算法暗中替换。
   非 Flash 文本主干另用[纯文本规则](../quant-search/references/models/hy4.md)，不能改架构名套用。

### 1.2 敏感层分析

分开回答“哪一层”“哪类 Linear”“损失来自权重还是激活”。先粗筛，再做真实配对实验。

- **深度**：已有的权重相对误差、Hessian 加权误差只排调查优先级。深度放大、路由频率和
  下游方向会改变排序；同一深度带内不能据此精排或换算掉点。用全覆盖锚点，
  逐层排除 Linear，计算每来源 `ΔFKL` 和 `Δ熵加权翻转率`。
- **类型**：固定专家算法、倍率、校准、种子与输入。`moe_control` 关闭 Linear 作对照；
  可逐组打开，或相对 `anchor` 逐投影排除。`skip_modules` 只对实际命中的主干投影生效。
  注意力、共享专家、路由中间投影分开记录。没有权重和运行证据就不报告该投影。
- **来源**：同一权重先比较只舍入权重与补做激活舍入。若激活增量大，先排查输入范围、
  模板及后端；若权重增量大，先试算法、阻尼和可用的块 scale。诊断结果不能替代导出模型成绩。
- **组合**：跳层要付出吞吐代价。将候选区段的连续块和分散组合分别实测。不能把单层
  收益相加、照搬其他卡的耗时排序，或因某个 KL 数字略优就牺牲大面积覆盖。

### 1.3 如何写 YAML

例子仅适用于匹配的 Flash 模板；不是实测最优参数。层号通过 `--list` 和真实索引确定。

```yaml
base:
  model_path: /path/to/bf16
  template: configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml
  save_root: checkpoints
  dataset: {data_path: calibration/ptq_data.jsonl, max_seq_length: 16384, num_samples: 0}
  calibrate: {tp_size: 8, max_num_seqs: 2}
  num_workers: 8
variants:
  anchor: {}
  moe_control:
    groups: {linear_mxfp8: {enabled: false}}
  linear_rtn:
    groups: {linear_mxfp8: {algorithm: rtn}}
  expert_grid:
    groups: {moe_fp8: {algorithm: gptq, alpha_list: [0.95, 1.0, 1.05]}}
linear_scan: {anchor: anchor, group: linear_mxfp8, layers: all}
```

- 组内 `algorithm` 优先于全局值。`layers` 选保留量化的层，`skip_layers` 在其中排除；
  `enabled: false` 只用于不含路由专家的控制组。`--only` 限制实际生成和执行的候选。
- 保护规则先于路由。按声明顺序取第一个命中组，窄范围必须写在通配组前。
  `re:` 表示正则，普通字符串为子串。`targets` 看权重名，`calibrate.args.modules` 看
  运行时模块名，两者不能互抄。核对融合 `gate_up_proj`、拆分专家和 `language_model.` 前缀。
- 命中为零就停止；计数非零也要检查层集合和保护层。分片导出会拆开融合专家，
  `group_hits` 与 `quantized_tensors` 的单位可能不同。先按层和投影对账再判断是否漏量化。

## 2. 准备基线和数据

1. 按 [本地流水线](references/pipeline.md) 把文本、对话或本地多模态样本制成
   `calibration/ptq_data.jsonl`。统计来源，缺项时才从指定补充源抽样。
   图文任务必须验证图片、占位符及展开长度；纯文本任务不强制图片。
2. 按 [指标与评测](references/metrics.md) 固定验证样本、tokenizer、采样种子、
   评测上下文、top-k、设备及推理参数。校准、KL 验证、下游验证和 holdout 样本互斥。
   测试专用数据不得用于采集 Hessian 或挑层。
3. **先测本次 BF16 下游基线**，核对每项任务的指标方向、单位、样本数和 `allowed_drop`；
   可复用经校验的同协议本地结果。分数本身不能推导允许掉点。没有预算只报差值。
4. 建立 BF16 参考缓存，再独立执行 `score --bf16`。每个样本 `fkl` 和 `top1_flip`
   必须为零。自比失败、公开运行时不支持该模型或格式时停止，并记录可复现的错误。

### 2.1 允许的数据集和取数规则

- [数据集清单](../../dataset/README.md)区分仓库样例、外部数据和生成脚本。先做来源统计，
  按工作负载给代码 Agent、STEM、科学、数学、逻辑、知识问答、图文分别留配额。综合校准时
  若某一来源超过 20%，先检查是否挤占其他目标领域；明确的专项配比按用户要求另记。
- 长代码轨迹可能只有少数几行却占据绝大部分 token。分别核对原始行、成品行、token 数、
  有图行数和展开长度。缺图、缺领域、混源后只读前缀都要先纠正。图文校准必须有有效图片，
  纯文本 KL 不能代表视觉能力。
- KL 可用独立的工具调用轨迹、科学与数学推理文本等。按 `(source,id)` 固定，不从保留题回抽。
  下游可以选择 ARC-Easy 开发样本、本地问答或已缓存的单项任务。公开复核可选
  ARC-Challenge、MMLU-Pro、Apex、Pencil、MRCR、AA-LCR、CritPt。
  见[评分协议及许可](../../tools/autoquant/benchmarks/README.md#dataset-inventory)。
  单字母测量不是榜单；相似度不是准确率；只生成、未取得正式判分的任务不得算作通过。

### 2.2 跑量化的规则

1. 先用适中 `ctx` 对照算法，长上下文任务掉点再放大；`--ctx` 必须与 `max_seq_length` 一致。
   `whole` 保持单行，`chunked` 切纯文本，`mixed` 拼同源短文本。截断只在用户同意后显式启用。
   `max_tokens_per_module`、`rows_per_expert`、`expert_quota` 与 `row_stride` 控制采集成本；
   上限为 0 表示不靠该条件提前停，不保证每个专家样本充分。
2. 单机 `mp`，TP 和并发按授权显存确定。先检查 GPU、磁盘、H 和临时分片空间。
   H 占用不等于 KV 缓存预算；OOM 先区分权重、H、激活、KV。先调并发或分块，
   不擅自缩短打分上下文。只清理自己的失败作业，不修改其他用户进程。
3. 图文任务在预检和正式执行都传 `--require-images`。确认图片、占位符、必要的
   `image_embeds`、H 和分片存在。`num_samples` 为 0 或最终行数，不用旧模板里的前缀数量。
4. 缓存按模型、数据、采集参数和运行环境绑定。只改算法参数时先核对 `cache_dir`；
   修改来源、长度或 H 采集策略后必须检查新键，不能手工指回旧统计。相同输入才 `--resume`。
   默认 GPTQ 意外回退次数为 0；有回退先查 H 的命名、样本和正定性，再决定是否要重新采集。

## 3. 设计、执行、筛选

1. 从 [示例 spec](../../tools/autoquant/quant/search.example.yaml) 派生 `RUN_DIR/spec.yaml`。
   先跑锚点和一个只改变单项的对照；确认能正确加载、输出和区分后再扩大搜索。
   预算包括消融、逐层扫描和组合复验；不要默认执行全部变体。
2. 按 [搜索方法](references/algorithms.md) 先测逐层及模块敏感性。固定专家配方比较
   Linear，优先保留 MXFP8 覆盖。跳层时给出配对变化及本机性能代价。
   专家使用分块 FP8，同层 gate、up、down 必须使用同一方案；通过算法、数据和
   块 scale 做对照，默认模板不使用 `fallback_layers`。
3. 运行 `genconfig.py --list` 检查实际命中，再生成选定 YAML；`run_ptq.py --dry-run`
   通过后才提交本地量化。确认 `manifest.json` 中的分组、回退层和 GPTQ 回退计数。
   不能把仅有配置、缓存或部分分片的候选送去打分。
4. 对 `quantized` 候选运行 `kl_score.py score`；用 `report.py --baseline <anchor> --per-source`
   和 `gen_sensitivity.py` 比较同来源、同样本的 `fkl` 与
   `ent_w_top1_flip`。两个指标都越小越好。尾部质量超限则增大 `--k`，重建参考、自比和对照。
   可排序但分不清时增加验证样本并重测基线，
   或送下游比较；不要给两个指标编造固定换算系数。
5. 在同一协议下评测入围者，运行 `track.py` 检查每项掉点。只从验证结果提出下一轮假设。
   若有独立保留集，搜索开始即建空目录 `RUN_DIR/holdout` 启用双重准入。按
   `validation_verdict` 锁定唯一方案及 `ckpt_id` 后才测 BF16 和该方案，结果写到该目录，
   再对原 `RUN_DIR` 运行 `track.py`。保留集仅用于一次最终复核。

### 3.1 QDQ emulation 打分

在同一终端固定 `MODEL`、`RUN_DIR`、`SAVE_ROOT`、`TP`、`K` 和已分词的 `val.jsonl`。
先准备独立下游基线。下面分步执行，每步检查成功再推进，不能在预检模式运行。

```bash
J=tools/autoquant/judger
opts=(--run-dir "$RUN_DIR" --val "$RUN_DIR/val.jsonl" --tp "$TP" --k "$K" --max-num-seqs 1)
python3 "$J/kl_score.py" ref --model "$MODEL" "${opts[@]}"
python3 "$J/kl_score.py" score --bf16 --model "$MODEL" "${opts[@]}"
# 仅限已导出且运行时支持目标 Linear 仿真的候选。
kernels=(--linear-backend emulation --mxfp8-linear-qdq)
python3 "$J/kl_score.py" score --name "$v" --model "$SAVE_ROOT/$v/out" "${opts[@]}" "${kernels[@]}"
python3 "$J/report.py" --kl-dir "$RUN_DIR/kl" --baseline anchor --per-source \
  --layers-of "$RUN_DIR/configs" --group linear_mxfp8
```

- `kernels` 是请求，`execution.workers` 是实际执行。只反量化 MXFP8 权重时可能是 W8A16；
  补做输入 QDQ 才是 W8A8。每个 rank 必须有实际命中。两种设置不能作为同口径正式候选混排。
- 同一份权重分别打 `linear` 和 `linear@act`，或对存在的未量化路由升降维投影打
  `@re_w` 与 `@re_wa`，把输出放在独立目录。使用 `report.py --ablation` 比较诊断增量。
  这些后缀是 `score.sh` 的输入，不是磁盘 checkpoint 名。没有匹配投影就停止该对照。
- 按[指标定义](references/metrics.md)读 `fkl`、`ent_w_top1_flip` 及配对 t 值；
  `rkl`、`jsd`、`fkl_formula_err`、`nll_cov`、`ppl_cov` 和 `coverage` 只用来诊断。
  高熵位置权重较大。严禁跨来源比较绝对 KL 或把 `|t|<2` 当作确定胜负。
- 连续流程、诊断命令和运行时限制见[打分器](../../tools/autoquant/judger/README.md)。
  下游用同一候选的相同 kernel 参数；任何切换都需重新核对基线和对照。

## 4. 进度、失败和交付

配置文件名、变体名、状态目录、KL 文件后缀、评测目录及 checkpoint 父目录必须一致。
量化完成后，每次阶段变化都调用 [expctl.py](../../tools/autoquant/expctl.py)。
`--note` 写清选择依据、异常或下一个待确认的问题；
它同时追加到 `WORK_DIR/MEMORY.md`。不要手工覆盖整个交接文件。

```bash
ctl=(python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR")
"${ctl[@]}" set "$v" --stage scoring --ckpt "$SAVE_ROOT/$v/out"
# 在实际打分成功后：
"${ctl[@]}" set "$v" --stage scored --kl "$RUN_DIR/kl/kl_$v.json" --note "$decision"
# 仅对入围者：
"${ctl[@]}" set "$v" --stage evaluating
# 正式验证执行成功后，尚未判定是否过线：
"${ctl[@]}" set "$v" --stage done --eval "$RUN_DIR/eval/$v/metrics.json" --note "$eval_note"
python3 tools/autoquant/track.py --run-dir "$RUN_DIR"
```

- 命令失败时执行 `"${ctl[@]}" set "$v" --stage failed --note "$reason"`，记录原因，
  不把运行失败当低分。只在输入未变且错误可恢复时用 `run_ptq.py --resume`。
- 达到约束、候选/时间预算耗尽或关键前提缺失时停止。只有通过全部必选任务的候选才可推荐。
- 输出 `report.md`、`summary.json`。对选中的合格正式候选执行
  `"${ctl[@]}" card "$v" --note "$evidence"`，生成 `RUN_DIR/<variant>/model_card.md`；
  复用外部基线时一并传 `--baseline-json`。在 `$evidence` 中写明实测性能、跳层理由、
  复现命令和限制。没有合格者明确写“未达标”或“尚未判定”。不自动发布模型或数据。
