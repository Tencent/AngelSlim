# 同口径比较

## 打分器字段与公式

参考记作 P，候选记作 Q。同一个样本使用完全相同的 `input_ids`，不让两边自由续写。
vLLM 返回的首位置没有预测。删掉该行后，打分数组第 0 行对齐 `input_ids[1]`，
最后一行对齐最后一个真实 token。`positions` 应为输入 token 数减一。
`samples` 逐样本保存 `source`、`id` 和指标；`mean` 与 `mean_<来源>` 都是样本等权，
不是把长轨迹的 token 总数当作话语权。

### 散度和翻转

两侧各取自身 top-k。散度在两侧 ID 并集上计算：一侧没报出的 ID 均分该侧剩余概率，
再逐位置归一化为 p、q。这是近似值。`ref_tail` / `cand_tail` 是归一化前各自漏掉的
概率质量在该样本内的平均值。首位置、额外返回的非 top-k 目标不能挤进比较。

- `fkl = mean_t Σ p(log p − log q)`：原本有质量、量化后丢失的部分贡献大。
- `rkl = mean_t Σ q(log q − log p)`：检查另一方向是否异常。`jsd` 是两侧到
  `m=(p+q)/2` 的 KL 均值。三者都是先算每个预测位置，再平均，不是对平均分布做 KL。
- `fkl_stable`：在相同支持集上逐项计算 `p log(p/q) − p + q`，用 `log1p` / `expm1`
  减轻相近分布的抵消误差。`fkl_formula_err = abs(fkl_stable − fkl)` 检查数值计算，
  不是尾部截断误差。差值异常先查数据和算法，不直接归因为量化掉点。
- `top1_flip`：逐位置第一候选不同的比例。`ent_ref`：参考熵 `H_t=−Σp log p` 的平均。
  `ent_w_top1_flip = Σ H_t · flip_t / Σ H_t`。它按高熵位置加权，**不是置信度加权**，
  也不是选择题错误率。两个主指标不同向时，分别报告，不自行合成一个分数。

### 目标似然、覆盖和缺失值

- `nll` / `nll_ref`：候选 / 参考的逐目标负对数似然（自然对数）。命中用该侧原始
  logprob。未命中时将该侧尾部质量均分给词表其余 `V−k` 个 ID；不是均分给 KL 并集。
  这种近似可能放大 NLL，因此全位置似然只作诊断。
- `target_in_topk`：目标在参考 top-k 中的比率。`coverage`：两侧都覆盖真实目标的位置比率。
  `covered_positions` 是该样本共同命中的位置数，`covered_samples` 是汇总中有共同命中的样本数。
- `nll_cov` / `nll_ref_cov`：仅在上述交集上计算两侧 NLL。
  `dnll = nll_cov − nll_ref_cov`，正值表示候选变差。每个候选的覆盖集可能不同，
  必须同时看 `coverage`，不能把不同子集的轻微差异当成精度提升。
- `ppl`、`ppl_ref`、`ppl_cov`、`ppl_ref_cov` 分别对相应 NLL 取指数。汇总先平均 NLL
  再取指数，不平均各条 PPL。没有共同命中时该样本的覆盖似然为 `null`，不填 0；
  计算覆盖似然均值时排除它，计算覆盖比例仍包含它。整组都缺失则报告 `n/a`。

## 选型与复核

1. 校准、KL 验证、下游测试使用互斥样本。固定参考模型和 tokenizer、token 序列、
   TP、上下文、top-k、批次和后端选项。`ref` 后再次独立运行 `score --bf16`。
   `fkl` 或 `top1_flip` 非零，或参考过期时不能进行候选排序。
   首字母等短答任务先在训练样本上检查格式、标签和输出分布；若基线接近随机或总答
   同一个选项，先诊断模板。更改模板要另开实验，不能根据保留集调整。
2. `fkl` 是逐预测位置的前向 KL。`ent_w_top1_flip` 用参考分布的熵作权重，
   权重较大的是高熵位置。两者越低越好。检查 `ref_tail` 和 `cand_tail`：
   对返回的 token，logprob 相同按较小 token ID 优先。任一样本任一侧的平均尾部质量
   超过预先固定的 `--max-tail`（默认 0.10），`quality.rankable` 为假。仅可诊断，
   不得排序、挑层或生成合格卡片。增大 `--k` 并重建参考、自比和候选打分。
3. 用 `report.py --baseline <量化锚点> --per-source` 做配对比较。
   这里的锚点不是下游 BF16 基线。差值是候选减锚点，按 `(source, id)` 对齐。
   `t = mean(d) / (std(d) / sqrt(n))`，使用样本标准差。`|t| < 2` 只能视为证据不足的
   经验规则；小样本或零方差需复验。重做一次有已知差异的对照以标定约两倍标准误的
   分辨率。提高 k 主要改变截断偏差，不能代替增加独立样本。多个指标高度相关，
   扫多组、多层没有自动校正多重比较，不把同向变化当作多份独立证据。
   用 [gen_sensitivity.py](../../../tools/autoquant/judger/gen_sensitivity.py) 汇总各模型的逐层扫描结果。
4. 下游评测用同一份 YAML、指标方向、`scale`、样本和解码参数。
   高分优先要求 `candidate >= baseline - allowed_drop`，低分优先则反向。
   `scale: 100` 将原始比例变为百分点。`allowed_drop: null` 表示只报告差值。
5. `track.py` 的 `eligible` 才是过线候选。缺结果、协议不一致、缺预算或执行失败
   分别记录原因，不能当作零分或通过。以相同设备上的实测延迟、吞吐和覆盖率做最终取舍。
   若有独立保留集，先锁定唯一方案；将 BF16 和该方案的最终评测写到
   `--run-dir "$RUN_DIR/holdout"`，再对原 `RUN_DIR` 运行 `track.py`。存在 `holdout/`
   时两组任务都通过才能入选。整套样本指纹相同会被拒绝，部分重叠需在准备数据时排除。

公开保留集用 [adapters/prepare.py](../../../tools/autoquant/benchmarks/adapters/prepare.py)
准备。数据和模型输出不要提交进仓库。来源、许可证和命令见
[下游 README](../../../tools/autoquant/benchmarks/README.md#public-holdout-adapters)。

- Apex 2025 的 `math_boxed` 是有限算术判分，不等同官方；仅限符合非商业许可的用途。
- Pencil 单轮用 `pencil --board` 和 `grader: pencil_board`，由 `ppbench` 在本地回放终局。
  `json_equal` 只比较动作串，不能作为棋盘准入分数。
- MRCR 用 `grader: mrcr`。按原样匹配前缀，再算相似度；分 needle、分词口径和长度桶报告。
  渲染一次；禁止重套模板、截断或按换行提前停止。HF 桶不是 `o200k_base` 桶。
- AA-LCR 与 CritPt 用 [generate.py](../../../tools/autoquant/benchmarks/generate.py)
  本地生成，不执行答案、不自动上传或判分。`length` 表示输出触顶；未判分不算通过。
  若是必选任务，在取得外部结果前只能报告局部验证，不能用占位分数或删任务准入。

详见 [打分器](../../../tools/autoquant/judger/README.md) 与
[下游任务格式](../../../tools/autoquant/benchmarks/README.md)。内核自动选择受设备和环境影响；
同一命令行不代表实际后端相同。`kernels` 是请求值，`execution.workers` 才是各个
TP rank 上的实际加载记录。即使同为 `auto`，KL 用 EMULATION W4A4、下游用 MARLIN W4A16
也会判为 `incomparable`。静态和逐 token 仿真必须分组，不能混排。仅用 HF 测得的分数
不能证明与 vLLM KL 同口径。缺少执行记录的旧结果须重跑。

## 权重和激活对照

见 [QDQ 命令与适用限制](../../../tools/autoquant/judger/QDQ.md)。
同一磁盘权重的运行时探针可用 `report.py --ablation --baseline ... --per-source`；
`w − base` 估算权重扰动，`wa − w` 估算在此权重基础上追加激活舍入的影响。
只在同一来源、同一模型和同一实际后端上做这一项差分。投影探针只诊断，不给 `frontier`，
不能凭探针结果出卡。用实际导出的完整候选重新跑 KL 和下游。
