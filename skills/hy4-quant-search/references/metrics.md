# 比较口径与本地评测

## 两种基线不能混用

- **BF16 基座**：每个实验组使用同一个未量化 checkpoint。先用 `benchmarks/run.py --baseline`
  写 `baseline/metrics.json`，用 `judger/kl_score.py ref` 生成
  `baseline/ref/ref.npz`。两者用途不同。
- **量化锚点**：例如 `anchor`，是待消融的已量化候选。`judger/report.py --baseline anchor`
  比较各候选相对它的逐样本指标变化，不能用这个参数替代 BF16 下游基线。

## KL 与翻转率

`judger/build_val_set.py --input <source>=<path>` 可重复传入多个本地来源。使用固定种子、
每来源采样数和长度，保存 `val.jsonl`。`(source,id)` 必须唯一。当前 KL 使用纯文本
teacher forcing，不能用它证明视觉能力。将图文任务另行纳入支持它们的独立评测。

1. 用同一批 token 运行 `ref` 和 `score --bf16`。校验文件 `baseline/ref/self_check.json`
   绑定当前参考；任一样本前向 KL 或普通 top-1 翻转率非零时，先解决确定性问题。
2. 同一参考下逐个打分。固定 `--tp`、`--k`、序列和批处理限制、种子和引擎版本。
   候选之间还须固定 kernel 选项，如 `--moe-backend` 和 `--linear-backend`。
   同时核对每个 rank 的 `execution.workers`、激活精度与 `swiglu_limits`。`auto` 不保证
   选到同一个后端。切换后端或精度语义时另开实验，仿真结果不能声称是部署精度。
3. 检查 `ref_tail`、`cand_tail`。这里把两侧 top-k 支持集合并，缺失 token 均分本侧
   尾部质量后归一化，并非全词表精确 KL。任一样本任一侧平均尾部超过 `--max-tail`
   （默认 0.10），结果只供诊断，不能挑层、排序或入选。增大 k，重建参考并重跑自比和对照。
   Top-1 分数并列时取已返回 token 中较小的 ID。提高统计分辨率要增加独立样本。
4. `fkl = mean_t KL(p_BF16 || p_candidate)`；
   `ent_w_top1_flip = sum_t(H_BF16 * flip) / sum_t(H_BF16)`。
   **参考熵越高，该位置权重越大**。两者都越小越好。`jsd`、`rkl`、`top1_flip` 辅助排查异常。
5. 先按来源比较，再看整体。配对差为候选减锚点，`t = mean(diff)/(std(diff)/sqrt(n))`。
   `|t| < 2` 视为证据不足的经验规则；样本过少或方差为零时不要依据 t 宣布胜出。
   多次挑层应在独立样本上复核，不能把相关指标当作多份独立证据。
   优先实测两项指标都不被其他候选压过的方案；若排序冲突，按目标任务实测裁决。

### 如何读诊断列

完整定义见[共享指标说明](../../quant-search/references/metrics.md)。`samples` 按 `(source,id)`
保存，`positions` 为输入长度减一；`mean` 和 `mean_<source>` 都是样本等权。
不要跨来源比较绝对值。每个新基座先做自比，再用已知有差异的一对候选标定配对标准误。

- `fkl_stable` 用同一并集重算前向 KL。`fkl_formula_err` 大时先查数值实现；
  与 `ref_tail` / `cand_tail` 代表的截断误差分开处理。
- `rkl`、`jsd` 与 `ent_ref` 看分布是否异常，`top1_flip` 与熵加权翻转率一起看。
  增大 k 不能代替增加独立样本，不能把多个相关指标同向当成多次独立验证。
- `nll` / `nll_ref` 的未命中目标用尾部均分估计。只在两边都命中的位置比较
  `nll_cov` / `nll_ref_cov` 和 `dnll`，同时报告 `coverage`、`target_in_topk`、
  `covered_positions` 和 `covered_samples`。无共同覆盖用 `null`，不是完美分数。
- `ppl`、`ppl_ref`、`ppl_cov`、`ppl_ref_cov` 是对应平均 NLL 的指数。
  这些是排查异常的辅助证据，不能替代两项主指标或实际评测。

### 分开测权重与激活

仅在真实存在 `routed_expert_up_proj` 和 `routed_expert_down_proj` 且它们保持 BF16 时，
可在新进程用 `--routed-expert-mxfp8 w` 仅舍入权重，或用 `wa` 追加输入舍入。
固定其他配置，比较 `w − 原始对照` 与 `wa − w`。MXFP8 Linear 则在同一仿真后端对照
`--mxfp8-linear-qdq` 开关。每个 TP rank 核对投影命中与实际执行；不能按别的模型猜层数。
使用新名字和单独目录，`report.py --ablation` 只给同一磁盘权重的配对诊断，
不进正式排序或模型卡。找不到目标时报告不适用，不得把空操作当作零损失。

## 下游准入

在同一份任务 YAML 中声明每个任务的精确 `metric`、`scale` 和可选 `allowed_drop`。
`data_path` 指向本地 `prompt/answer` JSONL 时用生成式精确匹配；不填时使用已准备好的
`lm_eval` 单项任务名及其真实指标键。数学等价、结构校验或专业判题任务不能冒充通用精确匹配。
任务版本、样本、解码参数、few-shot、聊天模板和指标尺度必须一致。

- `scale: 100` 时，原始准确率乘以 100，预算单位为百分点。
  越高越好时要求 `candidate >= baseline - allowed_drop`；越低越好时要求
  `candidate <= baseline + allowed_drop`。以上只是判定公式，不是默认预算。
- 运行 `python3 tools/autoquant/track.py --run-dir "$RUN_DIR"`；已有可比基线可显式传
  `--baseline-json <path>`。查看 `summary.json` 的 `eligible`、逐任务分数、变化和原因。
  缺少预算或结果为 `unassessed`，协议或身份不匹配为 `incomparable`，都不能算作通过。
- 尽量保留目标精度及吞吐，在全部必选项通过的方案中推荐。没有可比结论时，
  记录尚缺的验证步骤。复测需沿用预先约定的抽样及聚合规则，不能事后选最高分。

## 本地模型卡

把 `model_card.md` 写到选中候选的运行目录。至少包含：模型与代码版本、模板和变体、
校准组成和指纹、实际分组命中及回退、敏感性证据、推理后端及硬件、KL 和下游各项
基线/实测/预算、性能与限制、复现命令、配置和 checkpoint 路径。
仅保存必要的摘要，不附原始题目、回答、图片或机器凭证。
