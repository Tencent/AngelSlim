# AutoQuant 量化搜索 Prompt

所有任务都使用 [quant-search](../../skills/quant-search/SKILL.md)。
复制「通用模板」填写参数，或用文末的 HY4 Flash 示例替换路径和预算，两段选一段即可。

## 通用模板

请读取本仓库 `skills/quant-search/SKILL.md`，按其中的流程，为实验组 `{group}`
搜索量化策略。请从仓库根目录运行已有 CLI，不依赖额外的 Agent 服务。

**输入**（运行前替换花括号；可选项不用时留空）：

- AngelSlim 根目录：`{angelslim_repo}`
- 本地实验根目录：`{work_dir}`（可选，默认 `<angelslim_repo>/runs`；共享源码目录建议另选本机盘）
- 本地 BF16 HF 模型（含 tokenizer）：`{model_path}`
- 量化模板：`{template}`（优先指定 `configs/` 下的完整 PTQ YAML；未指定时根据架构和权重索引选择）
- 目标精度和必须保留的模块：`{precision_constraints}`（可选；未指定则遵循所选模板）
- 专家回退格式和层数/比例上限：`{fallback_policy}`（仅适用于支持回退的 MoE 模板；
  未指定时按模型规则，不将一个模型的预算套用到其他模型）
- 校准 JSONL：`{calib_path}`（无数据算法可留空）；补充来源（可选）：`{extra_calib_path}`
- 允许尝试的校准来源配额和种子（可选）：`{calib_mix}`、`{calib_seed}`
- 校准长度、预处理模式与超长文本策略（可选）：`{ctx}`、`{mode}`、`{truncate}`
  （`whole` / `chunked` / `mixed`；默认不截断，只有明确授权才用 `head` / `keep-tail`）
- vLLM Hessian 采集上限（可选）：`{max_tokens_per_module}`、`{rows_per_expert}`（后者仅专家）
- 校准是否要求图文样本：`{require_images}`（仅支持图文校准的模型）
- 独立 KL 验证 JSONL：`{validation_path}`
- 下游任务、指标和每项允许掉点：`{benchmark_yaml}`
- 选型后独立复核的任务与预算（可选）：`{holdout_yaml}`
- 已有可比 BF16 结果（可选）：`{baseline_json}`
- GPU 范围、TP 和本次最多运行的候选数：`{devices}`、`{tp_size}`、`{max_variants}`
- 运行模式：`{preflight_or_search}`（`preflight` 只准备、生成和预检，不启动 GPU）

**搜索要求**：

1. 根据模型配置和权重索引选适配器，说明模型类型、实际分组和模板来源。
   - **Linear**：按 `layer_id` 固定投影逐层排除，按 `layer_type` 固定层号逐类排除，
     分开报告相对全覆盖锚点的配对差。优先保留覆盖，确需跳过则复测组合并报告性能代价。
   - **路由专家**：精度达标就保持目标位宽，不做回退。未达标时先调整算法、校准数据或
     尝试支持的 scale 搜索。模板支持且确需回退时按整层执行。比例按实际可量化的主干
     专家层数向下取整，同时满足模型和用户的限制。
     Dense 模型跳过此项。
2. 复制选定模板到 `RUN_DIR/configs/<variant>.yaml`，填写本地模型、数据、资源与保存路径；
   在副本中添加或调整算法，不改仓库模板。需要批量展开或逐层扫描时才写 `RUN_DIR/spec.yaml`。
   仅在所选流水线支持的搜索空间内试验。自行验证算法和参数，一次改变一组变量。
   任何不支持的配置要提前报告，不得悄悄换精度或算法。
3. 按预检的 `inputs.collector`、`collect_hessian` 和 `collect_moe_stats` 采集。Dense GPTQ
   不要专家统计；需要静态输入比例的专家即使用 RTN 也要采峰值。无数据配方跳过校准。按来源、长度和图文覆盖
   决定是否补样。`prepare.py --ctx` 与 `dataset.max_seq_length` 一致，`--mode`、
   `--truncate` 只用于预处理；H 上限放在 `compression.calibrate.args`。记录实际配额和采集参数。
4. 搜索模式先取得本次 BF16 下游基线并确认预算，建立 KL 参考并执行自比。检查导出与 `ckpt_id`，
   按来源配对比较前向 KL 和参考熵加权的 top-1 翻转率，核对实际后端、激活精度和尾部风险。
   入围者须跑完全部约定的验证任务。掉点时先记录原因假设，再在预算内改配方或校准条件；
   改输入使用新变体，重做预检并核对采集缓存键。命令失败记 `failed` 和原因，不当作低分。
5. 校准、KL 验证、下游验证和 holdout 数据互斥。若有独立复核任务，搜索开始即建空目录
   `RUN_DIR/holdout` 启用双重准入。验证全过后锁定唯一方案及 `ckpt_id`，
   仅对 BF16 与该方案评测保留集，写入该目录。对原 `RUN_DIR`
   重跑 `track.py`。保留集不论成败都不得回流调参、挑层、校准或重选。

**交付约定**：

- `WORK_DIR` 使用上述实验根目录，`RUN_DIR=<WORK_DIR>/{group}`，
  `SAVE_ROOT=<RUN_DIR>/checkpoints`。名称在全流程保持一致。
- 配置放 `RUN_DIR/configs/`，权重放 `SAVE_ROOT/<variant>/out/`，KL 放 `RUN_DIR/kl/`，
  下游分数放 `RUN_DIR/eval/<variant>/metrics.json`。
- 阶段切换调用 `python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR" set "$v" --stage <stage> --note <说明>`。
  `run_ptq.py` 已处理量化阶段；记录选择依据、失败原因、待确认问题，便于从 `WORK_DIR/MEMORY.md` 接续。
- `done` 只表示验证执行完成。以 `track.py` 的 `report.md`、`summary.json` 为准，仅全部必选项
  （含约定的 holdout）通过、列入 `eligible` 的正式候选可用 `expctl.py card` 生成本地卡片。
- 给出真实执行范围、未验证的假设、推荐配置及其产物、逐项掉点和复现方法。
  没有通过全部约束的候选时，明确说明最接近的方案还差什么。不要自动发布任何产物。

## HY4 示例：MXFP8 Linear + 分块 FP8 路由专家

以下示例对应 [HY4 Flash 模板](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml)。
如果输入是非 Flash 的 `HYV4VLForConditionalGeneration`，请改用
[纯文本模板](../../configs/Hy4/ptq/mixed/Hy4_autoquant_fp8.yaml) 和 [对应的运行参数](README.md#hy-v4-vl-text-only)。

```text
请从 AngelSlim 仓库根目录执行，按 skills/quant-search/SKILL.md 的流程及第 2 节的 HY4 Flash 约束，
参照 configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml 的精度组合，
为实验组 hy4-flash-fp8 搜索量化策略。

Linear 按 MXFP8 量化，包含模板命中的共享专家投影。固定路由专家配方，先看逐层敏感性，
能多量化就多量化。确实要跳过某层或投影，请列出层号、精度收益和实测性能代价。
路由专家按 128×128 分块 FP8 量化，同一主干层全部专家的 gate、up、down 使用同一方案。
固定专家格式和覆盖，比较算法或块 scale。第 0 层、视觉塔、路由器和输出头保留原精度。

模型：/models/hy4-flash-bf16，含 tokenizer 和图像处理器。
工作目录：WORK_DIR=/data/runs，RUN_DIR=/data/runs/hy4-flash-fp8，产物均保存在本机。
校准：/data/calib/main.jsonl，图片在同级 images/。检查数学、代码、逻辑、科学和图文覆盖，
缺项只从 /data/calib/extra.jsonl 补。首轮用 ctx=16384、mode=chunked、seed=0，
保留完整图文行。预检和正式量化均要求 --require-images，缺图或超限先停下报告。
KL 验证：/data/eval/kl.jsonl。下游验证：/data/eval/dev.yaml。独立复核：/data/eval/holdout.yaml。
各份数据互斥。两份任务 YAML 中每项均按 scale: 100、allowed_drop: 2.0 执行，
即相对本次 BF16 每项最多掉 2 个百分点；若文件与要求冲突，先确认再跑。
资源：本机 GPU 0–7，TP=8；search 模式，最多 12 个候选，消融和组合复验都计入预算。

把上述 Flash 模板复制为 RUN_DIR/configs/anchor.yaml 和 linear_rtn.yaml，分别填写同名保存目录。
前者保留模板算法，后者只把 compression.quantization.config_groups.linear_mxfp8.algorithm 改为 rtn。
此任务要求图文校准，至少保留一组需要 Hessian 的投影；无数据方案不符合本次约束。
核对目标命中、校准需求和资源后，测本次 BF16 基线，KL 自比逐条为零后才比较候选。
在支持的范围内自行选择 RTN、GPTQ 和专家块 scale 搜索，一次只改一个变量。
按前向 KL 和熵加权 top-1 翻转率筛选，再看逐项下游掉点；记录实际内核，区分仿真与原生执行。
搜索开始前建立 holdout/，开发集全部过线后只锁定一个候选复核，不用复核结果重选。
用 tools/autoquant/expctl.py 记录每轮依据，最后用 tools/autoquant/track.py 汇总。
交付配方、覆盖与回退层、逐项成绩和复现命令；未达标说明差距，不自动发布。
```
