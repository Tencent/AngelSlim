# 选择校准与执行路径

从仓库根目录运行 `tools/autoquant/quant/` 中的命令。`base.model_path`、
`base.dataset.data_path` 和 `base.save_root` 相对 spec；模板可相对 spec 或仓库根目录。
`--model`、`--template`、`--data` 和 `--save-root` 优先。使用本地、可信、未量化的 HF 输入。

## YAML 到执行的四个阶段

1. **数据**：按指定 tokenizer 和来源生成 `calibration/ptq_data.jsonl`。已有成品可不重渲染，
   但仍须验行数、长度、来源、图片和摘要。明确无数据的算法才省略整个步骤。
2. **图像特征**：仅在模板、模型和数据支持时，由生产器在校准前准备。纯文本模式不运行
   视觉塔。要求带图时缺少本地图片、占位不匹配、超出视觉预算或只有纯文本都要停止。
3. **校准**：按下节判断采集器。数据、特征或引用分片不完整时不能发布缓存。不要手工
   填 `stats_dir`、`hessian_dir`，也不要用假权重跳过加载。原生 HF 校准在转换作业内。
4. **量化和收尾**：从 BF16 读取分片，按路由量化，先审计分片再 finalize。核对输出
   `config.json`、权重索引、实际文件、scale 和专家层集合。重新加载才算执行验证。
   只有分片没有元数据不是完整模型；不要拼凑别的实验的 `config.json`。

### 写配置前逐项核对

- `global.save_path` 由生成器填为 `<save_root>/<variant>`，真实 checkpoint 在其 `out/`。
  名称必须与 YAML 文件名、状态、KL 和评测目录一致。源模型、保存目录不得互相嵌套。
- `model.name` 来自模板，`model.model_path` 指向真实 HF 目录。对照架构、主干深度、
  融合专家布局和 draft 命名空间。别改名绕开不匹配，也不要把已量化产物当作 BF16 输入。
- `dataset` 用准备好的数据路径、实际 `max_seq_length` 和 `num_samples`。图文模板先验
  processor；原生 HF 入口只使用支持的文本数据集。采样、截断和拼接由预处理命令完成。
- `compression.calibrate` 只给适用的分片路径。本地使用 vLLM `mp`；`tp_size` 是采集并行度，
  `max_num_seqs` 是并发，`max_num_batched_tokens` 是批量上限，`num_workers` 是转换进程数。
  不能靠增加 `num_workers` 解决单个采集进程的内存不足。
- `compression.quantization`：先审查模板 `save_name`、`ignore_layers` 和各组 `targets`，
  再核对变体覆盖后的 `algorithm`、`gptq` 和 scale 参数。先匹配保护规则，再按组顺序路由。
  vLLM 可将 `q/k/v` 或 `gate/up` 合并；Hook 要匹配运行时名，不能直接复制权重名。
  混合采集时需要 H 的模块和需要输入峰值的模块都必须命中同一采集过滤器。

### 资源和故障处理

只使用用户分配的空闲设备。先估算原始权重、量化临时张量、H、KV 和磁盘，明确每个作业
占用哪些卡，不在同一张卡上堆两个满载校准。多机和专家并行不由此入口自动调度。
按 `nvidia-smi` 与本次进程日志区分权重加载、prefill、H 和打包峰值。先降低并发或
单批 token 上限；总上下文、采集行数或模型执行口径变化时单独记实验。崩溃先保留首个
错误和已完成分片，确认自己启动的进程退出后再重试。不要按进程名批量清理。

## 先判断要采什么

- `PTQWeightOnly / mixed`：有 GPTQ 组才需要 Hessian（H）。Dense GPTQ 只采 H；
  需要静态输入 scale 的专家组还要求 `moe_expert_stats.json`。例如 Linear GPTQ 搭配
  需要输入峰值的 RTN 专家要两者。全 RTN 时，只在格式需要激活统计时采集峰值，否则跳过校准。
- `PTQ` 依原生 `need_dataset` 决定是否提供 `TextDataset`，校准与转换在同一作业内完成。
  该流水线按模板 `model.device_map` 分配设备，不接收 `base.calibrate` 或 `base.num_workers`。
- 用 `run_ptq.py --dry-run` 的 `inputs.collector`（`vllm` / `hf` / `none`）、
  `collect_hessian`、`collect_moe_stats` 核对实际路径。`none` 不需要校准文件。

## 来源、上下文与采集成本

先检查校准集各来源的样本数、token 长度和图文覆盖；缺某类能力的训练样本时，才从获准的
补充源抽样。不要使用 KL、下游验证或 holdout 样本。固定模型、验证协议和种子，逐项改变
校准条件；先在可负担的 `ctx` 上比较算法，长上下文验证确有掉点再试更大的窗口。

`prepare.py` 与 `tools/hy4_calib_data.py` 共用实现。`--src` 接收本地 JSONL（`text`、
`applied_message`、`messages` 或已渲染的 `input` + `output`）；`--dataset` 可读本地 HF
数据集或离线缓存。`--source auto|text|sft|rollout` 选解析方式，不是来源配额。
`--limit L` 限定输入前 L 条，再用 `--num-samples N --seed S` 在渲染前抽取原始行，0 全读。
对话行把可选的 `tools`、`reasoning_effort` 传给模板。输出保留 `id`、`source`、
`applied_message` 和 `images`；来源依次取 `source`、`data_source`、`topic` 或数据集/文件名。

### `--ctx` 和 `--mode`

`--ctx`（别名 `--max-length`）与 spec 的 `base.dataset.max_seq_length` 一致。对话渲染、长度检查、切分和拼接都
用 `--hf` 的本地 tokenizer。未传 `--hf` 的默认 `whole` 只能转存已渲染文本，不检查长度。

- `whole`（默认）：一条输入对应一条输出。`chunked`：仅将每条超长纯文本均衡切成多块，
  保留头、中、尾，不跨行拼接。边界必须能解码再编码回原 token，否则报错。
- `mixed`：同来源、相邻且短于 `ctx` 的纯文本按换行拼接，整行放不下就开始下一块。
  换来源、遇长行或图片就先输出余块，末块也保留。拼后重新计数，超限则保留原行；
  `packed_ids` 可追溯到各输入行。不会为了填满窗口再切短行。
- `whole` 和 `mixed` 遇超长纯文本默认报错。仅在明确接受损失时用 `--truncate head`
  留前缀或 `--truncate keep-tail` 按 token 各留约一半首尾、舍弃中段。遇字节边界向内收，
  无法安全切分则报错。被截行记录 `truncated`，终端汇报行数。`chunked` 不接受有损截断。
  不支持按轮次或问答结构截取。图文行不拼、不切、不截；素材缺失或超限需修复源数据。

例如已允许舍弃超长文本中段时，单独准备一份对照数据：

```bash
python3 tools/autoquant/quant/prepare.py --src "$CALIB" --hf "$MODEL" \
  --ctx 2048 --mode mixed --truncate keep-tail --seed 0 \
  --out "$RUN_DIR/calibration/packed.jsonl"
```

### 配额与预检

多来源分别渲染，再用 `mix_calib_quota.py -c <mix.yaml> --out <path>` 按**输出行**配额交错
混合，示例见 [来源配置](../../hy4-quant-search/references/pipeline.md)。原始行数、成品行数、
token 数不能互换。`dataset.num_samples` 设 0 或最终行数，不能只取文件前缀。
`check_calib_data.py -c <candidate.yaml>` 核对来源、长度、图片与占位符。纯文本模型的
vLLM GPTQ 每行至少 16 token，余块不足要重组；不能靠采集器跳过。仅 HY4 支持图文校准，
必须有图时在预检与实际运行都传 `--require-images`。

### H 采集上限

以下是 spec 中针对 vLLM GPTQ 的 `base` 字段示例。`--mode`、`--truncate` 只用于预处理，
不写入 dataset、量化格式或 `gptq.mode`。Dense 省略专家相关字段。

```yaml
base:
  dataset: {data_path: calibration/packed.jsonl, max_seq_length: 2048, num_samples: 0}
  calibrate:
    args: {max_tokens_per_module: 400000, rows_per_expert: 20000, expert_quota: 0.9, row_stride: 1}
```

`max_tokens_per_module` 控制共享 H 的行预算。MoE `down_proj` 按专家累计，达到
`rows_per_expert` 的专家占比满足 `expert_quota` 后整组停止。两者在批次间判断，可能超出
阈值且偏向早到的样本。相应上限设 0 表示不提前停止；`row_stride > 1` 仍会抽行。
这些参数不控制专家峰值，也不保证所有专家都有足够样本。比较实际覆盖、回退和耗时，
不要默认取消上限。此入口不支持按路由权重或 token 熵加权 H。

改变来源、预处理、`ctx` 或上限时，保存对应命令和 spec，使用新变体名；改变预处理还要
另存数据。核对 `inputs.data.sha256`、`inputs.calibrate` 和 `cache_dir`。键取决于实际数据和
配置，不直接读取预处理命令；只复用同键且通过检查的缓存，不手工指定统计目录。

## 运行和恢复

1. `genconfig.py --spec <spec.yaml> --list` 验证路由并展示分组；去掉 `--list` 后输出
   `configs/<variant>.yaml`。模板的示例路径、旧统计目录和远程调度配置不用于本地搜索。
2. `run_ptq.py -c <candidate.yaml> --dry-run` 验证实际分片和数据；
   读 `family`、`model_type`、`is_moe`、`is_vlm`、`pipeline`、`inputs.collector` 和 `formats`。
   去掉 `--dry-run` 才执行。多个 YAML 串行运行，只使用用户分配的 GPU。
3. 检查 `manifest.json` 中的导出、实际回退及 `ckpt_id`。`PTQWeightOnly` 在 finalize 前
   统计每个分片的 GPTQ → RTN 回退；默认任何回退都会阻止导出。只有明确许可才设置
   `--max-gptq-fallbacks N`。此计数与主动改变专家精度的层预算不同。
4. 相同输入和配置用 `--resume` 恢复。分片流水线复用已完成的分片；原生 HF PTQ 失败时
   重新执行整次转换。完成的模型会核对身份，变更任一输入需要新的变体名。
   vLLM 缓存位于 `SAVE_ROOT/.calibration/<key>`，键包含模型身份、数据摘要、采集参数、
   运行时版本和确定性设置（包括 `VLLM_BATCH_INVARIANT` 及显式的 `VLLM_USE_V2_MODEL_RUNNER`）。
   模型身份绑定绝对路径、配置和 tokenizer 等文件的内容。权重合计不超过 2 GiB 时
   计算 SHA-256，较大模型使用分片名、大小和修改时间，不能当作完整权重哈希。
   保持模型目录不可变；指纹规则改变后新开实验，不能改旧 `manifest.json` 强行复用。
