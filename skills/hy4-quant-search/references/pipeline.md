# 从本地数据到候选 checkpoint

所有命令从 AngelSlim 根目录执行。首次运行先设置 [README](../../../tools/autoquant/README.md)
中的路径和 TP。`RUN_DIR` 存放可追踪的实验信息，`SAVE_ROOT` 放大文件，可以位于另一块盘。

## 按覆盖缺口选校准数据

先按来源统计样本量、token 分布和图文占比，用本次敏感性和验证结果决定要补的领域。
只用获准的校准源，KL 验证、下游验证和 holdout 样本均不得混入。
[prepare.py](../../../tools/autoquant/quant/prepare.py) 的 `--src` 读本地 JSONL。
旧命令 `tools/hy4_calib_data.py` 仍然可用。

- `text`、`applied_message`：已拼好的文本。其他列名用 `--text-field`。
- `messages`：角色和内容的列表，使用 `--hf` 指定的本地 tokenizer 的 chat template，
  同时传递可选的 `tools` 和 `reasoning_effort`。
- `input`、`output`：已渲染的 prompt 和续写，原样拼接。用 `--source rollout` 强制选择。
- 图文：按占位符顺序提供 `images` 文件名列表，或在消息中提供 `image` 类型的本地路径。
  相对路径从 `--images-root` 或输入文件目录解析。只接受本地素材；不会请求图片 URL。
  提供的模板需要模型支持 HY4 图像占位符，预处理不会猜测缺失标记。

`--source auto|text|sft|rollout` 只选择解析方式。可用 `--limit L` 先限制输入前 L 条。
`--num-samples N --seed S` 控制采样的
**原始行数**；0 表示全读。输出含 `applied_message`、`images`、`source`、`id`；来源依次取
`source`、`data_source`、`topic` 或数据集/文件名。图片以内容摘要命名放在 JSONL 同级
`images/`。所有模式都保持图文整行，不截断或拼接；缺图、超限需修复输入或拆成完整对话。
预处理不计算视觉展开长度，必须再用 `check_calib_data.py` 验证占位符、图片数和视觉预算。

### 上下文与模式是一组对照条件

`--ctx`（别名 `--max-length`）与 spec 的 `base.dataset.max_seq_length` 一致。始终传本地 `--hf` 校验长度。
控制成本时先用较小窗口比较算法；长上下文验证确有掉点再试更大 `ctx`。固定评测上下文。
以下 `--mode` 是预处理参数，和量化 `mixed`、`gptq.mode` 无关。

- `whole`（默认）保留各行。`chunked` 只将每条过长纯文本均衡切分，保留中段，不跨行拼接。
- `mixed` 将相邻、同来源且短于 `ctx` 的纯文本用换行拼在一起，保留 `packed_ids`。
  按整行装入，不强行填满；遇到换源、长行、图文或文件末尾保留余块。拼后复核 token 数，
  超出则保留原行。用它对比短文本利用率和长文本覆盖，不能假定效果更好。
- `whole` / `mixed` 超长默认报错。仅明确允许损失时加 `--truncate head` 保留前缀，或
  `--truncate keep-tail` 按 token 各保留约一半首尾，舍弃中段。截断行标注 `truncated`
  并汇报数量。切口需安全解码再编码，无法保证时报错。`chunked` 不允许有损截断。
  不支持按对话轮次、问答结构截取，也不支持图像 span 跨块调度或按分数自动丢行。

例如使用示例 spec 的窗口长度准备主来源，超长文本需要保留中段时用 `chunked`：

```bash
CTX=16384
python3 tools/autoquant/quant/prepare.py --src "$CALIB" --hf "$MODEL" --ctx "$CTX" \
  --mode chunked --seed 0 --out "$RUN_DIR/calibration/main.jsonl"
```

可选：`--dataset` 代替 `--src`，读取 Hugging Face `save_to_disk` 目录或缓存中的数据集。
如果确实需要联网准备公开数据，需用户同意后在独立准备步骤解除离线设置，并显式传
`--allow-download --revision <revision>`。校准与评测阶段保持离线。不使用测试专用数据。

```bash
python3 tools/autoquant/quant/prepare.py --dataset "$LOCAL_DATASET" --split train \
  --hf "$MODEL" --ctx "$CTX" --mode mixed --num-samples "$N" --seed 0 \
  --out "$RUN_DIR/calibration/extra.jsonl"
```

### 多来源配额

多来源时，分别渲染后在 `RUN_DIR/calibration/mix.yaml` 设定配额。例如：

```yaml
seed: 0
picks:
  - {name: reasoning, src: main.jsonl, n: 8, where: {source: 'math*'}}
  - {name: visual, src: extra.jsonl, n: 4, where: {images: true}}
  - {name: general, src: main.jsonl, n: 8}
```

`src` 相对 `mix.yaml`。`n` 按**预处理后**的行数计，`name` 会替换输出来源标记。按声明
顺序抽取，同一源文件的同一行只取一次；`n: 0` 取全部剩余匹配行。配额不足直接失败。
各桶按占比交错，降低采集提前停止造成的来源偏差。拼接、切分后重新比较来源与长度，
不能把行数当作 token 数。需要原始行配额时，分来源在预处理前抽样。

```bash
python3 tools/autoquant/quant/mix_calib_quota.py -c "$RUN_DIR/calibration/mix.yaml" \
  --out "$RUN_DIR/calibration/ptq_data.jsonl"
```

### H 采集上限

spec 的 `base.calibrate.args` 中，下列 H 预算字段仅对 vLLM GPTQ 生效。
`max_tokens_per_module` 限制共享 H 的采集行数；专家 `down_proj` 在满足
`rows_per_expert` 的专家占比达到 `expert_quota` 后
整组停止。按批次先后判断，可能超过阈值；相应上限设 0 只关闭该提前停止条件，
`row_stride > 1` 仍会抽行。检查稀疏专家的样本量和实际回退，不能把取消上限等同于覆盖完整。
预算、示例字段与适用范围见 [通用流水线](../../quant-search/references/pipeline.md)。
这些参数不控制输入峰值，不支持按路由权重或熵加权 H。

每轮只改一组变量。改变来源、`ctx` 或模式时另存校准文件，保留预处理命令和配额；
改变采集上限时另存 spec。使用新变体名并核对 `inputs.data.sha256`、`inputs.calibrate`、
`cache_dir`，按新键采集，不手工指定旧的 `hessian_dir` 或 `stats_dir`。

## 生成和执行

1. 复制 `tools/autoquant/quant/search.example.yaml` 为 `RUN_DIR/spec.yaml`。
   路径相对于 spec 所在目录，模板额外支持仓库相对路径。CLI 的 `--model`、`--data`、
   `--save-root` 覆盖 spec，生成的 YAML 中使用绝对路径。
2. `genconfig.py --spec "$RUN_DIR/spec.yaml" --list` 先解析模板、读取真实权重索引、
   检查目标路由和专家回退预算。单文件 `model.safetensors` 也可用。去掉 `--list` 才写入；
   配置不同不能重用同名变体。`--only` 后可给多个变体。
3. 确认 `dataset.num_samples` 为 0 或等于最终 JSONL 行数。明确要求图文时，在以下预检和
   正式执行都加 `--require-images`；默认允许纯文本。纯文本模型的 GPTQ 采集器会忽略
   不足 16 个 token 的行，因此先检查并重新组织这些短行。模型和数据路径必须本地可读。

   ```bash
   CFG="$RUN_DIR/configs/$v.yaml"
   python3 tools/autoquant/quant/check_calib_data.py -c "$CFG"
   python3 tools/autoquant/quant/run_ptq.py -c "$CFG" --dry-run
   ```

4. 正式执行 `python3 tools/autoquant/quant/run_ptq.py -c "$CFG"`。命令直接调用
   AngelSlim 的 `run_calibration` 和 `convert_checkpoint`，按需执行图像 embedding、
   Hessian 采集、分片量化、导出审核和 finalize。多个配置串行执行。
   同机仅在有独立 GPU 分配时并发；脚本不分配远程节点。
5. `RUN_DIR/<variant>/manifest.json` 记录来源、输入指纹、校准口径、命中数、专家层、
   GPTQ 回退原因和输出身份。`state.json` 记录阶段及路径。等待 `quantized` 后才使用
   `SAVE_ROOT/<variant>/out`，检查 `config.json`、分片索引、分组和模型加载。

## 缓存和恢复

- `SAVE_ROOT/.calibration/<key>` 由模型身份、数据内容、采集方式、参数、运行时版本和
  确定性设置（含 `VLLM_BATCH_INVARIANT` 及显式的 `VLLM_USE_V2_MODEL_RUNNER`）决定。
  仅使用已安装版本支持的选项。模型身份包括本地路径、
  配置和 tokenizer 文件内容，权重总量超过 2 GiB 时只记录分片名、大小和修改时间，
  否则使用权重内容哈希。将模型目录视为不可变输入。只有成功校准才会发布缓存。
- 只复用相同键下通过检查的缓存。按 `inputs.collect_hessian` 核验 `hessian/hessian_meta.json`
  及其引用分片。模板使用动态输入比例，`inputs.collect_moe_stats` 应为假；全 RTN
  不校准。GPTQ 采集器的 `modules` 要包含目标的融合别名和 `linear_gate`。
- 中断后用 `run_ptq.py --resume -c "$CFG"`。相同输入可以续跑已完成的分片；
  如果 `ckpt_id` 已存在，重新核对产物后跳过。输入或策略变更必须新建候选。
- GPTQ 找不到 H、维度不匹配或分解失败可能退至 RTN。默认任何此类回退都阻止 finalize。
  用 manifest 定位问题；确实允许少量回退才显式指定 `--max-gptq-fallbacks N`，
  在报告里保留原因及实际数量。算法回退次数与模型的专家层覆盖分开记录。
- 失败时保留日志和失败阶段。内存不足先核对权重、H、KV 和图像的占用，调整 TP、并发或
  `max_num_batched_tokens`。修改影响数值的条件后重新校准、建立基线和可比对照。
