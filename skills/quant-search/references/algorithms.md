# 从模板定义搜索空间

`base.template` 可以是 `auto` 或已存在的量化 YAML。模板提供模型类型、格式、初始算法、
保护模块与目标路由；`variants` 只覆盖明确允许的字段。所有数字仅作语法示例。

## 先区分三层配置

1. 仓库模板定义 `compression.name`、分组、格式、目标与保护模块。修改这些结构性条件时，
   在实验目录另存模板，先保证模型适配器接受该格式。不要把初始模板当作已通过验收的模型。
2. `spec.yaml` 只接受 `base`、`variants`、可选 `linear_scan`。每个候选独立继承同一个
   `base`，不会继承上一行候选。改变校准条件时使用新 spec、数据路径和变体名。
3. `configs/<variant>.yaml` 是最终执行文件。复查实际算法以**组内覆盖**为准。
   通过 `--only` 控制提交范围，`--list` 不写文件。不要手改生成结果来制造不可复现的对照。

用锚点和单变量对照建立第一轮。第二轮只从开发数据提出假设，并写清“相对谁、只改什么、
预计哪个来源和哪个指标改变、何时停止”。保留失败对照，不删除表现差的行。

## PTQWeightOnly / mixed

`genconfig.py --list` 用导出器自身的 `Router` 统计每组命中。先看 `ignore_layers`，
再按组的声明顺序取第一个匹配。`re:` 是正则，其他字符串是子串。空组、未覆盖的部分专家、
不匹配的模型和不支持的参数都会中止。组名取自所选模板，并不固定。

```yaml
variants:
  anchor: {}
  rtn:
    groups:
      dense: {algorithm: rtn}
  damped:
    groups:
      dense: {algorithm: gptq, gptq: {damp: 0.1}}
  skip:
    groups:
      dense: {skip_layers: [1, 3]}
linear_scan: {anchor: anchor, group: dense, layers: all}
```

这里的 `dense` 是 Qwen3 Dense 默认模板的组名。`layers` 表示保留量化的层，
`skip_layers` 表示在其中排除的层，`skip_modules` 按投影名排除。要保留融合层内的一致性，
例如 q/k/v 或 gate/up 必须一起验证。`enabled: false` 只可关掉不含路由专家的组。
`alpha_list` 适用于受支持的块 scale 搜索，不要给 MX 或 `int8_channel` 添加。
混合搜索不复用离线 Smooth 计划，也不支持分组级 `scale_search`。

### 格式、算法与参数边界

以下是转换器支持的表示，**不是每个模型都可以任选**。`format` 写在模板，不在变体中
任意改写。以 [formats](../../../angelslim/compressor/quant/ckpt_convert/formats/__init__.py)、
[build_groups](../../../angelslim/compressor/quant/ckpt_convert/convert.py) 和适配器预检为准。

- `fp8_block`：二维 `block_size`，通常为 `[128,128]`；`scale_fmt` 选择 `float` 或 `ue8m0`。
  在可用格式上先测无搜索的控制，再单独加入 `alpha_list`。
- `int8_channel`：按输出通道缩放，不扫 `alpha_list`。
- `int4_group`：按输入通道分组，常用 `group_size: 128`。`act: none` 和 `act: fp8`
  是两种激活策略。输入宽度必须整除组宽，融合模块的策略要一致。
- `mxfp8` / `mxfp4`：32 元素块，E8M0 指数尺度。倍率网格无效，本地生成器拒绝它。
- `nvfp4`：每 16 个输入一个块 scale，另有全局 scale。路由专家导出需要输入峰值，
  即使用 RTN 也要先采；这不同于 GPTQ 的 Hessian。运行时激活口径另见
  [QDQ 实验](../../../tools/autoquant/judger/QDQ.md)。

`algorithm` 只用 `rtn` 或 `gptq`。底层转换器还认识 `[smooth,rtn]`、`[smooth,gptq]`，
只允许先平滑再量化，并有块大小、scale 类型、存储和 `alpha_list` 互斥限制；
**AutoQuant 的共享缓存路径明确拒绝离线 Smooth**，不能把转换器白名单当作搜索白名单。
不要把 AWQ、GPTAQ、旋转算法写进 `config_groups.*.algorithm`。

`gptq` 接受 `damp`（默认 0.05）、`batch_rows`（默认 131072）与 `mode`
（默认 `per_column`）。第一次只改阻尼，不同时换校准。`per_column` 逐列补偿本组后续列，
`static_groups` 一次量化整组，只补偿后续组。`batch_rows` 用于控制量化工作内存，
不等于采样行数。块内倍率搜索只在局部比较舍入重建误差，不是跑了多个 checkpoint。
`alpha_list` 用有限正数，建议包括 1.0；不要把局部误差下降直接写成下游涨分。

**没有接线的维度**：当前搜索 CLI 不接受 `scale_search.weight`、`mag_gamma`、特殊编码网格、
`gate_weight`、`token_weight`、手写 `input_stats_modules` 或在线平滑回放。不能把改
`expert_quota` 当成按路由权重加权 H，也不能把缩小上下文说成同口径的显存优化。

### 逐层与模块消融

`linear_scan` 依照锚点的实际命中生成 `<anchor>_skip_l<N>`；省略 `group` 时扫描所有
主干非路由专家投影，保留专家和 draft。`layers` 可用 `all`、整数列表或 `"0-3,5"`。
只运行预算内的层。用 `gen_sensitivity.py` 按来源比较配对差；负值表示跳过后误差下降。

先比较层深，再在可疑区段比较模块类型。若模板把多个投影放在同组，`skip_modules`
可以单独排除支持的投影；不能为得到漂亮的数值跳过融合组中无法独立表达的部分。
同一组内只开一种 Linear 时，用专家完全相同的 MoE-only 控制。和全量化锚点做排除法
时则相反：负差表示跳过有帮助。对比前核对专家算法、块倍率和每层格式均一致。

```bash
J=tools/autoquant/judger
python3 "$J/report.py" --kl-dir "$RUN_DIR/kl" --baseline anchor --per-source \
  --layers-of "$RUN_DIR/configs" --group "$group" --json-out "$RUN_DIR/kl/pairs.json"
python3 "$J/gen_sensitivity.py" --kl-dir "$RUN_DIR/kl" --base-kl "$RUN_DIR/kl/kl_anchor.json"
```

`--group` 取自 `--list`，按实际模型索引回读选中层。`sens_per_layer.json`、`sens_variants.json`
按来源给出样本数、配对均值和 t 值。先筛掉无效方向，再实测少层组合及连续块。
每个组合必须重新量化或合法拼层后独立打分，单层收益不相加。只有同卡、同输入输出长度、
同并发下的实测吞吐和时延才能证明跳层的性能代价。

### MoE 整层回退

MoE 回退通过 `base.fallback_format`、`base.max_fallback_layers` 或 `base.max_fallback_ratio`
声明，`variants.<name>.fallback_layers` 选择实际层。比例按主干专家层数向下取整；
多个上限取最小值。只有同一 4-bit 专家组可整体回退至 `mxfp8`、`fp8_block` 或
`int8_channel`，同时满足模型自身约束。没有模型上限或显式预算时默认不允许回退。
已经使用 8-bit 专家的模板不使用 `fallback_layers`。实际硬件能否加载须另测。

对于支持拼层的配方，可用 [splice.py](../../../tools/autoquant/quant/splice.py) 做快速消融。
先核对两份 `manifest.json` 中的 `inputs.model_id`，要求同源且其他分组配方一致。
选定分片不得混有别的层或非专家张量，供体对应层必须是 MXFP8。

```bash
python3 tools/autoquant/quant/splice.py --mode trunk \
  --base "$SAVE_ROOT/$anchor/out" --from "$SAVE_ROOT/$donor/out" \
  --layers "$layers" --max-fallback-layers "$budget" --out "$SAVE_ROOT/$v/out"
```

同盘默认硬链接，不能修改共享权重；跨盘显式传 `--copy`。入围后以新变体名和
`fallback_layers` 正式导出，核实 manifest 后重新打分和评测。

## 其他流水线

- `PTQWeightOnly / fp8_blockwise` 使用原有后缀表与存储格式，支持 Linear 逐层排除，
  不接受混合组覆盖。
- `PTQ` 走原生 Transformers 路径，不能写 `groups`、`linear_scan` 或 `fallback_layers`。
  比较不同整体算法时用不同模板和变体名。`int4_gptq`、`int4_gptaq` 可以在
  `variants.<name>.quant_method` 里覆盖 `group_size`、`actorder`；
  `int4_awq` 可覆盖 `group_size`、`zero_point`、`mse_range`。
  `PTQ` 的命中数是预检清单，模型加载后由原生实现决定最终目标。
