# HY4 Flash 搜索空间与敏感性

## 可执行的搜索空间

使用 `PTQWeightOnly`、`quantization.name: mixed`、`save_name: compressed-tensors`。
`genconfig.py` 从模板继承 `targets`、格式和保护层；每个变体只覆盖声明的字段。
以当前仓库 `ckpt_convert.convert.build_groups` 和 `Router` 为准。`ignore_layers` 先匹配，
其余取第一个命中的组。索引使用 checkpoint 名，不要把推理时的 `language_model.` 前缀写进 targets。

- `linear_mxfp8`：模板覆盖主干 `linear_gate`、`o_proj`、`q_b_proj` 及共享专家。
  试 `rtn`、`gptq`，可对比 GPTQ 的 `damp`、`mode: per_column | static_groups`。
  不对 MX 格式扫 `alpha_list`。需要扩大投影范围时，在实验目录另存模板并核对采集过滤器。
- `moe_fp8`：路由专家采用 `fp8_block`，块大小为 128×128。`rtn` 和 `gptq` 都支持
  用正数 `alpha_list` 搜索块 scale；控制组不传该参数。输入比例动态计算。
- 同层所有专家的 gate/up/down 必须使用同一方案。保持专家覆盖，不给示例添加
  `fallback_layers`。第 0 层、视觉塔、路由器和输出头保持原精度。
- `mtp_*`：存在对应权重时使用 RTN，格式跟随模板主干，无需独立采集。
  `dfly_fp8` 仅处理同一 checkpoint 内的 `model.dfly_layers.*`。
  不存在对应命名空间时，生成器移除这些可选组。外部独立 `dfly_dir` 不受支持。
- 本地搜索缓存不支持离线 Smooth 计划。分组 `scale_search`、路由权重或熵加权
  Hessian 也不在本流程支持的接口中。不得把其他流水线的算法名或参数直接写入配置。

### 怎么定第一轮

先用 `anchor` 验证链路，再做 `linear_rtn` 这个单变量对照。对照专家时反过来固定
Linear 的算法、保护层、验证样本与激活口径。用 `--list` 确认命中，再对照生成后的
两份 `config_groups`；组内值优先。`damp` 默认 0.05，`batch_rows` 默认 131072。
`per_column` 在块内逐列补偿，`static_groups` 整块量化后只补偿后续组。
只改阻尼时不要同时换 H、scale 和跳层。网格应包含不缩放的控制点 1.0。

模板里的专家格式固定；如果自定义模板含 MXFP8 路由专家，适配器按实际可量化主干专家层数
计算占比，最多 10% 向下取整。额外指定 `base.max_fallback_layers` 或
`base.max_fallback_ratio` 时取较严限制。不能把整层投影数或专家个数当作层数。

## 用实验回答“该跳哪层”

先验证默认锚点和单变量对照。下例是给 `spec.yaml` 的增量示意，层号只是语法示例；
从本次 checkpoint 和实测结果选择，不能照抄。

```yaml
variants:
  anchor: {}
  moe_control:
    groups:
      linear_mxfp8: {enabled: false}
  no_o:
    groups:
      linear_mxfp8: {skip_modules: [o_proj]}
  expert_alpha:
    groups:
      moe_fp8: {algorithm: gptq, alpha_list: [0.9, 1.0, 1.1]}
  selected:
    groups:
      linear_mxfp8: {skip_layers: [3, 5]}
linear_scan: {anchor: anchor, layers: all}
```

1. `linear_scan` 生成 `<anchor>_skip_l<N>`。从 `--list` 读取可用层号，按预算用
   `--only` 分批运行。范围可写 `layers: "1-3,5"` 或列表。`groups.linear_mxfp8.layers`
   表示**保留量化**的层；`skip_layers` 表示从中排除。`skip_modules` 按投影名排除。
2. 固定专家、校准、激活和验证口径。`moe_control` 用于区分 Linear 引入的误差，
   不是以全跳 Linear 换分的最终方案。逐层比较时用全覆盖的 `anchor` 做参照。
3. 对已有 `kl_<variant>.json` 运行：

   ```bash
   python3 tools/autoquant/judger/gen_sensitivity.py \
     --kl-dir "$RUN_DIR/kl" --base-kl "$RUN_DIR/kl/kl_anchor.json"
   ```

   `sens_per_layer.json`、`sens_variants.json` 按来源提供配对差。负值表示排除该层后
   误差降低。小样本或证据不足时标为待复核。**单层收益不能相加**，组合必须重新打分。
4. 在目标设备上固定并发、输入长度、输出长度和预热方式，对照 prefill 和 decode 性能。
   报告实际吞吐或延迟及变动；没有测量条件就明确标注性能未测，不沿用其他设备的排序。
5. 固定 Linear 后再比较专家算法和 scale。每个候选与锚点、上一个最佳候选配对比较，
   验证未达标时记录差距，不擅自降低覆盖要求。

## 如何从掉点回到下一轮

- 同一深度区段里，权重相对误差与单层 ΔKL 可能排序相反。先按代理量缩小区段，
  再实测单层、同类投影和层块；正 Δ 表示候选相对锚点变差。两项主指标和逐样本方向一起报。
- `moe_control → anchor` 观察总体 Linear 影响；`anchor → no_o` 看排除单类投影的增量。
  两个方向不能直接比较数值。若需要区分激活贡献，按[同权重对照](metrics.md)再打一轮。
- 只有某来源掉分，先查该来源校准输入的实际 token、长度和图像覆盖，再设计校准对照。
  全来源都退化时，先排查导出遗漏、意外 RTN、内核与激活不一致，再试参数。
- 对照分不清时补独立开发样本并全组重测，或按约定的下游任务决胜。不要事后换阈值、
  挑最好的一次或连续查看保留集。最终报告注明未覆盖的模型路径、能力和性能条件。
