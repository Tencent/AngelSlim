# Qwen

根据 HF 配置和实际专家键区分 Dense 与 MoE。第 0 层也参与量化和敏感性扫描。

- Qwen2/3 Dense 默认 [INT4 group GPTQ](../../../../configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml)，
  组名 `dense`，覆盖注意力 q/k/v/o 与 MLP gate/up/down。GPTQ 只采集 H，改为 RTN 后无需校准。
- Qwen2/3 MoE 默认 [MXFP8 + NVFP4](../../../../configs/qwen3/ptq/mixed/qwen3_moe_mxfp8_nvfp4_gptq.yaml)，
  组名 `attention`、`routed`。支持融合专家和拆分专家。即使 `routed` 改用 RTN，
  仍需专家输入峰值。按显存指定 `base.calibrate.tp_size` 和 `base.num_workers`。
- 整体量化可显式选择原生 [INT4 GPTQ](../../../../configs/qwen3/ptq/int4_gptq/qwen3-0_6b_int4_gptq.yaml)
  或 [动态 FP8](../../../../configs/qwen3/ptq/fp8_dynamic/qwen3-0_6b_fp8_dynamic.yaml) 模板。
- Qwen3.5 默认使用现有 `int8_channel` 无数据模板。其他视觉架构须显式选择兼容的
  无数据模板；不要复用其他模型的图像处理器。

把动态的分组名用于 `variants`，例如将 Qwen3 MoE 的 Linear 改为 RTN，同时保持专家配置：

```yaml
variants:
  anchor: {}
  linear_rtn:
    groups:
      attention: {algorithm: rtn}
linear_scan: {anchor: anchor, group: attention, layers: [0, 1]}
```

单卡 H20 的 Qwen3-30B-A3B 运行示例（只验证权重回读和精度，不是最优配方）：

```yaml
base:
  model_path: /path/to/Qwen3-30B-A3B
  template: auto
  save_root: checkpoints
  num_workers: 1
  dataset: {data_path: calibration/ptq_data.jsonl, max_seq_length: 512}
  calibrate:
    tp_size: 1
    max_num_seqs: 2
    args: {gpu_memory_utilization: 0.87, max_num_batched_tokens: 1024}
variants:
  mixed:
    groups:
      attention: {algorithm: rtn}
      routed: {algorithm: rtn}
```

实测上述配置时用了 `--mode mixed --ctx 512` 准备校准文本，未发生截断；只采集专家峰值，
不采 H。`attention` 命中 192 个投影、`routed` 命中 18,432 个投影（48 层 × 128 个
专家 × 3）。推理合并后是 96 个 MXFP8 Linear 和 48 个 NVFP4 专家层，路由器保留 BF16。
这些数量是这个模型的核对值，不是其他 MoE 的常量。需要 GPTQ 时重新估算 H 的显存和磁盘。

对于没有原生低精度内核的设备，确认 vLLM 支持后才可尝试
`--moe-backend emulation --linear-backend emulation --mxfp8-linear-qdq`。
对于带输入 scale 的 compressed-tensors NVFP4 路由专家，工具仅对相应专家层开启 W4A4 仿真，
未量化专家仍由 vLLM 选择后端。逐 token 动态仿真使用 `--moe-backend emulation_pertoken`，
另开一组执行；不能与静态外层 scale 的打分混排。两种口径均不用于判断原生部署速度。
