# GLM

- GLM 文本 Dense 默认用 [原生动态 FP8](../../../../configs/glm4/fp8_dynamic/glm4_6-fp8_dynamic.yaml)。
  GLM-4 可能已有合并的 `gate_up_proj`。用 `manifest.json` 的 `fp8_targets` 和
  `quantized_tensors` 核对导出，检查每个目标的 `weight_scale`。vLLM 还会把 Q/K/V
  合并为一个运行时线性层，不能直接用内核数量代替原始矩阵数量。
- GLM-4 MoE、GLM-5 `glm_moe_dsa` 默认用
  [FP8 Linear + NVFP4 专家](../../../../configs/glm5/ptq/mixed/glm_moe_fp8_nvfp4.yaml)。
  `fp8_dense` 覆盖标准注意力或 MLA 投影、稠密 MLP 和共享专家；`nvfp4_moe` 只覆盖路由专家。
  根据实际层号和 `num_hidden_layers` 排除额外 draft 层，不能把前几层 Dense 当作 MoE。
  `base.calibrate.tp_size`、`base.num_workers` 必须适合分配给本次作业的单机资源。
- 可指定现有 `configs/glm5/ptq/mixed/` 的 BF16 输入模板。只量化专家的配方没有可扫描的
  Linear 组；`glm5_mxfp8.yaml` 等无需校准的模板不读取数据。已有模板的统计目录不予复用。

示例：对比专家算法，Linear 配方不变。

```yaml
variants:
  anchor: {}
  moe_rtn:
    groups:
      nvfp4_moe: {algorithm: rtn}
```

注意 vLLM 稀疏 MLA 和 FP8 kernel 支持取决于安装版本。先验证 BF16 参考和自比。
若本机默认稀疏后端初始化报 `sinks` 参数不兼容，可在支持的版本上为整组设置
`VLLM_BATCH_INVARIANT=1` 后重新建立参考。若默认 FP8 kernel 缺少编译产物，可在候选打分
和下游评测中统一尝试 `--linear-backend triton`。不支持时报告实际失败，不改模型架构。
