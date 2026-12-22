# HY4 Flash

默认使用 [Flash 模板](../../../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml)
和 [HY4 示例](../../../../tools/autoquant/quant/search.example.yaml)。
`linear_mxfp8` 覆盖目标 Linear 和共享专家，`moe_fp8` 对路由专家采用分块 FP8。
固定专家整层覆盖，保留第 0 层、视觉塔、路由器与输出头。用单变量对照比较算法和块 scale。
按实际索引保留内嵌 MTP、DFly；不支持外置 draft 路径。

在加载大模型前，先运行 `python3 tools/autoquant/check_runtime.py --model "$MODEL"`。
`registered` 只核对 `architectures`；还要检查 `model_type` 能否用当前版本实际解析为
`parsed_config`。缺少兼容配置时停止，请提供公开兼容的权重或受信任的适配插件，不改名硬跑。
图文数据要验证展开长度与占位符。默认主干 GPTQ 采集 Hessian，草稿组使用 RTN。
显式确认 vLLM 的架构、SwiGLU 限幅及低精度 kernel 兼容性；不要把不同内核的得分
直接作差。即使 BF16 自比通过，也要核对量化后端是否符合部署时的激活精度。
检查各个 `execution.workers` 的实际内核和 `activation_scale`。缩层测试只能证明
执行链路，不能用高尾部概率的缩层结果判断完整模型质量。

## 官方 vLLM 的 HY V4 VL 纯文本路径

仅当输入确实是 `HYV4VLForConditionalGeneration` 且用户接受**只验证文本主干**时，
另建实验组，使用[纯文本示例](../../../../tools/autoquant/quant/search.hy4-text.yaml)。
这不是将 Flash 架构改名为非 Flash。官方 0.35.0 有此实现，0.24.0 无此注册。

1. 按[环境和预检步骤](../../../../tools/autoquant/README.md#hy-v4-vl-text-only)运行
   `check_runtime.py --model "$MODEL" --hy4-text-only`。只在内存里选择已有 `hy_v4_vl`
   配置类，检查外层、内层类型与解析后的路由、层数、DSA、限幅等参数，不改原权重或配置。
   用同一批 token 对比原始实现和官方 vLLM 的真实 BF16 结果；自比为零不能代替跨实现对照。
2. `base.calibrate.args.hy4_text_only: true` 配合 `template: auto`，仅量化主干。
   第 0 层、视觉、输出头、路由器、MTP/DFly 保持原精度。自定义模板须自行排除 draft，
   不可传图像、额外 HF overrides 或启用 MTP。示例两组都用 RTN，专家做块内 scale 搜索，
   不需要校准样本。切换 GPTQ 后须另提供校准集，重新预检内存及采集覆盖。
3. 取消 `VLLM_BATCH_INVARIANT`，稀疏注意力用 `FLASHMLA_SPARSE`。如需校准，校准和评测分别
   设置相同的 TP 与 `bf16_expert_offload_gb` / `--bf16-expert-offload-gb`。该数值是**每卡**
   用于卸载 BF16 专家矩阵的主存 GiB 数；须为页面锁定、分配器取整和加载留余量。
4. [KL 和下游命令](../../../../tools/autoquant/judger/README.md#hy-v4-vl-bf16-and-quantized-passes)
   的两臂都传 `--hy4-text-only` 和相同的 BF16 卸载预算；量化端不会使用卸载。
   逐 rank 查 `hy4_text.swiglu_limit`、`hy4_text.sink_layers` 和 `activation_scale`。仿真精度、吞吐和
   实际部署验收分别报告。图像、投机解码、长上下文须单独验证。

原有 [HY4 专用工作流](../../../hy4-quant-search/SKILL.md) 和 `expctl.py` 命令保留。
