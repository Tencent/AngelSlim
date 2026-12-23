---
name: quant-search
description: 为本地 Qwen、GLM 和 HY4 模型执行 AngelSlim 自动量化搜索。用于选择 PTQ 或 PTQWeightOnly 配方、设计校准和对照实验、按 layer_id 与 layer_type 分析敏感性、QDQ 仿真、KL 打分、下游验收和断点续跑。
disable-model-invocation: true
---

# AngelSlim 量化搜索全流程

> 本 skill 只讲**怎么做**，不含任何实测数字——换个基座、换套配方，数字就作废。
> 需要数值时在**当前**任务上现测：一次 BF16 自比确认噪声底为 0，再测一个已知变体确认口径。
> 基线分数、掉点预算、评测噪声都必须从**当前**的评测任务取，不要沿用记忆里的历史值。

---

## 全流程

输入：模型路径 + 校准数据（+ 补充校准数据）+ 目标格式 + 掉点预算。按[任务模板](../../tools/autoquant/PROMPT.md)
确认要保的 topic、独立验证集、下游任务、可用设备、时间和候选数。Agent 定下一轮实验，CLI 执行、验证、记账。

1. **搜算法、看敏感性**（§1）：分清权重敏感还是激活敏感，定算法 / scale 搜索 / 跳层。
2. **配校准数据**（§3.1）：先看 topic 覆盖，缺哪族从补充校准数据补。
3. **校准 + 量化**（§2、§3）：按需采 Hessian（H）/ 激活峰值（同一缓存键的多变体共用一份）→ 按格式量化。
4. **打分**（§4）：KL + 熵加权 top-1 flip，挑出最好的几个候选。
5. **评测 → 建卡片**（§7、§5）：先在敏感数据集上测；**全部过线**才测全量（定义见 §7.4）。
6. **没过线**：调算法或校准配比，回到第 3 步；对**复测也过不去**的验证任务，另取同 topic 的开发样本
   （§4.1）继续打分、定位能力维度，再指导下一轮。
7. 直到有一个候选**全量通过**才收工。

预算耗尽或关键输入缺失也要停，报最接近的方案、差距和未测项。不要用最终保留集反复试。

- **计划**：只读分析，不建目录、不启动任务。
- **预检**：准备获准的数据、创建候选 YAML，运行 `run_ptq.py --dry-run` 后停止，不启动 GPU。
- **搜索**：先预检、测本次 BF16 下游基线、建 KL 参考并独立自比。先跑锚点和一个单变量对照，
  确认能重载且有区分度再扩大搜索。失败和消融也计入预算，不自动发布任何产物。

### 状态与守卫

状态名就是 `expctl.py` 的 stage（§7.5），**别另起一套**。每条转移都要有证据，没证据不许往下走：

| 状态 → 下一状态 | 守卫（满足才允许走） |
|---|---|
| `pending` → `calibrating` | `configs/<v>.yaml` 已生成，分片、数据和路由预检通过，需 vLLM 采集 |
| `calibrating` → `quantizing` | 按 §3.2 核对所需的 `hessian_meta.json`、引用分片及专家统计 |
| `pending` → `quantizing` | `inputs.collector` 为 `none`（无数据）或 `hf`（转换作业内校准） |
| `quantizing` → `quantized` | `out/config.json`、权重分片、实际覆盖与回退通过审核，`manifest.json` 有 `ckpt_id` |
| `quantized` → `scoring` | BF16 下游基线和 `baseline/ref/self_check.json` 已核对 |
| `scoring` → `scored` | `kl_<v>.json` 写完，BF16 自比已确认噪声底 |
| `scored` → `evaluating` | 按 KL + 熵加权 top-1 flip 判定，`quality.rankable=true`，已入围 |
| `evaluating` → `done` | 全部约定的验证任务执行成功，`eval/<v>/metrics.json` 已写完 |

**`done` 不等于 `pass`。** 掉点超标也记 `done`，保留 `fail` 结论。是否过线看 §7，建卡不是阶段。

回边（流程的主体，不是异常）：

- **`scored` → `quantizing`**：KL 不够好，换算法 / 格式 / 分层。
- **`evaluating` → `calibrating`**：敏感集掉点，且判断是**校准侧**问题（配比、
  `ctx`、采集上限）→ 换候选重采，核对 `cache_dir`，否则可能拿旧 H。
- **`evaluating` → `scoring`**：复测仍不过 → 按 §4.1 单独分析掉点 topic，定位
  能力维度，**别继续盲测**。
- **`failed` → `pending`**：排查问题（OOM / targets 没命中 / 图片缺失 / 加载失败）后继续，
  `--note` 写清楚原因。以上回边是下一轮去向；改配置或输入用新名字重新预检，不覆盖原候选。

---

## 0. 工具清单（先看这里，不要重新摸索）

从 AngelSlim 根目录运行。只用用户分配的设备和获准的本地模型、数据。
`RUN_DIR=<WORK_DIR>/<group>` 是同一基座、参考和评测口径下的一组实验。
`SAVE_ROOT` 默认是 `RUN_DIR/checkpoints`，`v` 是变体名。
先用 `--help` 看完整入参。下表路径相对 `tools/autoquant/`，文件地图见 §9。

| 用途 | 工具 | 关键入参 |
|---|---|---|
| 环境预检 | `check_runtime.py` | `--model`，核对版本、架构注册和配置解析 |
| 配校准数据 | `quant/prepare.py`、`quant/mix_calib_quota.py` | `--src` / `--dataset`、`--hf`、`--ctx`、`--mode`；配额用 `-c` |
| 验数据 | `quant/check_calib_data.py` | `-c`、`--require-images` |
| 生成变体 | `quant/genconfig.py` | `--template` 或 `--spec`、`--list`、`--only` |
| 校准 + 量化 | `quant/run_ptq.py` | `-c`、`--dry-run`、`--resume` |
| 拼层 | `quant/splice.py` | `--run-dir`、`--base`、`--from`、`--layers` |
| 建验证集 | `judger/build_val_set.py` | `--input`、`--model`、`--per-source`、`--seed` |
| 打分 | `judger/kl_score.py`、`judger/score.sh` | `ref`、`score --bf16`、`score --name`；队列见 §4.2 |
| 汇总 | `judger/report.py`、`judger/gen_sensitivity.py` | `--kl-dir`、`--per-source`（report）、`--layers-of`、`--group` |
| 评测 | `benchmarks/run.py` | `--config`、`--baseline` 或 `--variant` |
| 跟踪 / 建卡 | `track.py`、`expctl.py` | `--run-dir`；后者有 `set` / `ls` / `card` |

接手已有实验，先读 `WORK_DIR/MEMORY.md` 和 `RUN_DIR/<v>/state.json`，再对照实际产物：

```bash
python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR" ls --json
```

看算法、校准和命中数读 `RUN_DIR/configs/<v>.yaml`、`RUN_DIR/<v>/manifest.json`；
看权重读 `SAVE_ROOT/<v>/out/`。`kl/kl_<v>.json` 不是下游评测结果，后者在 `eval/<v>/metrics.json`。

---

## 1. 设计搜索空间

**先定判据，再定变量。**

判据 = 用户给的掉点预算 + 要保的 topic。**判据由用户和评测任务决定，
不要跟着某个历史数字走。**

设计原则：

1. **一次只动一组变量。** linear 和 MoE 同时动，KL 就没法归因——这是最容易犯的错。
2. **混合精度回退整层**（`gate_up_proj`+`down_proj` 一起）。vLLM 要求一层一个 scheme，
   同层所有专家的 gate/up/down 一起换。单投影的运行时消融只是诊断，不能当正式配方。
3. **回退层预算先问清楚**。在上限内按多档测，**别默认顶到上限**。
4. 搜索空间的维度和可用取值见 §1.1；选层策略见 §1.2。

### 1.1 量化算法搜索空间

#### 先确认在哪条流水线上

| | PTQ | **PTQWeightOnly** |
|---|---|---|
| yaml | `name: PTQ` + `quantization.name: int4_gptq` 等 | **`name: PTQWeightOnly` + `quantization.name: mixed`** |
| 算法 | 固化在 `quantization.name`，互斥 | `algorithm` 字段，组内值优先 |
| 混合精度 | 全模型一个方案 | `config_groups` 按模块分组 |

**HY4 量化搜索走 PTQWeightOnly。** Qwen、GLM 先看实际模板。下面的分组规则只用于 `mixed`。
`PTQWeightOnly / fp8_blockwise` 按已有后缀表量化，可逐层排除 Linear，不接受分组覆盖。

#### 可调维度

前四个在 `config_groups` 里（改权重怎么量化）。配比、上下文和 H 的采集上限另见 §3.1。

| 维度 | 取值 | 说明 |
|---|---|---|
| **① 格式** | `fp8_block` / `int8_channel` / `int4_group` / `mxfp4` / `mxfp8` 等，按模型白名单 | 决定位宽、scale 粒度、能否量化激活 |
| **② 算法** | `rtn` / `gptq` | GPTQ 先单独调 `damp`，再比较 `per_column` 和 `static_groups` |
| **③ scale 搜索** | 支持的格式用 `alpha_list` | 先不设做控制，再试含 1.0 的有限正数列表 |
| **④ 模块分组** | `config_groups` 里每组一个格式+算法，靠 `targets` 路由 | 这就是"混合精度"的表达方式 |
| **⑤ 层间拼接** | 量化多个整模型后按层拼分片 | 见 §1.2，不用重新量化 |

`gptq.mode: per_column` 逐列补偿，`static_groups` 量化整组后再补偿后续组。
`batch_rows` 用来控制转换时的工作内存，不是校准采样行数。可用格式看
[转换器](../../angelslim/compressor/quant/ckpt_convert/formats/__init__.py)，
具体模型还要过 [recipe.py](../../tools/autoquant/quant/recipe.py) 的预检。

#### 五条硬约束（写配置前必须知道）

1. **`config_groups` 里的算法组合是白名单**：本搜索入口只用 `rtn`、`gptq`。
   不把下面另一条流水线的算法名填进 `algorithm`。
2. **格式和粒度看模板**。`fp8_block` 核对二维 `block_size`、`scale_fmt`；
   `int4_group` 核对输入宽度能否整除 `group_size` 和激活策略。换格式另存兼容模板。
3. **MX 系列（`mxfp4`/`mxfp8`）的块 scale 是 E8M0（2 的幂）**。
   `alpha_list` 搜的是块指数，先用 `[2.0, 1.0, 0.5]` 对照不搜索的版本。`int8_channel` 不配。
   `alpha_list` 在一次导出内比局部重建误差，不等于测了多个 checkpoint，更不等于下游涨分。
4. **别照抄旧的 `calibrate.args.modules`。** 未给时从实际分组推导 GPTQ 和输入统计需要的
   Hook；模板已给时必须覆盖相应模块及融合别名，否则预检失败。
5. **专家必须按 expert 拆分存**。融合权重拆开后张量数会增加，按层、专家和投影对账，
   不能只看模型能否出词。`save_name: compressed-tensors`
   的配置已经按专家拆；改导出方式前先确认这条。

#### 另一条流水线的算法（**不能写进 `config_groups`**）

搜索空间里还有一批算法，原生 `PTQ` 按 `quantization.name` 选，
**不认** `config_groups`。按模型换整份模板，不在一个模板里混用。表中代码路径相对
[`angelslim/compressor/quant/`](../../angelslim/compressor/quant/)。

| `quantization.name` | 算法 | 代码 | 说明 |
|---|---|---|---|
| `int4_awq` | AWQ | `modules/awq/awq.py` | 激活感知的通道级 smooth 缩放搜索，另带 `mse_range` |
| `int4_gptq` / `int4_gptaq` | GPTQ / GPTAQ | `modules/gptq/` | 可对照 `group_size` / `actorder` |
| `fp8_static` / `fp8_dynamic` | FP8 | `modules/fp8/` | 先核对静态、动态激活口径 |
| `int8_dynamic` | INT8 | `modules/int8/` | 按模板执行 |

完整清单见 [PTQ_METHODS](../../tools/autoquant/quant/formats.py)。按 `need_dataset` 准备
`TextDataset`，不混入 vLLM 采集参数、`linear_scan` 或专家回退。

#### 模块分组怎么用（这是最实用的一个维度）

`config_groups` 是一个字典，每组有自己的 `targets`：

- **`ignore_layers` 优先**于所有组，命中即保持 BF16。
- 组之间按**声明顺序**，第一个匹配的胜出——**没有特异性打分，窄的组放前面**。
- `re:` 前缀 → `re.match`；**没有 `re:` 前缀 → 子串匹配**（不是正则）。
- **匹配 0 个张量，预检直接报错**。命中非零不等于层集合正确。
  **写完必须回读产物核对命中数** —— 这是本流程最容易静默失败的地方。

### 1.2 敏感层分析

目标是回答"哪些层/哪些模块该保高精度、以及该用什么手段保"。**这是三个正交的问题，
别混成一个**：

| 维度 | 问题 | 产出 | 本节 |
|---|---|---|---|
| **① layer_id（深度）** | 第几层该回退 | 一组层号 | §1.2.2 |
| **② layer_type（模块）** | 哪类 Linear 该回退 | 一组模块名 | §1.2.3 |
| **③ 误差来源** | 是权重敏感还是激活敏感 | 选哪种量化手段 | §1.2.4–1.2.5 |

①② 决定**跳什么**，③ 决定**不跳的那些怎么量化**。③ 常常比 ①② 划算——
先看能不能不跳，跳层是要还性能债的。

分两级，**不要一步跳到精排**。

#### 1.2.1 两级策略（适用于 layer_id 维度）

| 层级 | 目的 | 手段 | 成本 |
|---|---|---|---|
| **粗筛** | 哪些层最敏感、该跳过 | 已有的权重误差或 H 加权误差排序 | 复用已有诊断 |
| **精排** | 同深度带内挑具体哪 N 层 | 逐层排除或在满足条件时拼层，实测 ΔKL | 每变体一次打分 |

**两级不等序，这是工具的性质，不是缺陷。** 权重侧误差是**输入空间**的量，ΔKL 是**输出分布**
的量，中间隔着深度放大、router 的实际激活率、误差是否落在下游 Jacobian 主方向上——
后面这些权重误差看不到。所以：

- 代理**能**给出"哪些层更敏感"的可用优先级。没有误差谱就按浅、中、深区段取代表层。
- 代理**不能**保证在同一深度带内给出与单层 ΔKL 一致的精排；
  拿代理误差的**绝对值**换算 KL 预算更是不成立。

#### 1.2.2 跳部分 layer_id（深度维度）

从真实权重键和 `ignore_layers` 得到可量化主干层集合。用全覆盖的量化 `anchor` 作对照，
BF16 是分布参考，不是跳层锚点。固定专家、模块类型、格式、校准输入、种子和推理口径。

**跳层要还性能债，必须按 §2.2 的混合精度分配原则定预算**，不是想跳哪层跳哪层：

- 按 `layer_id` 做 `linear_scan`，每个 `<anchor>_skip_l<N>` 只跳第 N 层选中组的 Linear。
  逐个导出并打分，确认实际层集合恰好差 N。`跳层候选 − anchor` 为负表示跳过后误差下降。
- 整层专家回退和 Linear 跳层分开测，不拿投影数当层数。预算用完就别再加层，回到 §1.2.4 换手段。
- 已经由模板保护的层不参与扫描，也不占回退预算。例如 HY4 的第 0 层；Qwen 则不排除第 0 层。

#### 1.2.3 跳部分 linear layer_type（模块维度）

与 layer_id 正交：不是"第几层"，而是"**哪一类 Linear**"。按真实命中区分注意力投影、
MLP gate/up、down、共享专家等。`layer_type` 指模块类别，不是模型配置的 `layer_types` 数组。

**做法：一次只打开一组。** 基线是"全部 Linear 留 BF16 + MoE 按目标配方"，每个变体只把
一组 Linear 换成目标格式，其余保持 BF16。比较 `单类开启 − moe_control`，正差表示增加误差。
也可以从 `anchor` 一次只排除一类（如 `skip_modules: [o_proj]`），差值方向和加入法相反。

用 `enabled: false` 关掉不含路由专家的 Linear 组做 `moe_control`。同名投影分属不同模块时，
先按 `targets` 拆组。Dense 没有独立专家组，直接用排除法，见 §2.2。

三个必须注意的坑：

1. **基线的 MoE 配方必须和变体逐字一致。** 先核对算法、`alpha_list`、格式和覆盖层。
   若同时改了 MoE，差值里就混进了 MoE 搜索策略的影响，排序直接失效。
2. **不要只看 ΔKL 绝对值。** 固定设备、输入输出长度、并发和预热，实测 prefill、
   decode、吞吐和峰值显存。要回退时从性能影响小的那头挑。
3. **两个指标可能给出相反的排序，不要只报一个。** 有的组 fkl 几乎不动而熵加权 flip
   显著上升——那是它改变了高熵位置的 top-1 选择，而没有改变整体分布形状。
   对判别类 benchmark，后者往往更要命。两个都列出来，不一致时以与掉点 benchmark
   同口径的那个为准。

交叉复验：全层排除 `o_proj` 后改善，再只在可疑区段排除它。用完整 YAML 的 `ignore_layers`
限定层号和投影；`layers` 选保留量化的层，不能拿来表示只在这些层里排除某个投影。

#### 1.2.4 分清权重敏感还是激活敏感（决定用什么手段）

ΔKL 只说"这里有损失"，不说"损失来自权重还是激活"。而这两者的**对策完全不同**，
所以这一步比继续加跳层更值得做。打分器已有两个口径，差值就是分解：

以支持 MXFP8 Linear 仿真的同一份权重为例。两次都固定 `--linear-backend emulation`：

| 口径 | 怎么跑 | 量到什么 |
|---|---|---|
| 权重侧（W8A16） | 不加激活探针，经实际内核确认 | 只有权重舍入，Linear 激活保持 BF16 |
| 权重+激活（W8A8） | `score.sh` 名字加 `@act`（或 `--linear-act-probe`） | Linear 激活也走 QDQ |

对仍为 BF16 的 `routed_expert_up_proj` / `routed_expert_down_proj`，另有 `@re_w`（只权重）/
`@re_wa`（权重+激活）两个后缀。原始、`w`、`wa` 三次用同一磁盘权重、同一组投影，逐样本相减：

```
权重敏感度 = fkl(w)  − fkl(原始)
激活敏感度 = fkl(wa) − fkl(w)
```

**两个硬性提醒：**

- **口径不能混着比。** W8A16 下显著的结论在 W8A8 下可能消失（激活 QDQ 的噪声把权重差
  淹掉），反之亦然。报结论时必须写明是哪个口径；正式打分和评测都用目标部署口径。
- 激活峰值随 forward 的 token 数走，`@act` 口径显存更紧；要压峰值调
  `max_num_batched_tokens`，**不要动 `max_model_len`**（改口径，与已有结果不可比）。

#### 1.2.5 对症下药：按敏感来源选手段

**激活敏感**（`@act − 默认` 这一项大）：

| 手段 | 现状 | 说明 |
|---|---|---|
| 对照激活 scale 粒度 | 见 §4.2 | 保持磁盘权重不变，核对每个 rank 实际的 `activation_scale` |
| 调整校准数据配比 | 见 §3.1 | 先看需要静态输入尺度的组是否覆盖对应 topic |

**权重敏感**（`w − 原始` 这一项大）：

| 手段 | 现状 | 说明 |
|---|---|---|
| 比较 RTN / GPTQ | 见 §1.1 | 先不动格式，单独调阻尼、补偿模式 |
| 加 `alpha_list` | 见 §1.1 | 只对支持的格式试，先测不加的对照 |

> **以上只是示例，不是穷举。** 目标是把 `wa − w` 或 `w − 原始` 那一项压下去，
> 手段不限于这几行——换格式、改 `config_groups` 分组、调整校准数据配比等都可以按 §1.2.4
> 的分解自行探索；新方案最后要用同口径打分验证。

#### 单层 ΔKL 也不能直接拼组合

组合收益**不能假定可加**。连续块和相同层数的分散组合都要重测。
所以**单层扫描的产出只能用来"排除"**（比如确认某一段整体有害），不能线性外推组合。

可操作含义：

> 粗筛 → 在候选区段**直接实测连续块**，用 `tools/autoquant/judger/score.sh` 批量打分。
> 每条结论都要在你自己的基座上验，不要假设"深层一定更好"或"连续一定更好"——
> 两个都可能是特定基座的性质。

#### 1.2.6 敏感性数据的统一格式

逐层扫描、连续块和单类 Linear 的结果都用下面的结构。以逐层表为例（省略实测行）：

```json
{
  "title": "Sensitivity vs anchor: per_layer",
  "note": "Candidate minus anchor; negative means lower error. t is paired.",
  "tables": [
    {
      "name": "source",
      "columns": ["layer", "n", "Δfkl", "Δent_w_top1_flip"],
      "rows": [],
      "bar": {"x": "layer", "y": "Δfkl", "good": "low"}
    }
  ]
}
```

- `tables[]` 默认就是**多张表**；每张有自己的 `name` / `columns` / `rows`。
- 单元格：普通数字/字符串、`null`、或 `{"val": x, "t": t}`。没有有效 t 值不填 0。
- `bar` 可选：`x` / `y` 指定列名；`good: "low"` 表示该列越小越好。
- 对照来自同一组、同一批 `(source,id)`。`reference_id`、`layer_group`、`diagnostic_only`
  和 `ablation_axis` 随结果保留。

生成脚本（以 §2.2 的 `dense` 组为例，先完成 §4 的锚点和变体打分）：

```bash
J=tools/autoquant/judger
python3 "$J/report.py" --kl-dir "$RUN_DIR/kl" --baseline anchor --per-source \
  --layers-of "$RUN_DIR/configs" --group dense --json-out "$RUN_DIR/kl/pairs.json"
python3 "$J/gen_sensitivity.py" --kl-dir "$RUN_DIR/kl" --base-kl "$RUN_DIR/kl/kl_anchor.json" \
  --layers-of "$RUN_DIR/configs" --group dense --out "$RUN_DIR/sensitivity"
```

`sens_per_layer.json`、`sens_variants.json`、`sens_block4.json` 有哪类数据写哪个。
`sens_block4.json` 记录连续块和散点组合，不限四层。`--layers-of` 看真实层号集合，
单投影变化还要核对命中数。运行时探针用独立目录和 `--ablation`，手写 Markdown 只作展示。

#### 工具

| 工具 | 用途 |
|---|---|
| `tools/autoquant/quant/splice.py` | 按层拼两个已量化基座（`--mode trunk`） |
| `tools/autoquant/judger/score.sh` | 单机串行打分，`@act` / `@re_w` / `@re_wa` 走另一口径 |
| `tools/autoquant/judger/report.py` | 绝对值表 / `--baseline` 逐样本配对 ΔKL 与 t 值（`\|t\|<2` 平局） |
| `tools/autoquant/quant/genconfig.py` | layer_type 消融：一个 variant 只开一个 linear 组（§1.2.3） |

`report.py` 的 t 值是**配对 t 检验**：对同一批样本逐条求差，`t = mean(d)/(stdev(d)/√n)`，
df = n−1。配对的作用是消掉样本间方差（不同轨迹的 fkl 能差一个量级），只留配方差异。
两点别过度解读：**同时跑多个指标×多个数据集时没做多重比较校正**；
**fkl / jsd / top-1 flip / 熵加权 flip 高度相关**，四项同向不算四份独立证据。
同时看 `improved`、`worsened`、样本数和**逐样本方向一致性**。

#### 拼层：不重新量化就换某几层的格式

一个变体只要"某些层的 routed experts 换成另一种格式"，**不需要重新量化**：先各量一个
基座和供体，再按层拼分片。仅限 `splice.py` 支持的打包专家 → MXFP8 主干整层对照。
用 `--run-dir` 核对两份 `manifest.json` 的 `ckpt_id` 和 `inputs.model_id`，确认其他配方一致。
选定专家必须独占分片，
不得与其他层或 attention/norm/shared 混在同一片。

```bash
python3 tools/autoquant/quant/splice.py --run-dir "$RUN_DIR" --mode trunk \
  --base "$SAVE_ROOT/$anchor/out" --from "$SAVE_ROOT/$donor/out" \
  --layers "$layers" --max-fallback-layers "$budget" --out "$SAVE_ROOT/$v/out" --hardlink
```

- **`--hardlink` 是默认推荐**。同盘不改共享权重，跨盘用 `--copy`。
- 核对顶层 `quantization_config`、每组 `format`；若 `text_config` 也有量化元数据，
  必须和顶层一致，否则会报 `Conflicting checkpoint quantization metadata`。
- 入围后以新变体名正式导出，重新打分和评测。拼层结果不能替代正式候选的证据。

---

## 2. 写 YAML

### 2.1 现成模板（先挑模板，再决定要不要改）

模板都在 `configs/` 下。读 `config.json`、`text_config` 和真实权重索引，核对 Dense / MoE、
视觉和草稿模块，别按目录名猜架构。用户给定模板优先，也必须预检。
下表是本地搜索的起点。需要多机 Ray、离线 Smooth 等完整原生流程时，按原模板走
[`tools/run.py`](../../tools/run.py) 和配套脚本，不要为通过搜索预检擅自删算法或换精度。

| 模型 | 实际分组 / 起点 | 模型规则和模板 |
|---|---|---|
| Qwen | Dense 的 `dense`；MoE 的 `attention` / `routed` | [Qwen](#qwen) |
| GLM | Dense 原生动态 FP8；MoE 按真实层数排除平铺的草稿层 | [GLM](#glm) |
| HY4 Flash | `linear_mxfp8` / `moe_fp8` / 可选草稿组 | [Flash 模板](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml) |
| HY V4 VL 纯文本 | 仅用户同意时另建组；两组 RTN，无需校准 | [纯文本模板](../../configs/Hy4/ptq/mixed/Hy4_autoquant_fp8.yaml)、[运行参数](../../tools/autoquant/README.md#hy-v4-vl-text-only) |

**单个候选直接复制完整 PTQ YAML**，不要直接改模板本身。`TEMPLATE` 指选好的模板，
`v` 是新变体名。下面命令从仓库根目录、同一个 Bash 会话分步执行。

```bash
AQ=tools/autoquant
mkdir -p "$RUN_DIR/configs"
cfg="$RUN_DIR/configs/$v.yaml"
test ! -e "$cfg" && cp "$TEMPLATE" "$cfg"
```

文件已存在先停下核对。副本中填 `model.model_path`、`global.save_path=<SAVE_ROOT>/<v>`、
必要的 `dataset` 和 `compression.calibrate`。在 `compression.quantization.config_groups.<组名>`
里加算法和参数。只需自动填路径时可用 `genconfig.py --template`，不要求另写 spec。

#### Qwen

- Qwen2/3 Dense 默认用 [INT4 group GPTQ](../../configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml)。
  `dense` 覆盖注意力 q/k/v/o 与 MLP gate/up/down，第 0 层也可扫描。GPTQ 只采 H，改成 RTN 后无需校准。
- Qwen2/3 MoE 用[分组模板](../../configs/qwen3/ptq/mixed/)。只改 Linear 时，在 `attention` 下
  填 `algorithm: rtn`，不要动 `routed`。默认专家格式即使用 RTN 仍要采输入峰值。
  批量对照写 `groups: {attention: {algorithm: rtn}}`；逐层扫描选 `group: attention`。
- Qwen3.5 默认走 `int8_channel` 无数据模板。其他视觉架构先确认模板兼容，不复用别的图像处理器。

#### GLM

- GLM 文本 Dense 默认用[原生动态 FP8](../../configs/glm4/fp8_dynamic/glm4_6-fp8_dynamic.yaml)。
  核对融合 `gate_up_proj`、`manifest.json` 的 `fp8_targets` 和导出权重的 `weight_scale`。
  推理会合并部分投影，不能用内核个数代替原始矩阵数。
- GLM-4 MoE、GLM-5 DSA 用[分组模板](../../configs/glm5/ptq/mixed/)，具体文件由
  [GLM 适配器](../../tools/autoquant/quant/adapters/glm.py)选择。`fp8_dense` 覆盖注意力、
  稠密 MLP 和共享专家。对比路由专家算法时只改 `--list` 中对应的专家组。
  只量化专家的模板没有可扫描的 Linear 组。
- 稀疏 MLA 后端不支持批次不变模式时，建组前取消 `VLLM_BATCH_INVARIANT`，校准、基线和候选保持一致。
  若候选改用 `--linear-backend triton`，KL 和下游两处都要改。

#### HY4 Flash

复制 [Flash 模板](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml)
到 `RUN_DIR/configs/anchor.yaml`，填写本机模型、数据、资源和 `global.save_path`。
从锚点另存 `linear_rtn.yaml`，同步改保存目录，先只改 `linear_mxfp8.algorithm` 为 `rtn`。
两份 YAML 都能直接传给 `run_ptq.py -c`。模板只给起点，不能据此声称已验收。

在加载大模型前，先运行 `python3 tools/autoquant/check_runtime.py --model "$MODEL"`。
`registered` 只核对 `architectures`；还要检查 `model_type` 能否用当前版本实际解析为
`parsed_config`。缺少兼容配置时停止，请提供公开兼容的权重或受信任的适配插件，不改名硬跑。
图文数据要验证展开长度与占位符。默认主干 GPTQ 采集 Hessian，草稿组使用 RTN。
显式确认 vLLM 的架构、SwiGLU 限幅及低精度 kernel 兼容性；不要把不同内核的得分
直接作差。即使 BF16 自比通过，也要核对量化后端是否符合部署时的激活精度。
检查各个 `execution.workers` 的实际内核和 `activation_scale`。缩层测试只能证明
执行链路，不能用高尾部概率的缩层结果判断完整模型质量。

#### HY V4 VL 纯文本

仅当输入确实是 `HYV4VLForConditionalGeneration` 且用户接受**只验证文本主干**时，
另建实验组，使用[纯文本模板](../../configs/Hy4/ptq/mixed/Hy4_autoquant_fp8.yaml)。
这不是将 Flash 架构改名为非 Flash。官方 0.35.0 有此实现，0.24.0 无此注册。

1. 按[环境和预检步骤](../../tools/autoquant/README.md#hy-v4-vl-text-only)运行
   `check_runtime.py --model "$MODEL" --hy4-text-only`。只在内存里选择已有 `hy_v4_vl`
   配置类，检查外层、内层类型与解析后的路由、层数、DSA、限幅等参数，不改原权重或配置。
   用同一批 token 对比原始实现和官方 vLLM 的真实 BF16 结果；自比为零不能代替跨实现对照。
2. 纯文本模板仅量化主干，两组都用 RTN，专家做块内 scale 搜索，不需要校准样本。
   第 0 层、视觉、输出头、路由器、MTP/DFly 保持原精度。自定义模板须自行排除 draft，
   不可传图像、额外 HF overrides 或启用 MTP。切换 GPTQ 时补充 `dataset`，在
   `compression.calibrate.args` 设置 `language_model_only: true` 和
   `hf_overrides: {model_type: hy_v4_vl}`，重新预检内存及采集覆盖。
3. 取消 `VLLM_BATCH_INVARIANT`，稀疏注意力用 `FLASHMLA_SPARSE`。如需校准，校准和评测分别
   设置相同的 TP 与 `cpu_offload_gb` / `--bf16-expert-offload-gb`。该数值是**每卡**
   用于卸载 BF16 专家矩阵的主存 GiB 数；须为页面锁定、分配器取整和加载留余量。
4. [KL 和下游命令](../../tools/autoquant/judger/README.md#hy-v4-vl-bf16-and-quantized-passes)
   的两臂都传 `--hy4-text-only` 和相同的 BF16 卸载预算；量化端不会使用卸载。
   逐 rank 查 `hy4_text.swiglu_limit`、`hy4_text.sink_layers` 和 `activation_scale`。仿真精度、吞吐和
   实际部署验收分别报告。图像、投机解码、长上下文须单独验证。

### 2.2 用 genconfig 生成变体 YAML

批量配置由 `base`、`variants` 和可选的 `linear_scan` 组成。模型、数据和保存路径相对
`spec.yaml`；模板也可相对仓库根目录。命令行的 `--model`、`--data`、`--save-root`、`--template` 优先。

以下以 HY4 Flash 模板为例。不要把第 0 层和草稿规则套到 Qwen、GLM。

**混合精度分配原则（硬性，写 spec 前先按这个分）：**

1. **视觉塔不量化**：`visual.*` / `vit.*` 全部留在 BF16（写进 `ignore_layers`）。
2. **第 0 层不量化**：layer 0 的所有 Linear（及该层其他非专家模块）维持 BF16，
   targets 里用 `(?!0\.)` 排除。
3. **MTP 跟随主干**：`mtp_layers` 的 Linear / MoE 用与主干**相同的格式**，但算法一律改成
   `rtn`（draft 不跑 H/GPTQ 校准）。
4. **DFly 按模板走 RTN**：只保留真实存在的内嵌草稿组。纯文本路径排除全部草稿，不能混用。
5. `linear_mxfp8` 覆盖模板命中的 `linear_gate`、`o_proj`、`q_b_proj` 和共享专家。
   路由器和输出头保留原精度。`moe_fp8` 是 128×128 分块 FP8，输入比例动态计算。
6. **Linear 的性能影响按部署设备实测**；需要跳层时，
   从影响小的往影响大的挑。
7. **MoE 不允许回退到 BF16**。优先通过调算法、校准数据、块 scale 搜索把评测做过去。
   默认分块 FP8 专家不设 `fallback_layers`。自定义模板中若有 MXFP8 路由专家替代层，
   上限为 `floor(实际可量化主干专家层数 × 0.10)`，不把草稿层、单个投影或专家个数算进分母。
   完整 YAML 可用 `autoquant.max_fallback_layers`、`autoquant.max_fallback_ratio` 进一步收紧。

其他支持整层回退的模板，按实际可量化主干专家层数乘比例向下取整，多个约束取最小值。
批量 `base` 指定 `fallback_format` 和 `max_fallback_layers` 或 `max_fallback_ratio`；
`variants.<v>.fallback_layers` 只选同一受支持打包组的实际层号。Dense 跳过这一项。

关键写法：

- **`targets` 看 checkpoint 模块名**，`calibrate.args.modules` 看运行时 Hook 名。
  核对融合 `qkv_proj` / `gate_up_proj`、拆分投影和 `language_model.` 前缀。
- **组顺序决定路由**：`Router` 取第一个匹配的组，窄的组放在通配组**前面**。
- **必校验**：`genconfig.py` 默认就在生成时用真实 checkpoint 索引回读每个组的命中张量数，
  **命中 0 直接非零退出**。`enabled: false` 只关纯 Linear 组；`skip_modules` 按叶子名排除。

**HY4 Flash 示例**：选定模板后，按 §3.1 准备校准文件。下面是可选的批量 `RUN_DIR/spec.yaml`，
不是 PTQ YAML。`moe_control` 只关闭主干 Linear 组，保留草稿组。`no_o` 要求实际命中 `o_proj`。
路径和并行度按本次任务填写，两个示例分开运行。

```yaml
base:
  template: configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml
  dataset: {data_path: calibration/ptq_data.jsonl, max_seq_length: 16384, num_samples: 0}
  calibrate: {tp_size: 8, max_num_seqs: 2}
  num_workers: 8
variants:
  anchor: {}
  linear_rtn:
    groups: {linear_mxfp8: {algorithm: rtn}}
  moe_control:
    groups: {linear_mxfp8: {enabled: false}}
  no_o:
    groups: {linear_mxfp8: {skip_modules: [o_proj]}}
  expert_grid:
    groups: {moe_fp8: {alpha_list: [0.95, 1.0, 1.05]}}
linear_scan: {anchor: anchor, group: linear_mxfp8, layers: all}
```

```bash
AQ=tools/autoquant
gen=(python3 "$AQ/quant/genconfig.py" --spec "$RUN_DIR/spec.yaml" --model "$MODEL" \
     --save-root "$SAVE_ROOT")
"${gen[@]}" --list
"${gen[@]}" --only anchor linear_rtn
```

后续按预算生成和测量选定候选，不默认执行全部扫描。`anchor → no_o` 观察跳过一类投影的
增量，`moe_control → anchor` 观察加入全部目标 Linear 的增量，二者符号含义不同。
按 `--layers-of "$RUN_DIR/configs" --group linear_mxfp8` 汇总实际跳层；单层收益不能直接相加。
组合必须重新导出、打分并实测性能。先看各来源的 `fkl` 和 `ent_w_top1_flip`，再评测入围者。

模板只固定**精度组合**，算法维度的搜索空间见 §1.1。`expert_grid` 只调专家块 scale，
不改 Linear。要测 Linear 的指数搜索，另起一个变体。

**Qwen3 Dense 示例**（另建实验组）：

以下是可选的 `RUN_DIR/spec.yaml`，使用 [Qwen3 Dense 模板](../../configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml)。
要求有第 1、3 层及 `o_proj`，否则改为真实层号和叶子名。
`layer_id` 用 `linear_scan`，`layer_type` 用 `no_o`，最后单独验证 `pair`。

```yaml
base:
  template: configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml
  dataset: {data_path: calibration/ptq_data.jsonl, max_seq_length: 2048, num_samples: 0}
variants:
  anchor: {}
  no_o:
    groups: {dense: {skip_modules: [o_proj]}}
  pair:
    groups: {dense: {skip_layers: [1, 3]}}
linear_scan: {anchor: anchor, group: dense, layers: [1, 3]}
```

```bash
gen=(python3 tools/autoquant/quant/genconfig.py --spec "$RUN_DIR/spec.yaml" --model "$MODEL" \
     --save-root "$SAVE_ROOT")
"${gen[@]}" --list
"${gen[@]}" --only anchor anchor_skip_l1 anchor_skip_l3 no_o
# 有单层证据且预算允许时再生成组合：
# "${gen[@]}" --only pair
```

`--list` 只校验，不写文件；`--only` 限制生成范围，不是提交量化。每个变体独立继承 `base`。
`linear_scan` 不接受已有 `skip_layers` 的锚点，先测单层、有证据再测组合。

---

## 3. 跑量化

### 3.1 校准数据

校准分布决定量化误差落在哪些能力上。**只用一类数据（例如全是 agent/code rollout）**，
就可能覆盖不到其他 topic 的激活范围。只用获准的训练语料、SFT、rollout 或本地对话。

以综合图文任务为例；专项只选约定的家族，纯文本模型不加图文数据。

一次校准源至少要覆盖这些家族，并给每个家族**设最低配额**；不要均匀随机——code 类天然占多数，
会把科学、图文挤没：

| 家族 | 校准源举例 | 为什么要在 |
|---|---|---|
| code-agent | 代码、工具调用、长对话 | 工具调用与长上下文 |
| stem-agent | 推理与证明 | 多步推理链路 |
| 科学 | 物理、化学 | 检查学科覆盖 |
| 数学 | 数学推理、竞赛训练题 | 计算和符号 |
| 逻辑推理 | 逻辑、约束推理 | 条件和推理链 |
| 知识问答/开放 | 问答、检索 | 非代码文本 |
| 图文 | 感知、OCR、图表 | 有图文校准要求时必须有真实图片 |

综合校准单一来源超过 20% 时先检查是否挤占其他领域。它是检查提示，不是程序上限。
按 `source` 分别看原始行数、成品行数、token 数和带图行数，**行数占比不等于 token 占比**。

#### 多来源配额

先用本节的 `prepare.py` 分别渲染各来源。例如 `main.jsonl` 有数学和通用文本，`extra.jsonl`
是图文训练样本。将下例保存为 `RUN_DIR/calibration/mix.yaml`，`src` 相对这份 YAML：

```yaml
seed: 0
picks:
  - {name: reasoning, src: main.jsonl, n: 8, where: {source: 'math*'}}
  - {name: visual, src: extra.jsonl, n: 4, where: {images: true}}
  - {name: general, src: main.jsonl, n: 8}
```

```bash
python3 tools/autoquant/quant/mix_calib_quota.py -c "$RUN_DIR/calibration/mix.yaml" \
  --out "$RUN_DIR/calibration/ptq_data.jsonl"
```

按声明顺序抽取**成品行**，同一文件的同一行只取一次，`n: 0` 取剩余匹配行。
各桶交错写出，降低采集提前停止时的前缀偏差。纯文本任务换成对应的文本来源，不凑图文配额。

#### 某类数据集掉点 = 先怀疑缺校准数据，不是先调格式

| 掉在 | 大概率缺 | 补 |
|---|---|---|
| 图文 | 带图样本太少 | 补完整图文行，验图片、占位符和展开长度 |
| 科学 / 逻辑 / 数学 | reasoning 轨迹 | 补同领域训练样本 |
| 长上下文 | 上下文长度不够 + 模式不对 | 见下节，加 `ctx` 并换成 chunk 类模式 |

所以**开跑前先看一遍 topic 计数**：缺哪个家族，先从补充校准数据
（`{extra_calib_path}`，见 `tools/autoquant/PROMPT.md`）取，再生成 `ptq_data`。
量化完发现掉点，**允许回来改配比和模式重采 H**。用新数据路径和新变体名，核对新缓存键。

#### 上下文长度与采集模式（是搜索维度，不是固定配方）

`ctx`（= `dataset.max_seq_length`）和 `mode` 必须一起定，两者都在"覆盖"和"成本"之间换。
**选哪一组取决于当前模型的敏感性分析结果，别把任何一版当默认。**

- **`mode` 决定长样本有多少进了 H**：`chunked` 将每条超长纯文本均衡切块，不跨行，
  头/中/尾都能采到；`whole` 一行一条；`mixed` 拼相邻同源短文本，末块也保留。
  图文行不拼、不切、不截。缺图或超长先修复输入，不丢行。
- **`ctx` 越大越慢**：同 token 预算下 step 更少但每步更重。大 `ctx` 只用来解决
  "长上下文评测确实掉点"，格式/算法的搜索先在较小 `ctx` 上做完更划算。
- **采集上限也是维度**：`max_tokens_per_module` / `rows_per_expert` 给上限就是按到达顺序
  截断（文件前面的行说了算）。相应上限设 0 只关闭该提前停止条件，不保证每个专家都收齐。
- **怎么选**：先小 `ctx` + `chunked` 快速扫格式/算法，长上下文掉了再单独试大 `ctx` 或
  `mixed`，用当轮的 KL 和评测结果决定，不要沿用别的模型/别的数据版的结论。

#### `tools/autoquant/quant/prepare.py`：源 → `ptq_data.jsonl`

把 rollout / 对话源渲染成引擎能直接读的校准集。产出每行
`{"applied_message": 渲染好的文本, "images": [<images/ 下的文件名>]}`，图片放同目录
`images/`。另有 `id` 和 `source`，便于核对来源。

- **`--source`**：`auto` / `text` / `sft` / `rollout`。已渲染行用 `input`+`output`；
  对话用 ckpt 自己的 chat template 渲染，`tools` / `reasoning_effort` 一起喂。
- **采样**：`--limit` 只读前 N 行；`--num-samples` 随机抽 N 条（`--seed`）；
  `--max-length`（= `max_seq_length`，也是 chunk 的 `ctx`）。
- **`--truncate`**（`whole` / `mixed` 的长行怎么截）：默认报错；用户同意才用
  `head`（丢尾）或 `keep-tail`（按 token 各留约一半首尾，中段丢）。默认模式为 `whole`。
- **图片**：`--images-root` 从本地目录取。图文校准跑完必须验：`images/` 非空，
  `ptq_data.jsonl` 里 `images` 非空的行数 > 0。预检和正式运行都带 `--require-images`。
- **两个上限别搞混**：`max_images_per_prompt` 限制每条的图片数，`vision_budget` 限制展开长度的
  额外预算。`check_calib_data.py` 还检查图片和占位符是否一一对应；不能丢图后照跑。

### 3.2 校准与量化：单机 `mp`

以 §2.1 复制的单个候选为例。`cfg` 指修改好的完整 YAML。先预检：

```bash
ptq=(python3 tools/autoquant/quant/run_ptq.py -c "$cfg")
# 用户要求图文校准时：ptq+=(--require-images)
"${ptq[@]}" --dry-run
```

`run_ptq.py` 按需分派，以 `--dry-run` 的 `inputs.collector`、`collect_hessian`、
`collect_moe_stats` 为准：

- 原生 `PTQ` 依 `need_dataset` 决定是否在 HF 转换作业内校准，不另起 vLLM 采集。
- `mixed` 中 GPTQ 组要 H 就走 `hessian_collect`，查 `hessian_meta.json` 和引用分片。Dense GPTQ 只采 H。
- 需要静态输入 scale 的路由专家即使 RTN 也要 `moe_expert_stats.json`。同时要 H 就一起采，
  只要峰值走轻量的 `calibrate`；两项都不要就跳过。按 `enable_mtp` 查对应统计。
- **校准产物是共享的**：仅复用同一 `cache_dir` 下通过校验的产物。不要手工指定统计目录。
  配比、长度、采集过滤器或采集上限变了，核对 `inputs.data.sha256`、`inputs.calibrate` 和新键。
- 先看权重、H、KV 和临时分片的预算。`tp_size` 不超过授权可见卡数，`max_num_seqs` 控并发，
  `num_workers` 是转换进程数。H 不在 KV 预算里，不把两个满载作业塞到同一组卡上。
- `dataset.num_samples` 控制校准脚本实际读多少条 PTQ 样本。**必须等于生成好的
  `dataset.data_path` 行数**（`0` 表示全读）。只读前缀会破坏 topic 配额和覆盖。
  条目多/context 长时优先调 `max_tokens_per_module`、`rows_per_expert` 或 `row_stride`
  控采集预算。`expert_quota` 控制专家达到行预算的比例，不是数据来源配额。
- 纯文本 vLLM GPTQ 每行至少 16 token。检查主干 GPTQ 的过滤器和草稿的 `enable_mtp`；
  只量化 RTN 草稿时不为它额外采 H。
- vLLM 缓存在 `SAVE_ROOT/.calibration/<key>`。键由基座身份、实际数据、采集参数、运行时版本和
  确定性设置决定。输入与配置不变才用 `--resume`；分片转换复用已完成的分片，原生 HF PTQ 失败后整次重跑。

**预检模式到此停止。** 搜索模式先确认 BF16 下游基线和 §4.2 自比，再执行 `"${ptq[@]}"`。

- 量化完立刻查三件事：`out/config.json` 存在、`config_groups` 的层集合正确、
  分片和量化字段齐全。核对 `group_hits`、`quantized_tensors`（如有）、`fallback_layers` 和
  `gptq_fallbacks`。GPTQ 意外退到 RTN 默认不允许，别提高限额掩盖缺 H。

---

## 4. QDQ emulation 打分

### 4.1 验证集：按基线评测任务的 topic 抽

KL 要在"你要保的那个能力"上测。用同领域独立开发文本、对话或固定 `input_ids`；
校准、KL 验证、下游验证、最终 holdout 样本必须互斥。按来源、题号和规范化题干排重。
`build_val_set.py --input <来源>=<文件>` 可重复指定；固定 `--seed`、`--per-source` 和
`--max-tokens`。`(source,id)` 必须唯一。文本 KL 不证明视觉能力。

### 4.2 怎么打分

先 `kl_score.py ref`，再独立 `score --bf16`（完整命令见 §8）。两次都不加候选或消融参数。
`baseline/ref/ref.npz` 是分布参考，`self_check.json` 是自比证据；`baseline/metrics.json`
是下游基线。`report.py --baseline anchor` 是量化锚点，三者别混。

- 权重已打包、算子原生执行、激活也进行了舍入是三个不同的结论。`kernels` 是请求，
  `execution.workers` 才是实测。核对每个 rank 的内核、激活精度、尺度和命中数。
- 支持的专家格式用 `--moe-backend emulation` 时按格式使用静态或分块尺度。
- `--moe-backend emulation_pertoken`：激活 per-token 动态 global scale。
  只对适用格式生效，gate/up 按 token、down 按路由后的 token/专家对。MXFP8 专家的块尺度不变。
  不同口径不能混排。
- MXFP8 Linear 显式仿真用 `--linear-backend emulation`，需要激活舍入再加 `--mxfp8-linear-qdq`。
  失败即停，不切到 `auto` 继续混排，仿真时间不能当原生吞吐。
- 诊断可用 `--moe-weight-only`、`--moe-ablate-proj`、`--moe-mxfp4-proj` 或
  `--routed-expert-mxfp8 w|wa`，适用范围看 [QDQ 说明](../../tools/autoquant/judger/emulation/README.md)。
  后缀是 `score.sh` 的输入，不是 checkpoint 名。独立目录、唯一 `--name`，每次只改变一个轴。
  同一磁盘权重用 `report.py --ablation --baseline ... --per-source`，不能拿探针出卡。
- `score.sh` 单机串行，默认 `SKIP_DONE=1`。只有权重、参考、协议、样本和统计都一致才可跳过。
- **显存没释放时，先怀疑自己的残留进程，不要先怀疑别人占卡。** 只处理自己的作业。
- **显存不够时先分清是权重还是激活**：同一模型换格式后权重变化可能很小，而 emulation 的
  激活峰值能翻几倍。降 `--gpu-memory-utilization` 只按比例缩预算，缩不掉固定峰值。
  要判断卡在哪一项，看日志里的 `Model loading took` 与 `Available KV cache memory` 倒推：
  `预算 − 权重 − KV余量` 就是激活+其他。若这一项明显大于预期，瓶颈是激活不是权重。
  激活峰值随每次 forward 的 token 数走，所以要压它得调 **`max_num_batched_tokens`**
  （chunked prefill 的分块），**不能动 `max_model_len`**（改口径，与已有结果不可比）。
  改推理口径、k、验证样本或确定性设置时另建实验组，重建参考、自比和候选对照。
- 结果：`<run_dir>/kl/kl_<variant>.json`；汇总用 `report.py --baseline anchor --per-source`。

例：§1.2.4 的 Linear 激活对照。两次都读 `checkpoints/<v>/out`，显式放到同一诊断目录，
不要把探针混入正式候选的 `kl/`。两次共用 §8 的 TP、k 和其它推理参数。

```bash
diag="$RUN_DIR/diagnostics/$v"
RUN_DIR="$RUN_DIR" OUT="$diag" bash tools/autoquant/judger/score.sh "$v" "$v@act" -- \
  --tp "$TP" --max-num-seqs 1 --k "$K" --linear-backend emulation
python3 tools/autoquant/judger/report.py --kl-dir "$diag" --baseline "$v" --ablation --per-source
```

### 4.3 打分指标

#### 全部字段汇总

打分器对每个样本报出下面这些，另外给 `mean`、`mean_<source>` 的分组平均。
字段定义见[打分器说明](../../tools/autoquant/judger/README.md#reading-the-scores)，
实现见 [metrics.py](../../tools/autoquant/judger/metrics.py) 的 `score_sample()`。

| 类别 | 字段 | 一句话 |
|---|---|---|
| **散度** | `fkl` | 前向 KL：参考有质量而候选没有的地方惩罚重 ← **主指标** |
| | `rkl` | 反向 KL：候选有质量而参考没有的地方敏感 |
| | `jsd` | JS 散度，对称有界 |
| | `fkl_stable` | 同输入不同算术路径，仅作诊断 |
| | `fkl_formula_err` | `abs(fkl_stable − fkl)`，检查数值计算，不是截断误差 |
| **翻转** | `top1_flip` | 贪心 token 与 BF16 不同的位置比例 |
| | `ent_w_top1_flip` | 按参考熵加权的翻转率 ← **主指标** |
| | `ent_ref` | 参考侧平均熵（上下文，不同 topic 熵水平不同） |
| **似然** | `nll` / `ppl` | 候选在真实下一 token 上的 NLL；`ppl = exp(mean nll)` |
| | `nll_cov` / `ppl_cov` | **只统计两侧 top-k 都覆盖的位置**，要同时看覆盖率 |
| | `nll_ref` / `ppl_ref` | 参考模型自己的同口径值 |
| | `nll_ref_cov` / `ppl_ref_cov` | 参考模型的覆盖版 |
| | `dnll` | `nll_cov − nll_ref_cov`，正值表示退化 |
| | `covered_positions` / `covered_samples` | 共同命中的位置数 / 有共同命中的样本数 |
| | `coverage` | 目标 token 同时落在两侧 top-k 内的比例 |
| | `target_in_topk` | 目标 token 落在参考侧 top-k 内的比例 |
| **元信息** | `positions` | 参与统计的位置数（token 数 − 1，位置 0 无预测） |
| | `ref_tail` / `cand_tail` | 两侧平均尾部概率，**太大则近似不成立、该样本不可信** |
| | `id` / `source` | 样本标识与来源 |

#### 选型就看两个

| 主指标 | 为什么 |
|---|---|
| **`fkl`** | 前向 KL 衡量"参考分布的信息丢了多少"，`mean_t Σ p log(p/q)` |
| **`ent_w_top1_flip`** | `Σ H_t·flip_t / Σ H_t`，`H_t` 是参考熵，**高熵位置权重大** |

两者**都要看**，而且可能给出不同答案。都越低越好；打架时以与下游评测相关性更好的那个为准。
不编固定换算系数，不被同时压过的候选交给下游复验。

其余字段的用途：

| 场景 | 看什么 |
|---|---|
| 有没有塌缩/发散 | `jsd`、`rkl` 是否暴涨 |
| 近似还成不成立 | `ref_tail` / `cand_tail` 够不够小；`fkl_formula_err` 是否异常 |
| 似然是否灾难性退化 | `nll_cov`（**不是** `nll`），配 `coverage` 一起看 |

**NLL 不作选型主指标**。目标 token 不在 top-k 内时，logprob 是尾部均分的近似。
`nll_cov` 的覆盖集合也会变。无覆盖时为 `null`，不能当作零损失；PPL 是平均 NLL 的指数。

同一 `input_ids` 做 teacher forcing，首 token 无预测。散度用两侧 top-k 并集，各自缺失的 ID
均分本侧尾部质量，再归一化。先对位置求均值，再对样本等权平均。任一样本任一侧的平均尾部质量
超过 `--max-tail`（默认 0.10）即 `quality.rankable=false`，只诊断不选型。增大 k 后重跑。

**绝对不要跨 topic 比绝对 KL**：两个 topic 的分布、token 数、熵水平、截断偏差量级都不同，
只在同 topic 内做配对相减。

**打分方法学的硬约束**（统计性质，不随模型变）：

- **偏差 ≠ 方差**：加大 `k` 主要改变截断偏差，不能代替增加独立样本。
- 排序看**逐样本配对差的 t 值**，不只看均值差；`|t| < 2` 暂视为平局，这是经验判据，不是下游准出线。
- 样本量决定能分辨多小的差：分辨不了就加样本，加不动就直接以 Bench 为准。
- **不要用未经检验的 k 给层排序**：单层的效应量常和噪声同量级，排序会翻。

**两个必须在自己基座上重做的校验**：

1. **BF16 自比**：BF16 对自己打分，`fkl` 与 `top1_flip` 必须**恰好 0**。
   不是 0 说明确定性没开或链路有问题，此前任何候选分数都不作数。
2. **分辨率标定**：拿一条已知差异的配对测 2σ 分辨率；目标效应小于它就不足以定论。

task 侧的判据（掉点预算、各数据集噪声、某模型能过多少分）属于实验数据，
用之前从**当前**的评测任务现查，**不要沿用历史值**。

---

## 5. 建模型卡片

先看 §7 的评测结论。只有 `done` 且在 `summary.json` 的 `eligible` 里才建卡：

```bash
python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR" card "$v" --note "$evidence"
```

### 命名规范

**实验名（exp_name）= 变体 id = ckpt 父目录名 = `expctl.py` 的 `<variant>`**。
配置、状态、KL、评测目录和本地 `RUN_DIR/<variant>/model_card.md` 用同一个名字。`--note` 补充实测
性能、选择依据、限制和复现步骤。复用外部 BF16 基线时，`track.py` 和 `card` 都带相同的
`--baseline-json`，仍要独立自比。只生成本地文件。

---

## 7. 建评测任务与资源

### 7.1 准出判定

**送测之前先确认及格线，否则会按一条不存在的阈值自己卡掉候选。**

`score = 原始指标 × scale`。高分优先：`test >= baseline - allowed_drop`；
低分优先：`test <= baseline + allowed_drop`。比例用 `scale: 100` 时按百分点判定。
`allowed_drop: null` 只报差值。不能拿一项的超额补另一项的缺口，缺结果和裁判失败不算零分或通过。
`unassessed` 表示验证或预算不足，`incomparable` 表示模型、样本或执行口径等不一致。
二者都不是通过。只有 `done` 且有匹配的量化记录、列入 `eligible` 的候选才能建卡。

### 7.4 建任务与跟踪

先按[数据集清单](../../dataset/README.md)和[评测说明](../../evaluation/README.md)选任务。
`dataset/<名称>/question.jsonl` 是题目。专用转换脚本 `prepare_*.py` 和题目放在同一目录；
ARC-Challenge、MMLU-Pro 共用 `evaluation/prepare_eval_data.py`，它也支持其余五套数据集的子命令。
仅有测试集的任务留到锁定后。校准缺某类样本不能从评测集补。

| 任务 | 用法 |
|---|---|
| ARC-Challenge、MMLU-Pro | 附带的是验证样本，检查渲染、标签及选项分布，不能当作独立全量复核 |
| Apex 2025 | 只在本地导入，`math_boxed` 只覆盖有限算术答案 |
| Pencil | `pencil --board` 和 `pencil_board`，按棋盘回放判分 |
| MRCR | 三条样例，按 needle 和长度桶分报，不截断 |
| AA-LCR、CritPt | 只生成待判答卷，不执行答案，不把未判分当通过 |

- **什么叫「全量评测」**：在相同题号、任务版本、模板、解码和推理口径下，跑完用户约定的
  **全部**必选任务。子集单独建目录并重测 BF16，不能替代全量。
- **评测的推进顺序**（别一上来就全量）：
  1. 先在**验证数据集**上评测，先跑敏感来源。
  2. 若该候选**在所有验证数据集上都过线**（每项都满足 §7.1），再跑全量。
  3. 缺题或裁判异常先修复。复测次数和聚合方式事先约定，不能事后挑最高分。
  4. **复测仍无法准出**的，另取同 topic 的独立开发样本，按 §4.1 单独分析，
     定位是哪个能力维度掉点，再指导下一轮优化——**不要靠反复评测猜**。
- 若约定 holdout，**搜索开始前**建 `RUN_DIR/holdout/`。按 `validation_verdict` 锁定唯一
  `ckpt_id`，只把 BF16 与该候选的最终评测放在那里，对原 `RUN_DIR` 重跑 `track.py`。
  保留集不论成败都不得回流调参、补样、挑层或重选。

### 7.5 登记进度：`expctl.py` + `MEMORY.md`（**每次阶段切换都要做**）

`run_ptq.py` 自动登记到 `quantized`，之后由 Agent 登记。`set` 只记账，不替你检查守卫。

```bash
# 一个变体一条记录；阶段一变就调一次
ctl=(python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR")
"${ctl[@]}" ls --json
# 命令失败时：
# "${ctl[@]}" set "$v" --stage failed --note "$reason"
```

- 阶段取值：`pending` / `calibrating` / `quantizing` / `quantized` / `scoring` / `scored` /
  `evaluating` / `done` / `failed`。**失败也要上报 `failed` 并在 `--note` 写原因**，
  否则表上看起来只是"慢"。
- **`<variant>` 必须就是 §5 的 exp_name**，不要另起短名；配置、ckpt、KL、卡片、汇总靠同一个
  字符串串起来，短名会让这五处对不上。
- 与之配套维护 `${WORK_DIR}/MEMORY.md`：当前进度、候选与结论、待确认的问题、**踩过的坑**
  （失败的 TP / 显存 / 参数组合）。通过 `--note` 追加，别手工覆盖。恢复先读它和 `state.json`、
  `manifest.json`。输入、配置和指纹没变才用 `run_ptq.py --resume`，已完成的权重要核对身份。

---

## 8. 完整命令序列（少层回退示例）

以下用 §2.2 的 Qwen3 Dense 示例，只对照第 1 层 Linear 保留 BF16，不涉及专家回退。
在同一个 Bash 会话中分步执行。先选新组 `RUN_DIR`，保存 `RUN_DIR/spec.yaml`，
设置本地基座 `MODEL`、校准 JSONL `CALIB`、独立 KL 样本 `VAL_INPUT`、下游验证 YAML `TASKS`、
`TP`、`K` 和授权的 `CUDA_VISIBLE_DEVICES`。已建同协议参考的组不要重建。
有独立复核时，按 §7.4 在搜索前建好 `holdout/`。

```bash
set -euo pipefail
AQ=tools/autoquant
J="$AQ/judger"
SAVE_ROOT="$RUN_DIR/checkpoints"
ctl=(python3 "$AQ/expctl.py" --run-dir "$RUN_DIR")
# 0) 准备校准数据，生成配置并逐一预检
python3 "$AQ/quant/prepare.py" --src "$CALIB" --hf "$MODEL" --mode chunked --ctx 2048 \
  --seed 0 --out "$RUN_DIR/calibration/ptq_data.jsonl"
gen=(python3 "$AQ/quant/genconfig.py" --spec "$RUN_DIR/spec.yaml" --model "$MODEL" --save-root "$SAVE_ROOT")
"${gen[@]}" --list
variants=(anchor anchor_skip_l1)
"${gen[@]}" --only "${variants[@]}"
for v in "${variants[@]}"; do
  python3 "$AQ/quant/run_ptq.py" --dry-run -c "$RUN_DIR/configs/$v.yaml"
done
```

**预检模式到此停止。** 搜索模式先完成本次 BF16 下游基线和独立自比，失败就停止。

```bash
common=(--tp "$TP" --max-num-seqs 1)
bench=(python3 "$AQ/benchmarks/run.py" --run-dir "$RUN_DIR" --config "$TASKS" "${common[@]}")
"${bench[@]}" --baseline --model "$MODEL"
python3 "$J/build_val_set.py" --model "$MODEL" --input "$VAL_INPUT" --out "$RUN_DIR/val.jsonl" --seed 0
kl=(--run-dir "$RUN_DIR" --val "$RUN_DIR/val.jsonl" --k "$K" "${common[@]}")
python3 "$J/kl_score.py" ref --model "$MODEL" "${kl[@]}"
python3 "$J/kl_score.py" score --bf16 --model "$MODEL" "${kl[@]}"
```

```bash
# 1) 逐个量化（一次一个）
kernels=()  # 候选 KL 和下游评测复用相同参数
for v in "${variants[@]}"; do
  python3 "$AQ/quant/run_ptq.py" -c "$RUN_DIR/configs/$v.yaml"
  # 2) 打分（单机串行），每步登记
  "${ctl[@]}" set "$v" --stage scoring --ckpt "$SAVE_ROOT/$v/out"
  if python3 "$J/kl_score.py" score --name "$v" --model "$SAVE_ROOT/$v/out" "${kl[@]}" "${kernels[@]}"; then
    "${ctl[@]}" set "$v" --stage scored --kl "$RUN_DIR/kl/kl_$v.json"
  else
    "${ctl[@]}" set "$v" --stage failed --note "KL scoring failed"
    exit 1
  fi
done
# 3) 汇总
python3 "$J/report.py" --kl-dir "$RUN_DIR/kl" --baseline anchor --per-source
```

只对入围者执行下面这段，每次显式设置 `v`。验证后看 `report.md`、`summary.json`，
核对逐项掉点、覆盖、回退、实际内核和性能，按 §7.4 复核，满足条件后才执行 §5。

```bash
"${ctl[@]}" set "$v" --stage evaluating
if "${bench[@]}" --variant "$v" --model "$SAVE_ROOT/$v/out" "${kernels[@]}"; then
  "${ctl[@]}" set "$v" --stage done --eval "$RUN_DIR/eval/$v/metrics.json"
  python3 "$AQ/track.py" --run-dir "$RUN_DIR"
else
  "${ctl[@]}" set "$v" --stage failed --note "Downstream evaluation failed"
  exit 1
fi
```

---

## 9. 文件地图

[任务模板](../../tools/autoquant/PROMPT.md) · [中文导读](../../tools/autoquant/README_cn.md) ·
[安装和完整运行示例](../../tools/autoquant/README.md)

| 路径 | 作用 |
|---|---|
| [judger/kl_score.py](../../tools/autoquant/judger/kl_score.py) | QDQ KL 打分（ref / score 两个子命令） |
| [quant/genconfig.py](../../tools/autoquant/quant/genconfig.py) | spec.yaml → 一批 PTQ YAML，并按真实索引校验每组命中数（0 即失败） |
| [judger/report.py](../../tools/autoquant/judger/report.py) | 任意分组汇总：绝对值 / 配对 ΔKL 与 t / 按 topic 拆开 |
| [quant/splice.py](../../tools/autoquant/quant/splice.py) | 按层拼两个已量化基座（`--mode trunk`） |
| [check_runtime.py](../../tools/autoquant/check_runtime.py) / [adapters](../../tools/autoquant/quant/adapters/__init__.py) | 预检环境与模型适配 |
| [quant/prepare.py](../../tools/autoquant/quant/prepare.py) / [mix_calib_quota.py](../../tools/autoquant/quant/mix_calib_quota.py) / [check_calib_data.py](../../tools/autoquant/quant/check_calib_data.py) | 渲染、按配额混合、验数据 |
| [quant/run_ptq.py](../../tools/autoquant/quant/run_ptq.py) / [recipe.py](../../tools/autoquant/quant/recipe.py) | 预检、采集、量化和导出审核 |
| [judger/build_val_set.py](../../tools/autoquant/judger/build_val_set.py) / [score.sh](../../tools/autoquant/judger/score.sh) | 固定轨迹、批量打分 |
| [judger/emulation/](../../tools/autoquant/judger/emulation/README.md) / [metrics.py](../../tools/autoquant/judger/metrics.py) | QDQ 和指标实现 |
| [judger/gen_sensitivity.py](../../tools/autoquant/judger/gen_sensitivity.py) | 逐层扫描、连续块及权重/激活消融的 JSON（§1.2.6） |
| [benchmarks/run.py](../../tools/autoquant/benchmarks/run.py) / [评测集准备](../../evaluation/prepare_eval_data.py) / [独立生成](../../evaluation/generate_answers.py) | 下游对照；专用文本或 QDQ 生成用 `run.py generate` |
| [expctl.py](../../tools/autoquant/expctl.py) / [track.py](../../tools/autoquant/track.py) | 记录阶段、检查准出和生成本地模型卡 |
