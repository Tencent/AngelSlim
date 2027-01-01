# Quantization Algorithms and Formats

This reference documents what `angelslim/compressor/quant/` actually supports in this
repository. Unimplemented literature methods are listed at the end to prevent invalid
YAML recipes.

---

## 0. Two Quantization Pipelines

AngelSlim has two independent quantization paths with different YAML schemas and
capabilities. Confirm which pipeline a recipe uses before editing.

| | A. `PTQ` (native HF) | B. `PTQWeightOnly` (vLLM calib + sharded export) |
|---|---|---|
| YAML entry | `compression.name: PTQ`, e.g. `quantization.name: int4_gptq` | `compression.name: PTQWeightOnly`, `quantization.name: mixed` |
| Execution | Loads HF model and applies one whole-model recipe | Optional vLLM calibration, then sharded safetensors conversion |
| Algorithm | Fixed by `quantization.name` | Per-group `algorithm`, with optional transform prefix |
| Mixed precision | Single recipe for the whole model | Per-module `config_groups` with `targets` routing |
| Implementation | [ptq.py](../../../angelslim/compressor/quant/ptq.py) | [ckpt_convert/convert.py](../../../angelslim/compressor/quant/ckpt_convert/convert.py) |

Sections 1–6 describe **Path B (`PTQWeightOnly`)**, which is the primary path for
mixed-precision search. Section 7 summarizes **Path A (`PTQ`)**.

---

## 1. Formats (`PTQWeightOnly`)

`config_groups.<name>.format` selects a format from
[formats/\_\_init\_\_.py](../../../angelslim/compressor/quant/ckpt_convert/formats/__init__.py):

| `format` | Bits | Weight scale granularity | Activations | Exported scheme | Extra keys |
|---|---|---|---|---|---|
| `fp8_block` | W8 | 2D block (default `[128, 128]`) | Unquantized or runtime W8A8 | `float-quantized` | `block_size`, `scale_fmt` |
| `int8_channel` | W8 | Per-channel (GPTQ scan width 128) | Unquantized | `int-quantized` | — |
| `int4_group` | W4 | Per `group_size` inputs, BF16 scale (default 128) | `act: none \| fp8` | `pack-quantized` | `group_size`, `act` |
| `mxfp4` | W4 | Per 32 inputs, uint8 E8M0 exponent | `act: none \| mxfp8` | `mxfp4-pack-quantized` | `group_size` (32), `act` |
| `mxfp8` | W8 | Per 32 inputs, uint8 E8M0 exponent | Dynamic, same granularity | `mxfp8-quantized` | — |

Packed 4-bit formats that require static input scales (`needs_act_stats = True`) must
collect activation maxima during calibration even when using `rtn`.

### Why MX formats skip scale search

`mxfp4` and `mxfp8` store E8M0 power-of-two block scales. Because floating-point grids
are self-similar under powers of two, shifting a block scale by an octave does not
improve normal-value relative precision. Do not spend search budget on `alpha_list`
for MX groups; reserve `alpha_list` for formats with adjustable floating-point scales
such as `fp8_block` and `int4_group`.

---

## 2. Algorithms and Transforms

### 2.1 Supported steps

| Step | Scope | Role |
|---|---|---|
| `rtn` | Weights | Round-to-nearest using the group's block/channel scale. |
| `gptq` | Weights | Column-wise OBS error compensation; requires collected Hessians. |
| `smooth` | Linear (offline folded) | Migrates activation outliers to weights via power-of-two scales. |
| `awq` | Linear (offline folded) | Searches power-of-two scales from channel `mean(abs(x))`. |
| `r1_rot` | Global residual stream | Block Hadamard rotation folded offline across all residual branches. |
| `ostquant` | Trunk Linear / MoE (experimental) | Learned block orthogonal rotation + diagonal scale; requires online hooks. |
| `flatquant` | Trunk Linear / MoE (experimental) | Learned invertible Kronecker factors + optional clipping; requires online hooks. |

### 2.2 Valid combinations and controls

Each group's `algorithm` takes either `[quantizer]` or `[transform, quantizer]`,
ending in `rtn` or `gptq`. Never stack multiple transforms or use a transform alone.

```yaml
variants:
  awq_gptq:
    groups: {moe_fp8: {algorithm: [awq, gptq]}}
  r1_rot_gptq:
    groups: {linear_mxfp8: {algorithm: [r1_rot, gptq]}}
    calibrate:
      args:
        enable_mtp: false
        r1_rot: {block_size: 128}
  ostquant_gptq:
    groups: {linear_mxfp8: {algorithm: [ostquant, gptq]}}
    calibrate:
      args:
        smooth:
          num_samples: 16
          sample_tokens: 128
          ostquant: {block_size: 64, steps: 20, lr: 0.01, loss: nmse}
  flatquant_block_gptq:
    groups: {linear_mxfp8: {algorithm: [flatquant, gptq]}}
    calibrate:
      args:
        smooth:
          num_samples: 16
          sample_tokens: 128
          flatquant:
            reconstruction: block
            block_tokens: 8
            block_size: 128
            steps: 20
            lr: 0.01
            learnable_clipping: {weight: true, activation: true, init_ratio: 0.99}
```

- **`smooth` and `awq` constraints** (enforced in `build_groups()`):
  - Require non-legacy export, `format: fp8_block` with `block_size: [128, 128]` and
    `scale_fmt: float`, and **no `alpha_list`** in the same group.
  - Folded compensation pairs ([struct.py](../../../angelslim/compressor/transform/smooth/struct.py))
    cover attention projections and `shared_experts.up_proj -> down_proj`.
  - **Routed experts are not supported** for offline `smooth`: `stats_search.py` warns
    and skips them (silent no-op). Verify `genconfig.py` reports nonzero resolved
    tensors and inspect `smooth/search.json` for identity fallbacks (`selected_alpha = 0`).
  - `awq` here is an offline Linear prefix, distinct from native `PTQ`'s `int4_awq`.
- **`r1_rot` constraints**:
  - Enabling `r1_rot` on any trunk group rotates the **entire** residual stream,
    including unquantized branches. `block_size` must be a power of two dividing the
    hidden width.
  - Checkpoints with channel-wise residual updates that do not commute with a
    block Hadamard rotation are not eligible for offline R1. Disabling draft
    layers does not remove those updates.
  - Cannot share a run with local transforms (`smooth`, `awq`, `ostquant`, `flatquant`)
    or formats requiring static input scales. Cannot be spliced across non-R1 checkpoints.
- **`ostquant` and `flatquant` constraints**:
  - Supported formats in `convert.py`: `fp8_block` (128x128 float scales), `mxfp8`,
    and `int4_group` (`act: fp8`, positive `group_size`).
  - `block_size` must divide every local input width after TP sharding.
  - `flatquant.reconstruction`: start with `linear`; `subblock` replays gated
    attention, shared MLP, or routed MoE pairs separately; `block` replays coupled
    shared + routed MLP branches together when they share input. Both require aligned
    samples; gated attention requires an exposed pre-gate hook.
  - Routed replay accepts batched experts or a complete set of per-expert gate, up
    and down weights. Match the checkpoint keys in `targets`, not the fused runtime names.
    Collect at least `2 * block_tokens` rows for equally sized fit and validation sets;
    smaller samples split the available rows in half (minimum two). If held-out RTN
    error does not improve by `minimum_gain`, the entire block reverts to identity
    without clipping. Check `validation` and `fallback` in `smooth/search.json`.
  - `learnable_clipping` learns per-projection W/A clipping ratios on block/subblock
    modes (off by default for `linear`). Final GPTQ still uses transformed Hessians
    `M^T H M` without recollecting H for nonlinear clipping; judge by exported KL.
  - Both export `out/angelslim/linear_transforms.safetensors` and require **online
    activation hooks** on every TP rank. Use eager execution and modular Triton for
    routed transforms; for MXFP8 experts use `--moe-backend emulation` so compensation
    runs before activation rounding. Restrict deployable shortlists to fully folded or
    untransformed checkpoints unless the target runtime installs the hooks.
  - Repeat greedy decoding on the same candidate before attributing a regression to
    a transform. If MXFP8 Linear outputs vary on identical inputs, compare with
    `--linear-backend emulation --mxfp8-linear-qdq` on the same checkpoint.
    Verify W8A8 in the worker profile; emulation alone may round only weights.
- **Controlled comparisons**: Always compare `[transform, quantizer]` against plain
  `[quantizer]` on the exact same modules, calibration data, validation prompts and
  runtime backend. Never accept a silent RTN fallback for a transformed GPTQ group.

### 2.3 GPTQ parameters

Configure under `config_groups.<name>.gptq` (or top-level `quantization.gptq` as default):

| Key | Default | Meaning |
|---|---|---|
| `damp` | `0.05` | Diagonal Hessian damping ratio |
| `batch_rows` | `131072` | Rows processed per batch |
| `mode` | `per_column` | `per_column` (strict column-wise OBS) or `static_groups` (group-wise rounding, inter-group compensation only) |

---

## 3. Calibration-Side Hessian Weighting and KV-Cache Search

These options live under `compression.calibrate.args` and do not change weight formats.
Changing any weighting option alters H and requires a fresh calibration cache key.

### 3.1 Router-gate weighting (AGQ)

For routed MoE experts, [hessian.py](../../../angelslim/compressor/quant/vllm_calib/hessian.py)
supports affinity-guided weighting via `moe_row_weights()`:

```yaml
compression:
  calibrate:
    args:
      gate_weight: router
      gate_weight_power: 1.0
```

- `gate_weight_power: 1.0` weights by router score `g`; `2.0` aligns with squared layer
  output error `(g * d)^2`. Both are worth sweeping on weight-sensitive experts.
- Negligible overhead (no extra forward pass); affects routed experts only.
- `wsum` tracks the weighted denominator while `counts` still records raw row counts
  for the rank floor `min_tokens_factor * dim`. Do not conflate the two in logs.

### 3.2 Token-distribution weighting

[token_weights.py](../../../angelslim/compressor/quant/vllm_calib/token_weights.py)
computes `H = X^T diag(w) X / sum(w)` across all hooked modules and can combine
multiplicatively with `gate_weight: router`:

```yaml
compression:
  calibrate:
    max_num_seqs: 1
    args:
      token_weight: high_entropy
      token_weight_floor: 0.25
      token_weight_power: 1.0
      token_weight_window: 0
      token_weight_num_logprobs: 8
      token_weight_temperature: 1.0
```

| Mode | Score definition | Focus |
|---|---|---|
| `entropy` | `1 - clip(H_tok / H_P90, 0, 1)` | Confident (low-entropy) tokens |
| `high_entropy` | `clip(H_tok / H_P90, 0, 1)` | Uncertain (high-entropy) tokens |
| `fisher` | `1 - sum(p^2) - tail^2 / (V - K)` | Upper bound on softmax Fisher trace |
| `margin` | `exp(-(log p1 - log p2) / temperature)` | Close top-two predictions (`num_logprobs >= 2`) |

- Scores map through `floor + (1 - floor) * score^power` and normalize to corpus mean 1.
  Input row `t` aligns to `prompt_logprobs[t + 1]`; the final token gets weight 1.
- Requires an extra BF16 prefill pass, `max_num_seqs: 1`, and disabled prefix caching.
- **Rank safety valve**: `VLLM_HESSIAN_MIN_TOKENS_FACTOR` (default `2`) sets the minimum
  effective rows (`2 * in_features`) before dumping H; modules below the floor fall back
  to RTN.
- **Online smooth replay**: If a model uses online MoE smoothing, set
  `VLLM_MOE_ONLINE_SMOOTH_PATH` only when matching an online-smoothed runtime; unset it
  for standard BF16 references (`run_ptq.py` rejects it on standard BF16 runs).

### 3.3 KV-cache statistics and FP8 scale search

Handled by the lightweight calibration path
([calibrate.py](../../../angelslim/compressor/quant/vllm_calib/calibrate.py) +
[kv_search.py](../../../angelslim/compressor/quant/vllm_calib/kv_search.py)),
orthogonal to weight quantization:

| Key | Default | Meaning |
|---|---|---|
| `kv_only` | `false` | Collect KV statistics only |
| `kv_granularity` | `per-tensor` | `per-tensor` or `per-head` |
| `search_kv_scale` | `false` | Grid-search FP8 KV scale multiplier minimizing fake-quant MSE |
| `search_kv_num_samples` | `64` | Samples used for KV scale search |
| `search_kv_min_multiplier` / `max_multiplier` | `0.8` / `16.0` | Search interval |

Verify that the output contains K and V statistics before tuning. These hooks
observe separate K/V tensors, not the compressed latent cache used by sparse MLA.

---

## 4. Per-Unit Conversion Order (`Converter._quantize`)

Understanding execution order clarifies how transforms, `alpha_list`, and GPTQ interact:

1. Read weights (dequantize FP8-block source checkpoints to BF16 first).
2. Apply offline `smooth` / transform if configured.
3. Compute global scale for formats that use one (fused `gate`/`up` share one).
4. Look up activation maxima if `needs_act_stats` is true.
5. Load Hessian for `gptq`: transform H by input scale, damp diagonal, Cholesky-factor.
   Missing H records `no_hessian` and falls back to RTN (transformed groups error instead).
6. Iterate column groups: select block scale (flat L2 over `alpha_list` when configured)
   on the **already compensated** block, then round and propagate error (`per_column` or
   `static_groups`).
7. Pack low-bit codes and write weight/scale tensors.

---

## 5. `config_groups` Routing Semantics

`Router.route(name)` evaluates every tensor name in strict order:

1. **`ignore_layers` wins unconditionally** -> tensor stays BF16.
2. **`config_groups` in YAML declaration order** -> first match wins; place narrower
   rules (such as specific fallback layers) **before** broader rules.
3. Pattern syntax: `re:<regex>` uses `re.match` (anchored at start); plain strings use
   substring matching (`pattern in name`).
4. Unmatched tensors pass through as BF16 silently. Always verify match counts with
   `genconfig.py --list` and `run_ptq.py --dry-run`.

---

## 6. Native `PTQ` Pipeline (Path A)

Path A dispatches a single whole-model method by `quantization.name` (no `config_groups`
or `alpha_list`). Use `tools/autoquant/quant/recipe.py` to check AutoQuant CLI support.

| `quantization.name` | Algorithm | Implementation |
|---|---|---|
| `int4_awq` | AWQ channel scaling + optional `mse_range` | `modules/awq/awq.py` |
| `int4_gptq`, `int4_gptaq` | GPTQ / asymmetric outlier-aware GPTAQ | `modules/gptq/` |
| `fp8_static`, `fp8_dynamic`, `fp8_blockwise` | FP8 with static/dynamic/blockwise scales | `modules/fp8/` |
| `fp8_lepto` | LeptoFP8 activation scale search (ratio grid 8..20) | `modules/fp8/lepto_fp8.py` |
| `int8_dynamic` | Dynamic-activation INT8 | `modules/int8/` |
| `w4a8_fp8` | 4-bit weight + FP8 activation | `modules/fp8/fp8.py` |
| `daq` | Data-free delta-aware scale search (standalone entry) | `modules/daq/daq.py` |

- **SpinQuant** ([spin.py](../../../angelslim/compressor/transform/rotation/spin.py)):
  runs before Path A algorithms via `TransformFactory`. `R1`, `R2`, and `R4` are
  implemented; **`R3` raises `NotImplementedError`**.
- **SmoothQuant** in Path A is orthogonal (`quant_helpers: [smooth]`, `smooth_alpha`).

---

## 7. Not Implemented in This Repository

Do not write YAML keys for methods absent from this codebase:

- Hessian-weighted block scale search (`scale_search: {weight: imatrix|gptq|best}`)
  and discrete FP8 codepoint scale search
- Transformers sequential mixed GPTQ (`GuidedQuant`, `--stage sensitivity`, `--stage score`)
- Full learned QuaRot / SpinQuant training (Path B supports fixed `r1_rot` only)
- OmniQuant LWC, AutoRound, DuQuant, ParoQuant
- MoEQuant EBSS, EAQuant routing consistency (AGQ `gate_weight: router` **is** implemented)
- Per-expert mixed precision within one layer (vLLM requires one scheme per routed layer)
- Automated evolutionary/RL searchers (NSGA-II, AutoQS)
- **Unwired observers**: `EMAObserver`, `HistObserver`, and `AbsMaxTokenWiseActObserver`
  exist under `angelslim/compressor/quant/observers/` but are not wired to any YAML key.
