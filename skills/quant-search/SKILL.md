---
name: quant-search
description: Search local AngelSlim PTQ recipes for Qwen, GLM and HY4. Compare layer and projection sensitivity, calibrate, export, score with KL and QDQ, validate downstream tasks and resume runs.
disable-model-invocation: true
---

# AngelSlim quantization search

Use the current checkpoint, data and task settings to establish baselines, noise and
drop budgets. Do not reuse results from a different experiment.

## Workflow

Use the [task prompt](../../tools/autoquant/PROMPT.md) to confirm the model, calibration
sources, target precision, priority topics, validation tasks, budgets, devices, time and
candidate limit. The agent chooses experiments. The CLI runs them and records the evidence.

1. **Design the search** (§1). Separate weight and activation errors before changing the
   algorithm, scale search or layer coverage.
2. **Select calibration data** (§3.1). Check coverage and fill gaps from approved sources.
3. **Calibrate and quantize** (§§2–3). Collect Hessians (H) and activation peaks as needed.
   Share statistics only across variants with the same cache key.
4. **Score** (§4). Shortlist candidates using forward KL and entropy-weighted top-1 flips.
5. **Evaluate, then create a card** (§§7 and 5). Start with sensitive tasks. Run the full
   suite only after all screening tasks pass (§7.4).
6. **Investigate regressions**. Change one factor and repeat from step 3. For persistent
   losses, score independent development samples from the affected topic (§4.1).
7. **Stop** when a candidate passes the full suite, the budget runs out or a required
   input is missing. Report the closest candidate, remaining gaps and untested tasks.

Choose the requested mode:

- **Plan**: read only. Do not create directories or start jobs.
- **Preflight**: prepare approved data and candidate YAMLs. Stop after `run_ptq.py --dry-run`.
- **Search**: preflight, measure BF16 downstream results and verify the KL reference with
  an independent self-check. Start with the anchor and one controlled change. Confirm the
  exports reload and the scores can resolve the difference before expanding the search.
  Count failures and ablations against the budget. Never publish artifacts automatically.

### Stages and prerequisites

Use the `expctl.py` stages (§7.5). Check the evidence before each transition.

| Transition | Required evidence |
|---|---|
| `pending` → `calibrating` | `configs/<v>.yaml` passes shard, data and routing checks and needs vLLM collection. |
| `calibrating` → `quantizing` | Verify the required `hessian_meta.json`, referenced shards and expert statistics (§3.2). |
| `pending` → `quantizing` | `inputs.collector` is `none` (data-free) or `hf` (calibration inside conversion). |
| `quantizing` → `quantized` | Check `out/config.json`, weight shards, coverage and fallbacks. `manifest.json` contains `ckpt_id`. |
| `quantized` → `scoring` | Verify the BF16 task baseline and `baseline/ref/self_check.json`. |
| `scoring` → `scored` | `kl_<v>.json` is complete and the BF16 self-check passed. |
| `scored` → `evaluating` | `quality.rankable=true` and the candidate made the shortlist. |
| `evaluating` → `done` | All required validation tasks finished and `eval/<v>/metrics.json` is complete. |

**`done` does not mean `pass`.** Record completed runs even when their scores fail the
budget. Use §7 for acceptance. Creating a card is not a stage.

For the next iteration:

- `scored` → `quantizing`: change the algorithm, format or layer selection if KL is poor.
- `evaluating` → `calibrating`: when coverage, `ctx` or collection limits explain a
  regression, collect fresh statistics and check `cache_dir`.
- `evaluating` → `scoring`: isolate a persistent regression by topic (§4.1).
- `failed` → `pending`: address the cause, such as memory pressure, empty targets,
  missing images or a load failure. Record it with `--note`.

Use a new name and repeat preflight whenever the config or inputs change. Keep prior results.

## 0. Tools

Run from the repository root with authorized local models, data and devices.
`RUN_DIR=<WORK_DIR>/<group>` groups experiments with one base model, reference and
evaluation protocol. `SAVE_ROOT` defaults to `RUN_DIR/checkpoints`; `v` names a variant.
Paths below are relative to `tools/autoquant/`. See `--help` and the file map (§9).

| Task | Tool | Key arguments |
|---|---|---|
| Check runtime | `check_runtime.py` | `--model` checks versions, registration and config parsing. |
| Prepare data | `quant/prepare.py` | `--src` or `--dataset`, `--hf`, `--ctx`, `--mode` |
| Mix and validate data | `quant/calib_data.py` | `mix -c <quotas> --out <jsonl>`; `check -c <recipe>` or `check --data <jsonl> --hf <model>` |
| Generate variants | `quant/genconfig.py` | `--template` or `--spec`, `--list`, `--only` |
| Calibrate and quantize | `quant/run_ptq.py` | `-c`, `--dry-run`, `--resume` |
| Splice layers | `quant/splice.py` | `--run-dir`, `--base`, `--from`, `--layers` |
| Build validation data | `judger/build_val_set.py` | `--input`, `--model`, `--per-source`, `--seed` |
| Score | `judger/kl_score.py`, `judger/score.sh` | `ref`, `score --bf16`, `score --name`; see §4.2. |
| Compare | `judger/report.py`, `judger/gen_sensitivity.py` | `--kl-dir`, `--layers-of`, `--group`; `--per-source` for reports. |
| Evaluate | `benchmarks/run.py` | `--config`, `--baseline` or `--variant` |
| Track and document | `track.py`, `expctl.py` | `--run-dir`; `set`, `ls` and `card` for `expctl.py`. |

When resuming, read `WORK_DIR/MEMORY.md` and `RUN_DIR/<v>/state.json`, then inspect the artifacts:

```bash
python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR" ls --json
```

Check `RUN_DIR/configs/<v>.yaml` and `RUN_DIR/<v>/manifest.json` for the recipe, data
and target counts. Weights live in `SAVE_ROOT/<v>/out/`. Distinguish distribution
scores in `kl/kl_<v>.json` from downstream results in `eval/<v>/metrics.json`.

## 1. Design the search space

Set the acceptance criteria before choosing variables. Use the user's per-task budgets
and required capabilities, not historical scores.

1. Change **one factor at a time**. Changing Linear and MoE together confounds the result.
2. Promote routed experts by **whole layer**. Use one scheme for every expert and all
   gate/up/down projections in that layer. Single-projection probes are diagnostic only.
3. Confirm the fallback budget first. Test several counts below the cap; the cap is not a target.
4. See §1.1 for supported settings and §1.2 for layer selection.

### 1.1 Quantization algorithms

#### Identify the pipeline

| Setting | Native `PTQ` | `PTQWeightOnly` with `mixed` |
|---|---|---|
| YAML | `compression.name: PTQ`, e.g. `quantization.name: int4_gptq` | `compression.name: PTQWeightOnly`, `quantization.name: mixed` |
| Algorithm | Selected by `quantization.name` | `algorithm`; the group value overrides the global value |
| Coverage | One recipe per model | `config_groups` route individual modules |

Use `PTQWeightOnly` for HY4. For Qwen and GLM, check the selected template.
`PTQWeightOnly / fp8_blockwise` uses its own target suffixes and supports per-layer
Linear exclusions, not `mixed` group overrides.

#### Search variables

The first four settings belong to `config_groups`. See §3.1 for data mix, context and H limits.

| Variable | Options | How to compare |
|---|---|---|
| Format | `fp8_block`, `int8_channel`, `int4_group`, `mxfp4`, `mxfp8`, subject to model support | Check bit width, scale granularity and activation policy. |
| Algorithm | `rtn`, `gptq` | Tune `damp` separately from `per_column` vs `static_groups`. |
| Scale search | `alpha_list` where supported | Compare no search against finite positive values including 1.0. |
| Grouping | `targets` per group | Assign one format and algorithm to each group. |
| Layer splicing | Compatible exported checkpoints | Swap isolated expert shards for a quick comparison (§1.2). |

`gptq.mode: per_column` compensates after each column. `static_groups` compensates
later groups after quantizing a full group. `batch_rows` controls conversion memory,
not calibration sample count. Check the [converter formats](../../angelslim/compressor/quant/ckpt_convert/formats/__init__.py)
and run the model checks in [recipe.py](../../tools/autoquant/quant/recipe.py).

#### Five configuration rules

1. Use only `rtn` or `gptq` in the local `mixed` search. Do not put a native PTQ method
   in `algorithm`.
2. Check the template's granularity. For `fp8_block`, verify the two-dimensional
   `block_size` and `scale_fmt`. For `int4_group`, check that `group_size` divides the
   input width and verify the activation policy. Use a compatible template for each format.
3. MX block scales use E8M0 powers of two. Compare `alpha_list: [2.0, 1.0, 0.5]` with
   no search to test exponent offsets. Omit `alpha_list` for `int8_channel`.
   Scale search minimizes local reconstruction error within one export. It does not
   measure downstream quality or produce multiple checkpoints.
4. If `calibrate.args.modules` is absent, the generator derives hooks for GPTQ and
   input statistics. An explicit filter must cover the targets and their fused aliases.
5. Store experts separately. `save_name: compressed-tensors` splits fused weights, so
   counts can increase. Audit each layer, expert and projection, not just successful loading.

#### Native PTQ methods

Choose one `quantization.name` per template. These methods do not belong in `config_groups`.
Paths are relative to [`angelslim/compressor/quant/`](../../angelslim/compressor/quant/).

| `quantization.name` | Method | Implementation | Settings |
|---|---|---|---|
| `int4_awq` | AWQ | `modules/awq/awq.py` | Activation-aware channel scaling and `mse_range` |
| `int4_gptq` / `int4_gptaq` | GPTQ / GPTAQ | `modules/gptq/` | Compare `group_size` and `actorder`. |
| `fp8_static` / `fp8_dynamic` | FP8 | `modules/fp8/` | Verify static vs dynamic activation scales. |
| `int8_dynamic` | INT8 | `modules/int8/` | Follow the template. |

See [PTQ_METHODS](../../tools/autoquant/quant/recipe.py) for the full list. Supply a
`TextDataset` when `need_dataset` is true. Do not add vLLM collection options,
`linear_scan` or expert fallback settings to native PTQ.

#### Module routing

Each entry in `config_groups` has its own `targets`.

- `ignore_layers` takes precedence and keeps matching modules in BF16.
- The first matching group wins. Put narrow rules before broad ones.
- `re:` uses `re.match`; other patterns match substrings.
- Preflight rejects zero matches. Nonzero counts alone do not prove correct coverage.
  Verify the actual layer sets and exported tensors.

### 1.2 Layer sensitivity

Separate three questions:

| Dimension | Question | Output |
|---|---|---|
| `layer_id` | Which depths need higher precision? | Layer IDs (§1.2.2) |
| `layer_type` | Which Linear projections need higher precision? | Module names (§1.2.3) |
| Error source | Is the error in weights or activations? | Intervention (§§1.2.4–1.2.5) |

Try to reduce the error before excluding layers. Exclusions can reduce throughput.

#### 1.2.1 Screen, then measure

1. Screen layers using available weight error or Hessian-weighted error. Without
   those diagnostics, sample representative early, middle and late layers.
2. Within a depth range, measure the KL change for each single-layer exclusion
   or compatible splice. Score each variant separately.

Weight error is a local proxy. It misses depth amplification, routing frequency and
downstream sensitivity. It cannot reliably order nearby layers or predict a KL budget.

#### 1.2.2 Vary depth

Derive eligible trunk layers from weight keys and `ignore_layers`. Use the full-coverage
quantized `anchor` for the comparison. BF16 is the distribution reference, not the
ablation anchor. Fix experts, module types, format, calibration data, seed and inference settings.

- `linear_scan` creates `<anchor>_skip_l<N>` for each selected `layer_id`. Only the
  selected group's Linear modules in layer N stay in BF16. Verify the layer sets
  differ by exactly N. A negative `candidate - anchor` means less error.
- Test whole-expert-layer promotion separately from Linear exclusions. Count layers,
  not projections. Stay within §2.2 and try a different intervention when the budget runs out.
- Protected layers do not enter the scan or its budget. HY4 protects layer 0;
  Qwen allows it in the scan.

#### 1.2.3 Vary projection type

`layer_type` means a module category, not the model's `layer_types` array. Use actual
matches to distinguish attention projections, MLP gate/up, down and shared experts.

- **Add one group:** start from `moe_control`, keeping trunk Linear modules in BF16
  and experts at target precision. Enable one Linear group. A positive
  `one group enabled - moe_control` means the group adds error.
- **Exclude one group:** remove a category from `anchor`, e.g. `skip_modules: [o_proj]`.
  A negative difference means the exclusion helps. Use this method for dense models.

Use `enabled: false` only for groups without routed experts. Split same-named projections
into distinct `targets` before comparing them.

1. Keep the MoE algorithm, `alpha_list`, formats and covered layers identical.
2. Measure prefill, decode, throughput and peak memory at fixed hardware, input/output
   lengths, concurrency and warmup. Prefer lower-cost exclusions.
3. Report both primary metrics. A group can change high-entropy top-1 choices with
   little effect on forward KL. Resolve disagreements on the affected downstream task.

If excluding all `o_proj` modules helps, test just the suspect layers with precise
`ignore_layers` rules in a full YAML. `layers` selects layers to quantize; it cannot
express a projection exclusion confined to a few layers.

#### 1.2.4 Separate weight and activation error

For compatible MXFP8 Linear emulation, use the same weights and `--linear-backend emulation`:

| Control | How to run | Verify |
|---|---|---|
| Weight only (W8A16) | No activation probe | The actual kernel leaves Linear inputs in BF16. |
| Weight and activation (W8A8) | `score.sh` suffix `@act` or `--linear-act-probe` | Linear inputs also undergo QDQ. |

For a still-BF16 pair of `routed_expert_up_proj` and `routed_expert_down_proj`, use
`@re_w` for weights only and `@re_wa` for both. Keep the checkpoint and projections
fixed. Subtract the three scores per sample:

```
Weight sensitivity     = fkl(w)  - fkl(original)
Activation sensitivity = fkl(wa) - fkl(w)
```

- Do not mix W8A16 and W8A8 results in a ranking. State the protocol and use the
  intended deployment settings for official KL and downstream runs.
- Activation memory grows with tokens per forward pass. Reduce `max_num_batched_tokens`
  for `@act`, not `max_model_len`, which changes the context being measured.

#### 1.2.5 Choose an intervention

- **Activation-sensitive** (large `wa - w` or `@act` increase): compare scale
  granularity at fixed weights. Check `activation_scale` on every rank and the
  calibration coverage of groups with static input scales.
- **Weight-sensitive** (large `w - original`): compare RTN and GPTQ at fixed format.
  Vary damping and compensation separately. Compare supported `alpha_list` values
  against a no-search control.

Also consider changes to format, `config_groups` or calibration mix. Validate each
new recipe under the same protocol.

#### Test combinations directly

Single-layer gains are not additive. Screen out unhelpful regions, then measure
contiguous blocks and equally sized scattered sets with `judger/score.sh`.
Do not assume a particular depth or grouping will transfer to a new base model.

#### 1.2.6 Sensitivity report format

Per-layer, block and projection reports use the same structure. Example without data rows:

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

- Each source has a table with `name`, `columns` and `rows`. Cells can be strings,
  numbers, `null` or `{"val": x, "t": t}`. Never replace an undefined t statistic with 0.
- Optional `bar` keys select the x and y columns. `good: "low"` means lower is better.
- Pair the same `(source, id)` values within one group. Keep `reference_id`, `layer_group`,
  `diagnostic_only` and `ablation_axis` with the results.

After scoring the §2.2 `dense` example and its anchor (§4), run:

```bash
J=tools/autoquant/judger
python3 "$J/report.py" --kl-dir "$RUN_DIR/kl" --baseline anchor --per-source \
  --layers-of "$RUN_DIR/configs" --group dense --json-out "$RUN_DIR/kl/pairs.json"
python3 "$J/gen_sensitivity.py" --kl-dir "$RUN_DIR/kl" --base-kl "$RUN_DIR/kl/kl_anchor.json" \
  --layers-of "$RUN_DIR/configs" --group dense --out "$RUN_DIR/sensitivity"
```

The tool writes `sens_per_layer.json`, `sens_variants.json` and `sens_block4.json`
when data is available. The last file covers arbitrary layer sets, not just four-layer
blocks. `--layers-of` resolves actual layer IDs. Also check target counts for projection
changes. Report probes separately with `--ablation`. Imported Markdown is for display only.

#### Tools and paired comparisons

Use `quant/genconfig.py` for group ablations, `quant/splice.py` for whole-layer swaps,
`judger/score.sh` for serial runs and `judger/report.py --baseline` for paired differences.

For sample differences `d`, the paired statistic is `t = mean(d) / (stdev(d) / sqrt(n))`
with `n - 1` degrees of freedom. Pairing controls for variation between examples.
There is no multiple-comparison correction. KL, JSD and both flip metrics are correlated;
agreement does not count as four independent observations. Check `improved`, `worsened`
and `n` for each source.

#### Splice compatible expert shards

To test a different expert format without requantizing, export a base and a donor.
`splice.py` supports whole trunk layers from a compatible packed expert checkpoint
to MXFP8. Pass `--run-dir` to check both manifests' `ckpt_id` and `inputs.model_id`.
Verify that the other groups agree. Selected shards must not include other layers,
attention, normalization or shared expert tensors.

```bash
python3 tools/autoquant/quant/splice.py --run-dir "$RUN_DIR" --mode trunk \
  --base "$SAVE_ROOT/$anchor/out" --from "$SAVE_ROOT/$donor/out" \
  --layers "$layers" --max-fallback-layers "$budget" --out "$SAVE_ROOT/$v/out" --hardlink
```

- Use `--hardlink` on one filesystem and never edit shared weights. Use `--copy` across filesystems.
- Verify `quantization_config` and each group's `format`. Nested quantization metadata
  in `text_config` must match the top-level metadata.
- Export a shortlisted recipe under a fresh name. Repeat scoring and evaluation on that
  export before recommending it.

## 2. Write YAML

### 2.1 Select a template

Read `config.json`, `text_config` and the weight index. Identify dense or MoE layers,
vision components and draft modules from actual keys. Prefer the user's template but
always preflight it. For multi-node Ray or offline Smooth, follow the native template
and [tools/run.py](../../tools/run.py). Do not silently change precision or drop an algorithm.

| Model | Starting point | Details |
|---|---|---|
| Qwen | `dense` or `attention` and `routed` | [Qwen](#qwen) |
| GLM | Dynamic FP8 for dense models; exclude flat draft layers for MoE | [GLM](#glm) |
| HY4 Flash | `linear_mxfp8`, `moe_fp8` and optional draft groups | [Flash template](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml) |
| HY V4 VL text only | Separate group with user approval; two data-free RTN groups | [Template](../../configs/Hy4/ptq/mixed/Hy4_autoquant_fp8.yaml) and [runtime options](../../tools/autoquant/README.md#hy-v4-vl-text-only) |

For one candidate, copy the full PTQ YAML from `configs/`. Set `TEMPLATE` to the
selected file and `v` to a fresh variant name. Run the examples from the repository
root in one Bash session.

```bash
AQ=tools/autoquant
mkdir -p "$RUN_DIR/configs"
cfg="$RUN_DIR/configs/$v.yaml"
test ! -e "$cfg" && cp "$TEMPLATE" "$cfg"
```

Stop if the destination already exists. Edit only the copy. Set `model.model_path`,
`global.save_path=<SAVE_ROOT>/<v>` and, when needed, `dataset` and `compression.calibrate`.
For `mixed`, set algorithms and parameters in `compression.quantization.config_groups.<group>`.
Use `genconfig.py --template` to fill paths without a batch spec.

#### Qwen

- Qwen2/3 Dense defaults to [INT4 group GPTQ](../../configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml).
  `dense` covers attention q/k/v/o and MLP gate/up/down. Layer 0 is eligible.
  GPTQ requires H only. Switching this group to RTN removes the need for calibration.
- For [Qwen2/3 MoE](../../configs/qwen3/ptq/mixed/), change `attention` to `algorithm: rtn`
  while holding `routed` fixed. The default expert format needs peaks even with RTN.
  In a batch, use `groups: {attention: {algorithm: rtn}}` and scan `group: attention`.
- Qwen3.5 defaults to a data-free `int8_channel` template. Check other vision architectures
  for compatibility. Do not reuse another model's image processor.

#### GLM

- Dense text models default to [native dynamic FP8](../../configs/glm4/fp8_dynamic/glm4_6-fp8_dynamic.yaml).
  Check fused `gate_up_proj`, the manifest's `fp8_targets` and exported `weight_scale`
  tensors. Runtime fusion changes module counts.
- For GLM-4 MoE and GLM-5 DSA, the [adapter](../../tools/autoquant/quant/adapters/glm.py)
  selects a [mixed template](../../configs/glm5/ptq/mixed/). `fp8_dense` covers attention,
  dense MLP and shared experts. Change only the routed group shown by `--list` for an
  expert comparison. Expert-only templates have no Linear group to scan.
- If sparse MLA does not support batch invariance, unset `VLLM_BATCH_INVARIANT` before
  starting the group. Keep calibration, baseline and candidates consistent. Apply
  `--linear-backend triton` to both candidate KL and downstream runs if selected.

#### HY4 Flash

Copy the [Flash template](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml)
to `RUN_DIR/configs/anchor.yaml`. Set paths and resources. Save a second copy as
`linear_rtn.yaml`, update its save directory and change only `linear_mxfp8.algorithm`
to `rtn`. Both files work with `run_ptq.py -c`. A template is not an accuracy guarantee.

Run `python3 tools/autoquant/check_runtime.py --model "$MODEL"` before loading weights.
Check both `registered` and `parsed_config`: registration alone does not prove the
runtime can parse `model_type`. For unsupported configs, request compatible weights or
a trusted plugin. Do not rename the architecture.

Verify image placeholders and expanded length. The default trunk uses GPTQ and needs
H; draft groups use RTN. Check architecture support, SwiGLU limits and actual kernels
and `activation_scale` on each rank in `execution.workers`. A BF16 self-check cannot
verify candidate activation precision. Do not compare unlike kernels or infer full-model
quality from reduced-depth runs with high tail mass.

#### HY V4 VL text only

Use the [text-only template](../../configs/Hy4/ptq/mixed/Hy4_autoquant_fp8.yaml) in a
separate group only for `HYV4VLForConditionalGeneration` and with user approval.
Upstream vLLM 0.35.0 registers this architecture; 0.24.0 does not. Never rename Flash.

1. Follow the [preflight instructions](../../tools/autoquant/README.md#hy-v4-vl-text-only).
   Run `check_runtime.py --model "$MODEL" --hy4-text-only`. Select `hy_v4_vl` in memory.
   Check outer and inner types, routing, depth, DSA and clamp settings without editing
   the source. Compare BF16 outputs from both implementations on identical tokens.
   A self-check is not a cross-implementation comparison.
2. Quantize the trunk only. Both groups use RTN and the experts search block scales.
   No calibration data is required. Keep layer 0, vision, output heads, routers, MTP
   and DFly at original precision. Exclude drafts in custom templates. Do not supply
   images, extra HF overrides or MTP. For GPTQ, supply `dataset`, set
   `language_model_only: true` and `hf_overrides: {model_type: hy_v4_vl}` in
   `compression.calibrate.args`, then recheck memory and collection coverage.
3. Unset `VLLM_BATCH_INVARIANT` and use `FLASHMLA_SPARSE`. Match TP and the BF16
   expert offload budget (`cpu_offload_gb` / `--bf16-expert-offload-gb`) between
   calibration and evaluation. This is host GiB **per GPU**. Allow for pinned memory,
   allocator rounding and loading.
4. Use `--hy4-text-only` and the same BF16 offload budget for both
   [KL and downstream runs](../../tools/autoquant/judger/README.md#hy-v4-vl-bf16-and-quantized-passes).
   Packed candidates do not offload. Inspect `hy4_text.swiglu_limit`, `hy4_text.sink_layers`
   and `activation_scale` per rank. Report emulation quality, throughput and deployment
   checks separately. Vision, speculative decoding and long context need their own tests.

### 2.2 Generate variant YAMLs

A batch spec contains `base`, `variants` and optional `linear_scan`. Resolve model,
data and save paths relative to `spec.yaml`. Template paths can also be relative to the
repository root. CLI overrides `--model`, `--data`, `--save-root` and `--template` take precedence.

**HY4 Flash precision rules** apply to this template, not to Qwen or GLM:

1. Keep `visual.*` and `vit.*` in BF16 via `ignore_layers`.
2. Keep layer 0 in BF16. Use `(?!0\.)` in the target patterns.
3. Use the trunk formats for `mtp_layers` Linear and MoE, but always use `rtn`.
   Do not collect draft Hessians.
4. Use RTN for DFly. Keep only draft groups present in the checkpoint. The text-only
   path excludes all drafts.
5. `linear_mxfp8` covers matching `linear_gate`, `o_proj`, `q_b_proj` and shared experts.
   Leave routers and output heads unchanged. `moe_fp8` uses 128×128 FP8 blocks with
   dynamic input scales.
6. Measure the performance cost on the deployment device. Exclude lower-cost projections first.
7. Do not revert MoE to BF16. Try algorithm, calibration and block-scale changes first.
   Do not set `fallback_layers` for the default FP8 expert group. In a custom template,
   MXFP8 expert replacements are capped at `floor(eligible trunk expert layers * 0.10)`.
   Exclude drafts, projections and individual experts from the denominator. Use
   `autoquant.max_fallback_layers` or `autoquant.max_fallback_ratio` to tighten the cap.

For other templates supporting whole-layer promotion, round the ratio down over eligible
trunk expert layers. Apply the smallest limit. Set `fallback_format` and
`max_fallback_layers` or `max_fallback_ratio` in `base`. Select actual layers from one
supported packed group in `variants.<v>.fallback_layers`. Skip this for dense models.

**Routing checks:**

- `targets` matches checkpoint names. `calibrate.args.modules` matches runtime hooks.
  Check fused `qkv_proj` and `gate_up_proj`, split projections and the `language_model.` prefix.
- `Router` chooses the first match. Put narrow groups first.
- `genconfig.py` checks the real checkpoint index and fails on zero hits. Use
  `enabled: false` only for Linear-only groups. `skip_modules` matches leaf names.

**HY4 Flash batch.** Prepare calibration data (§3.1). Save this optional batch spec
as `RUN_DIR/spec.yaml`, not as a PTQ YAML. `moe_control` disables trunk Linear only;
`no_o` requires `o_proj` matches. Set paths and parallelism for the current machine.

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

Run only the selected variants within budget. `anchor` to `no_o` removes a projection;
`moe_control` to `anchor` adds all selected Linear modules. Interpret the signs accordingly.
Use `--layers-of "$RUN_DIR/configs" --group linear_mxfp8` to inspect actual layer changes.
`expert_grid` varies only expert block scales. Test Linear exponent search separately.
Re-export combinations and measure both quality and performance. Compare `fkl` and
`ent_w_top1_flip` by source before benchmarking finalists.

**Qwen3 Dense batch.** Use a separate group and the
[Qwen3 Dense template](../../configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml).
Adapt layers 1 and 3 and `o_proj` to actual matches. Use `linear_scan` for `layer_id`,
`no_o` for `layer_type` and `pair` for the combined exclusion.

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
# Generate the pair only after testing each layer.
# "${gen[@]}" --only pair
```

`--list` validates without writing. `--only` limits YAML generation; it does not run
quantization. Variants inherit `base` independently. `linear_scan` requires an anchor
without existing `skip_layers`. Test individual layers before combinations.

## 3. Run quantization

### 3.1 Calibration data

Use approved training data, SFT examples, rollouts or local conversations. Code-only
rollouts may miss activation ranges for other topics. Choose source quotas by workload.
Do not add images to text-only tasks.

For broad multimodal coverage, set minimum quotas for each required family. Uniform
sampling can let a large code source crowd out science and vision.

| Family | Examples | Coverage |
|---|---|---|
| Code agents | Code, tool calls, long chats | Tool use and long context |
| STEM agents | Reasoning and proofs | Multi-step reasoning |
| Science | Physics and chemistry | Subject coverage |
| Math | Training problems and derivations | Computation and symbols |
| Logic | Constraints and deductions | Conditional reasoning |
| Knowledge | QA and retrieval | Non-code text |
| Vision | Images, OCR and charts | Real images when required |

For a broad mix, check for underrepresented topics if one source exceeds 20%. This
is a review cue, not a hard cap. Report input rows, prepared rows, token counts and
image rows by `source`. A row fraction is not a token fraction.

#### Source quotas

Render each source separately with `prepare.py`. Suppose `main.jsonl` contains math
and general text and `extra.jsonl` contains image-text examples. Save this as
`RUN_DIR/calibration/mix.yaml`. Resolve `src` relative to that file.

```yaml
seed: 0
picks:
  - {name: reasoning, src: main.jsonl, n: 8, where: {source: 'math*'}}
  - {name: visual, src: extra.jsonl, n: 4, where: {images: true}}
  - {name: general, src: main.jsonl, n: 8}
```

```bash
python3 tools/autoquant/quant/calib_data.py mix -c "$RUN_DIR/calibration/mix.yaml" \
  --out "$RUN_DIR/calibration/ptq_data.jsonl"
```

Quotas count prepared rows. Sample in declaration order without reusing a row from
the same file. `n: 0` takes all remaining matches. Interleave buckets to limit prefix
bias when collection stops early. Substitute text sources for text-only workloads.

#### Check data coverage before switching formats

| Regression | Check | Action |
|---|---|---|
| Vision | Too few image rows | Add complete rows and verify images, placeholders and expanded length. |
| Science, logic or math | Missing reasoning traces | Add training examples from that domain. |
| Long context | Short windows or unsuitable packing | Test larger `ctx` and a different mode. |

Check topic counts before running. Fill gaps from `{extra_calib_path}` in the
[task prompt](../../tools/autoquant/PROMPT.md), then rebuild the calibration data.
After a regression, changing the mix or mode and collecting H again is valid.
Use a new data path and variant name and check the new cache key.

#### Context and collection mode

Choose `ctx` (`dataset.max_seq_length`) and `mode` together.

- `whole` keeps one row per example. `chunked` splits long text evenly without joining
  rows, covering the beginning, middle and end. `mixed` packs adjacent short texts
  from one source and keeps the last partial pack.
- Never pack, split or truncate image rows. Fix missing images and overlong inputs.
- Longer contexts can increase cost per step. Screen formats and algorithms with
  small `ctx` and `chunked` first. Test a larger window or `mixed` separately if
  long-context validation regresses.
- `max_tokens_per_module` and `rows_per_expert` favor earlier rows. Zero disables
  the corresponding early stop but does not guarantee full expert coverage.

#### Prepare `ptq_data.jsonl`

`tools/autoquant/quant/prepare.py` writes `applied_message`, `images`, `id` and `source`.
Image filenames refer to the adjacent `images/` directory.

- `--source`: `auto`, `text`, `sft` or `rollout`. Use `input` and `output` for rendered
  rollouts. Render conversations with the checkpoint's chat template and any `tools`
  and `reasoning_effort`.
- `--limit` restricts the input prefix. `--num-samples` samples input rows with `--seed`.
  Match `--max-length` (alias `--ctx`) to `dataset.max_seq_length`.
- `--truncate` applies to long text in `whole` (default) or `mixed`. Overflow fails by
  default. With explicit approval, `head` drops the end and `keep-tail` keeps roughly
  half the token budget at each end, dropping the middle.
- `--images-root` selects local images. For required multimodal calibration, verify
  that `images/` and at least one row's `images` list are nonempty. Pass `--require-images`
  during preflight and execution.
- `max_images_per_prompt` limits images per row. `vision_budget` limits extra tokens
  after expansion. `calib_data.py check -c "$cfg" --require-images` checks the placeholders
  against the images and requires at least one image row.

### 3.2 Calibrate and quantize on one host

For the single candidate in §2.1, set `cfg` to the edited full YAML and preflight it:

```bash
ptq=(python3 tools/autoquant/quant/run_ptq.py -c "$cfg")
# If images are required: ptq+=(--require-images)
"${ptq[@]}" --dry-run
```

Read `inputs.collector`, `collect_hessian` and `collect_moe_stats` in the dry-run output.

- Native `PTQ` uses `need_dataset` to decide whether to calibrate inside the HF job.
  Do not launch a separate vLLM collector.
- For `mixed` GPTQ, `hessian_collect` produces `hessian_meta.json` and referenced shards.
  Dense GPTQ needs H only.
- Routed experts that require static input scales need `moe_expert_stats.json` even
  with RTN. Collect peaks with H when both are needed. Use `calibrate` for peaks
  alone. Skip collection when neither is required. Check draft statistics if `enable_mtp` is set.
- Reuse only validated artifacts under the same `cache_dir`. Do not set statistics
  directories manually. After changing the mix, length, filter or limits, verify
  `inputs.data.sha256`, `inputs.calibrate` and the cache key.
- Budget for weights, H, KV cache and temporary shards. Use `mp` for local vLLM.
  Keep `tp_size` within authorized GPUs. `max_num_seqs` controls concurrency;
  `num_workers` controls conversion processes. H is outside the KV budget. Do not
  overlap full-capacity jobs on the same GPUs.
- Set `dataset.num_samples` to 0 (all) or the prepared row count. Reading a prefix
  defeats the quotas. For large inputs, tune `max_tokens_per_module`, `rows_per_expert`
  and `row_stride`. `expert_quota` is the fraction of experts meeting their row budget,
  not a source quota.
- Text-only vLLM GPTQ requires at least 16 tokens per row. Check trunk filters and
  `enable_mtp`. RTN-only drafts do not need their own H.
- The cache at `SAVE_ROOT/.calibration/<key>` depends on model identity, actual data,
  collector settings, runtime versions and determinism. Use `--resume` only with the
  same config and inputs. Sharded conversion reuses completed shards; native HF PTQ restarts.

**Stop here in preflight mode.** In search mode, verify the downstream BF16 baseline
and self-check (§4.2) before running `"${ptq[@]}"`.

After quantization, verify `out/config.json`, group coverage, shards and scale fields.
Check `group_hits`, `quantized_tensors` when available, `fallback_layers` and
`gptq_fallbacks`. Unexpected GPTQ-to-RTN fallback fails by default. Do not raise the
limit to mask missing H.

## 4. Score with QDQ emulation

### 4.1 Build validation samples by topic

Use independent development text, chats or fixed `input_ids` for the target capabilities.
Keep calibration, KL validation, downstream validation and final holdout samples disjoint.
Deduplicate by source, ID and normalized question. Repeat `build_val_set.py --input <source>=<file>`
for each source. Fix `--seed`, `--per-source` and `--max-tokens`. Each `(source, id)`
must be unique. Text KL does not establish vision quality.

### 4.2 Scoring protocol

Run `kl_score.py ref` and an independent `score --bf16` without candidate or ablation
flags (§8). Distinguish:

- `baseline/ref/ref.npz`: reference distributions.
- `baseline/ref/self_check.json`: independent BF16 control.
- `baseline/metrics.json`: downstream BF16 scores.
- `report.py --baseline anchor`: quantized control for ablations.

Packed weights, native kernel execution and activation rounding are separate claims.
`kernels` records requests. Inspect the actual kernels, activation precision, scale
policy and counts on every rank in `execution.workers`.

- `--moe-backend emulation` uses static or block scales as the expert format requires.
- `--moe-backend emulation_pertoken` uses a dynamic outer scale per token for gate/up
  and per routed token/expert pair for down on supported formats. MXFP8 expert block
  scales are unchanged. Rank protocols separately.
- Use `--linear-backend emulation` for MXFP8 Linear. Add `--mxfp8-linear-qdq` when
  activation rounding is required. Stop on failure. Do not substitute `auto` or
  report emulation speed as native throughput.
- For diagnostics, see the [QDQ guide](../../tools/autoquant/judger/emulation/README.md)
  for `--moe-weight-only`, `--moe-ablate-proj`, `--moe-mxfp4-proj` and
  `--routed-expert-mxfp8 w|wa`. Suffixes belong to `score.sh`, not checkpoint names.
  Use unique `--name` values and separate directories. Vary only one factor per contrast.
  Use `report.py --ablation --baseline ... --per-source` for same-weight probes.
  Probes never qualify for a model card.
- `score.sh` runs serially on one host. With `SKIP_DONE=1` (default), only skip
  scores whose weights, reference, protocol, samples and statistics still match.

For memory issues, first check your own remaining processes. Do not stop other jobs.
Compare `Model loading took` with `Available KV cache memory`. Subtract weights
and KV headroom from the budget to estimate activations and other overhead.
Reducing `--gpu-memory-utilization` cannot remove fixed peaks. Reduce the chunked
prefill budget (`max_num_batched_tokens`) without shortening `max_model_len`.

When inference settings, k, validation samples or determinism change, start a new
group and rebuild the reference, self-check and candidate runs. Summarize
`<run_dir>/kl/kl_<variant>.json` with `report.py --baseline anchor --per-source`.

For the Linear contrast in §1.2.4, read `checkpoints/<v>/out` twice and keep both
arms in a diagnostic directory outside `kl/`. Reuse the TP, k and other settings from §8.

```bash
diag="$RUN_DIR/diagnostics/$v"
RUN_DIR="$RUN_DIR" OUT="$diag" bash tools/autoquant/judger/score.sh "$v" "$v@act" -- \
  --tp "$TP" --max-num-seqs 1 --k "$K" --linear-backend emulation
python3 tools/autoquant/judger/report.py --kl-dir "$diag" --baseline "$v" --ablation --per-source
```

### 4.3 Metrics

#### Report fields

The scorer reports per-sample values, `mean` and `mean_<source>`. See the
[metric definitions](../../tools/autoquant/judger/README.md#reading-the-scores)
and `score_sample()` in [metrics.py](../../tools/autoquant/judger/metrics.py).

| Field | Meaning |
|---|---|
| `fkl` | Forward KL. Penalizes missing reference probability mass. **Primary.** |
| `rkl` | Reverse KL. Sensitive to mass concentrated by the candidate. |
| `jsd` | Symmetric, bounded Jensen-Shannon divergence. |
| `fkl_stable` | Numerically stable calculation on the same input. |
| `fkl_formula_err` | `abs(fkl_stable - fkl)`, an arithmetic check, not a truncation estimate. |
| `top1_flip` | Fraction of positions where the greedy token differs from BF16. |
| `ent_w_top1_flip` | Top-1 flip rate weighted by reference entropy. **Primary.** |
| `ent_ref` | Mean reference entropy. It varies by topic. |
| `nll` / `ppl` | Candidate negative log-likelihood of the observed next token and its perplexity. |
| `nll_cov` / `ppl_cov` | Candidate likelihood metrics on jointly covered targets only. |
| `nll_ref` / `ppl_ref` | Reference likelihood metrics on all targets. |
| `nll_ref_cov` / `ppl_ref_cov` | Reference likelihood metrics on jointly covered targets. |
| `dnll` | `nll_cov - nll_ref_cov`. Positive indicates degradation. |
| `covered_positions` / `covered_samples` | Jointly covered positions and samples with at least one such position. |
| `coverage` | Fraction of targets present in both top-k sets. |
| `target_in_topk` | Fraction of targets in the reference top-k. |
| `positions` | Token count minus one. There is no prediction for the first token. |
| `ref_tail` / `cand_tail` | Mean probability mass omitted by top-k on each side. |
| `id` / `source` | Sample identifier and source. |

#### Select on two metrics

- `fkl = mean_t Σ p log(p/q)`, where p is the reference and q is the candidate.
- `ent_w_top1_flip = Σ H_t · flip_t / Σ H_t`. Reference entropy `H_t` gives **more
  weight to high-entropy positions**.

Lower is better for both. If they disagree, evaluate non-dominated candidates
downstream. Favor the metric that tracks the affected task; do not invent a fixed
exchange rate. Check `jsd` and `rkl` for large distribution shifts.

NLL is diagnostic. A missed target gets an estimate from uniformly distributed tail
mass. Read `nll_cov` with `coverage`: the covered set can differ by candidate.
Missing coverage yields `null`, not zero loss. Perplexity is the exponential of mean NLL.

Use teacher forcing on identical `input_ids`. For divergences, form the union of
the two top-k sets, distribute missing probability mass on each side and renormalize.
Average over positions, then weight samples equally. If either mean tail mass exceeds
`--max-tail` (default 0.10) on any sample, `quality.rankable=false`. Use that result
only for diagnosis. Increase k and rerun the comparison.

Compare paired differences **within a topic**, not absolute KL across topics.
Distributions, lengths, entropy and truncation bias differ.

- Increasing `k` changes truncation bias. It does not replace independent samples.
- Inspect paired t statistics as well as mean differences. Treat `|t| < 2` as a
  tentative tie, not a downstream acceptance rule.
- Add samples when differences are too small to resolve. Otherwise rely on the
  downstream benchmark. Check k before ranking layers: small effects can reverse order.

Repeat these checks on the current base model:

1. **BF16 self-check:** `fkl` and `top1_flip` must both be exactly zero per sample.
   Otherwise investigate determinism or the scoring pipeline before using candidate scores.
2. **Resolution:** use a pair with a known difference to estimate twice the standard
   error. Do not claim an effect smaller than that resolution.

Measure noise on the current tasks and confirm their drop budgets. Historical results
are not acceptance thresholds.

## 5. Create a model card

Check §7 first. Only run this for a `done` candidate in `summary.json`'s `eligible` list:

```bash
python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR" card "$v" --note "$evidence"
```

### Naming

Use the same `exp_name` for the variant ID, checkpoint parent directory and
`expctl.py` argument. Keep the YAML, state, KL, evaluation and
`RUN_DIR/<variant>/model_card.md` names consistent. Include measured performance,
selection rationale, limitations and reproduction steps in `--note`.
For an external BF16 task baseline, pass the same `--baseline-json` to `track.py`
and `card`. Still run the independent self-check. The card is local only.

## 7. Downstream evaluation

### 7.1 Acceptance criteria

Confirm each budget before evaluation. `score = raw metric * scale`.

- Higher is better: `candidate >= baseline - allowed_drop`.
- Lower is better: `candidate <= baseline + allowed_drop`.
- With `scale: 100`, compare fractional metrics in percentage points.
- `allowed_drop: null` reports deltas without a pass decision.

One task cannot offset another. Missing results and grader failures are neither zeros
nor passes. `unassessed` means missing evidence or budget. `incomparable` indicates
an identity, sample or protocol mismatch. Only completed candidates with a matching
PTQ manifest and a place in `eligible` qualify for a card.

### 7.4 Select and track tasks

Check the [dataset inventory](../../dataset/README.md) and
[evaluation guide](../../evaluation/README.md). Questions live in
`dataset/<name>/question.jsonl`, alongside any `prepare_*.py` script.
`evaluation/prepare_eval_data.py` handles both choice tasks and exposes subcommands
for the other five datasets. Reserve test-only data for the locked finalist.
Never fill calibration gaps with evaluation questions.

| Task | Usage |
|---|---|
| ARC-Challenge, MMLU-Pro | Bundled validation samples check rendering, labels and option distributions. They are not independent test sets. |
| Apex 2025 | Import locally for permitted non-commercial use. `math_boxed` handles limited arithmetic. |
| Pencil | Prepare with `pencil --board` and replay moves with `pencil_board`. |
| MRCR | Three examples. Report by needle count and length bin. Do not truncate. |
| AA-LCR, CritPt | Generate answers for external grading. Never execute answers or count ungraded results as passes. |

Full evaluation covers **every required task** with identical IDs, versions, templates,
decoding and inference settings. For subsets, use separate directories and measure BF16
again. Subset results cannot replace the full suite.

1. Screen sensitive validation sources first.
2. Run the full suite only when all validation tasks pass §7.1.
3. Resolve missing items and grader failures. Agree on repeats and aggregation in advance.
   Do not select the highest score after the fact.
4. For persistent failures, isolate the affected capability using independent
   development samples from the same topic (§4.1).

For a final holdout, create `RUN_DIR/holdout/` **before searching**. Use
`validation_verdict` to lock a single `ckpt_id`. Write only BF16 and that finalist's
holdout runs there. Rerun `track.py` on the original `RUN_DIR`. Do not use holdout
results to tune, resample, select layers or choose another finalist, even after a failure.

### 7.5 Record progress with `expctl.py` and `MEMORY.md`

`run_ptq.py` records stages through `quantized`. The agent records each later
transition. `set` updates the journal; it does not check the prerequisites.

```bash
# Record each stage change.
ctl=(python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR")
"${ctl[@]}" ls --json
# On failure:
# "${ctl[@]}" set "$v" --stage failed --note "$reason"
```

- Use the stage names in the workflow. On failure, record `failed` with a reason in
  `--note` so the run does not appear to be in progress.
- Use the §5 variant name throughout. Do not introduce separate aliases.
- Append decisions, failed settings, current progress and open questions to
  `WORK_DIR/MEMORY.md` through `--note`. Read it, `state.json` and `manifest.json`
  before recovery. Only use `run_ptq.py --resume` when inputs, config and fingerprints
  match. Verify already exported checkpoint identities.

## 8. End-to-end example

Use the Qwen3 Dense spec from §2.2 to compare full quantization with keeping the
selected Linear projections of layer 1 in BF16. No expert fallback is involved.

In one Bash session, choose a new `RUN_DIR` and save `RUN_DIR/spec.yaml`. Set `MODEL`,
`CALIB` (calibration JSONL), `VAL_INPUT` (independent KL data), `TASKS` (downstream
validation YAML), `TP`, `K` and the authorized `CUDA_VISIBLE_DEVICES`. Do not rebuild
an existing reference under the same protocol. Reserve `holdout/` before searching
if required (§7.4).

```bash
set -euo pipefail
AQ=tools/autoquant
J="$AQ/judger"
SAVE_ROOT="$RUN_DIR/checkpoints"
ctl=(python3 "$AQ/expctl.py" --run-dir "$RUN_DIR")
# 0) Prepare data and preflight each variant.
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

**Stop here in preflight mode.** In search mode, establish the BF16 task baseline
and independent self-check. Stop if either fails.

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
# 1) Quantize one variant at a time.
kernels=()  # Reuse for KL and downstream runs.
for v in "${variants[@]}"; do
  python3 "$AQ/quant/run_ptq.py" -c "$RUN_DIR/configs/$v.yaml"
  # 2) Score and record progress.
  "${ctl[@]}" set "$v" --stage scoring --ckpt "$SAVE_ROOT/$v/out"
  if python3 "$J/kl_score.py" score --name "$v" --model "$SAVE_ROOT/$v/out" "${kl[@]}" "${kernels[@]}"; then
    "${ctl[@]}" set "$v" --stage scored --kl "$RUN_DIR/kl/kl_$v.json"
  else
    "${ctl[@]}" set "$v" --stage failed --note "KL scoring failed"
    exit 1
  fi
done
# 3) Compare paired results.
python3 "$J/report.py" --kl-dir "$RUN_DIR/kl" --baseline anchor --per-source
```

Set `v` explicitly for each shortlisted candidate before running the following block.
Read `report.md` and `summary.json`. Check per-task losses, coverage, fallbacks,
actual kernels and performance. Complete §7.4 before creating a card (§5).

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

## 9. File map

[Task prompt](../../tools/autoquant/PROMPT.md) · [Chinese guide](../../tools/autoquant/README_cn.md) ·
[Installation and examples](../../tools/autoquant/README.md)

| Path | Purpose |
|---|---|
| [judger/kl_score.py](../../tools/autoquant/judger/kl_score.py) | Generate references and score candidates. |
| [quant/genconfig.py](../../tools/autoquant/quant/genconfig.py) | Expand a spec and validate targets against the index. |
| [judger/report.py](../../tools/autoquant/judger/report.py) | Report absolute values, paired differences and per-source statistics. |
| [quant/splice.py](../../tools/autoquant/quant/splice.py) | Swap isolated trunk expert shards. |
| [check_runtime.py](../../tools/autoquant/check_runtime.py) / [adapters](../../tools/autoquant/quant/adapters/__init__.py) | Check runtime and model support. |
| [quant/prepare.py](../../tools/autoquant/quant/prepare.py) / [calib_data.py](../../tools/autoquant/quant/calib_data.py) | Render, mix and validate calibration data. |
| [quant/run_ptq.py](../../tools/autoquant/quant/run_ptq.py) / [recipe.py](../../tools/autoquant/quant/recipe.py) | Preflight, collect, quantize and audit exports. |
| [judger/build_val_set.py](../../tools/autoquant/judger/build_val_set.py) / [score.sh](../../tools/autoquant/judger/score.sh) | Freeze samples and queue local scoring. |
| [judger/emulation/](../../tools/autoquant/judger/emulation/README.md) / [metrics.py](../../tools/autoquant/judger/metrics.py) | Emulate QDQ and compute metrics. |
| [judger/gen_sensitivity.py](../../tools/autoquant/judger/gen_sensitivity.py) | Generate sensitivity tables (§1.2.6). |
| [benchmarks/run.py](../../tools/autoquant/benchmarks/run.py) / [data preparation](../../evaluation/prepare_eval_data.py) / [answer generation](../../evaluation/generate_answers.py) | Run comparisons. Use `run.py generate` for instrumented generation. |
| [expctl.py](../../tools/autoquant/expctl.py) / [track.py](../../tools/autoquant/track.py) | Record stages, check acceptance and create local cards. |
