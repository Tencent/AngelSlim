---
name: quant-search
description: Search and evaluate HY4 quantization recipes. Design the search space, generate YAML, run PTQ, score QDQ emulation with KL, JS and top-1 flips, track evaluations and create model cards.
disable-model-invocation: true
---

# HY4 quantization search workflow

> This skill describes **how to run the search**. It contains no measured results.
> Change the base model or recipe and the old numbers no longer apply.
> Measure on the **current** task: compare BF16 with itself to verify a zero noise
> floor, then score a known variant to check the setup.
> Get baseline scores, drop budgets and evaluation noise from the current tasks.
> Do not reuse historical values from memory.

---

## Workflow

Inputs: model path + calibration data (+ supplementary calibration data) + target
formats + allowed score drop.

1. **Search algorithms and analyze sensitivity** (§1). Separate weight sensitivity
   from activation sensitivity. Decide whether to search scales or skip layers.
2. **Mix calibration data** (§3.1). Check topic coverage first. Fill missing families
   from the supplementary data.
3. **Calibrate and quantize** (§§2–3). Collect the Hessian (H) once for variants
   that share the same calibration, then quantize in the selected formats.
4. **Score** (§4). Shortlist the best candidates by KL and entropy-weighted top-1 flips.
5. **Evaluate and create a model card** (§§5, 7). Test sensitive datasets first.
   Run the full suite only after **all** of them pass (§7.4). Create the local card
   after evaluation.
6. **If a candidate fails**, adjust the algorithm or calibration mix and return to
   step 3. If a dataset still fails on retest, isolate that dataset for validation
   (§4.1). Score it separately to identify the affected capability and guide the next round.
7. Finish only when a candidate **passes the full evaluation**.

### States and guards

Use the stage names from `expctl.py` (§7.5). **Do not invent a second set of states.**
Every transition needs evidence. Do not advance without it.

| State → next state | Guard |
|---|---|
| `pending` → `calibrating` | `configs/<v>.yaml` exists and every group's `targets` match at least one tensor. |
| `calibrating` → `quantizing` | `hessian_meta.json` and `moe_expert_stats.json` exist when required by the recipe. |
| `pending` → `quantizing` | The recipe requires no separate calibration pass. |
| `quantizing` → `quantized` | `out/config.json` exists and `config_groups` covers the intended layers. |
| `quantized` → `scoring` | The exported checkpoint is ready and the BF16 reference has passed its self-check. |
| `scoring` → `scored` | `kl_<v>.json` is complete and the BF16 noise floor is zero. |
| `scored` → `evaluating` | KL and entropy-weighted top-1 flips place the candidate in the top N. |
| `evaluating` → `done` | All required evaluation tasks have finished. Check their scores separately (§7.1). |

Return paths are part of the workflow, not exceptions:

- **`scored` → `quantizing`**: if KL is too high, change the algorithm, format or layer assignment.
- **`evaluating` → `calibrating`**: if calibration caused the loss on a sensitive dataset,
  change the mix and **collect H again under a new cache key**. Otherwise the run may reuse stale H.
- **`evaluating` → `scoring`**: if a retest still fails, isolate that dataset (§4.1)
  and score it to locate the loss. **Do not keep benchmarking blindly.**
- **`failed` → `pending`**: resolve the cause (out of memory, unmatched targets,
  missing images or a load failure) before retrying. Record the reason in `--note`.

---

## 0. Tools (read this first)

Use the following tools from the repository root. Paths in the table are relative to
`tools/autoquant/`. Check the current arguments with `--help`.
Set `RUN_DIR` to `<WORK_DIR>/<group>` and `SAVE_ROOT` to `<RUN_DIR>/checkpoints`.
`MODEL` is the BF16 checkpoint, `CALIB` the calibration JSONL, `TASKS` the task
YAML and `v` the experiment name (§5).

| Purpose | Tool | Key arguments |
|---|---|---|
| List experiments and inspect progress | `expctl.py` | `--run-dir`, `ls --json` |
| Create a model card | `expctl.py` | `--run-dir`, `card <variant>`, `--note` |
| Run a baseline or candidate evaluation | `benchmarks/run.py` | `--config`, `--model`, `--run-dir`, `--baseline` or `--variant` |
| Check evaluation status and scores | `track.py` | `--run-dir` |

```bash
python3 tools/autoquant/expctl.py --help
python3 tools/autoquant/benchmarks/run.py --help
```

---

## 1. Design the search space

**Set the criteria first, then choose the variables.**

Criteria = the user's drop budget (for example, at most two points) + the topics to
preserve. **The user and evaluation tasks determine the criteria, not a historical score.**

Design principles:

1. **Change one group of variables at a time.** If both Linear and MoE change, you
   cannot attribute the change in KL.
2. **Apply mixed-precision fallback to whole expert layers.** Change `gate_up_proj`
   and `down_proj` together. vLLM needs one scheme per routed layer. A single-projection
   ablation is not a deployable mixed-precision recipe.
3. **Confirm the fallback budget first.** For a limit of eight layers, for example,
   compare 2, 3, 4, 6 and 8 where the model permits. **Do not default to the maximum.**
4. See §1.1 for the search variables and §1.2 for layer selection.

### 1.1 Quantization algorithm search space

Check the [format implementations](../../angelslim/compressor/quant/ckpt_convert/formats/__init__.py)
and [recipe checks](../../tools/autoquant/quant/recipe.py) for supported combinations.

#### First identify the pipeline

| | PTQ | PTQWeightOnly |
|---|---|---|
| YAML | `name: PTQ` and e.g. `quantization.name: int4_gptq` | `name: PTQWeightOnly` and `quantization.name: mixed` |
| Algorithm | One method selected by `quantization.name` | `algorithm`, with group overrides |
| Mixed precision | One recipe for the model | `config_groups` by module |
| Distinct capabilities | AWQ, GPTAQ | MX formats, scale search, per-group formats |

**Use PTQWeightOnly for HY4 quantization search.** The following settings refer to that pipeline.

#### Search dimensions

The first four settings belong to `config_groups` and determine how weights are
quantized. Layer splicing needs no new quantization pass.

| Dimension | Values | Meaning |
|---|---|---|
| 1. Format | `fp8_block`, `int8_channel`, `int4_group`, `mxfp4`, `mxfp8` where supported | Bit width, scale granularity and activation support |
| 2. Algorithm | `rtn`, `gptq` | Use the supported group algorithms below. |
| 3. Scale search | `alpha_list` | Compare block scales on formats with adjustable scales. |
| 4. Module grouping | One format and algorithm per group, routed by `targets` | This is how the YAML expresses mixed precision. |
| 7. Layer splicing | Combine shards from fully quantized checkpoints | See §1.2. |

#### Hard constraints before writing a config

**1. Group algorithms are an allowlist.** The local search accepts `rtn` and `gptq`
in `config_groups`. AWQ and GPTAQ belong to the other pipeline (`compression.name: PTQ`).

**3. Do not configure `alpha_list` or scale search for MX formats (`mxfp4`, `mxfp8`).**
Their E8M0 block scales are powers of two. Keep the search budget for formats with
adjustable block scales, such as `fp8_block` with floating-point scales and `int4_group`.

**4. Do not hand-write `calibrate.args.modules`.** Let the generator derive the
collection filter from `config_groups`: GPTQ needs H, and formats with static input
scales need input maxima. An explicit filter overrides inference. A broad filter can
collect unused per-expert Hessians for RTN draft groups and exhaust memory.

**5. Store experts separately.** A loader can ignore unrecognized batched expert
tensors even when the model loads and generates text. The resulting layers may have
the wrong weights or remain unquantized. `save_name: compressed-tensors` already
splits experts. Verify this before changing the export format.

#### Algorithms in the other pipeline (not for `config_groups`)

Native `PTQ` dispatches by `quantization.name`. It does not use group `algorithm`
settings or `config_groups`. The model uses a single recipe. These methods are
listed for completeness, not as recommendations.

| `quantization.name` | Algorithm | Implementation under `angelslim/compressor/quant/` | Notes |
|---|---|---|---|
| `int4_awq` | AWQ | `modules/awq/awq.py` | Activation-aware channel scaling and `mse_range` |
| `int4_gptq`, `int4_gptaq` | GPTQ, GPTAQ | `modules/gptq/` | GPTAQ adds outlier handling. |
| `fp8_static`, `fp8_dynamic` | FP8 | `modules/fp8/` | Static or dynamic activations |
| `int8_dynamic` | INT8 | `modules/int8/` | Dynamic activations |

> **For HY4**, Linear and MoE use different recipes. The mixed-precision search
> therefore uses `PTQWeightOnly`, not a native `PTQ` algorithm name.

#### Module grouping

`config_groups` is a mapping. Each group has its own `targets`:

- **`ignore_layers` takes precedence** over every group. Matches stay in BF16.
- Groups are tested in **declaration order**. The first match wins. There is no
  specificity score, so **put narrow groups first**.
- A `re:` prefix means `re.match`. Without it, matching is by substring, not regex.
- An unmatched pattern can leave intended modules in BF16. The generator rejects
  empty groups. **Always read back the export and verify the match counts.**

### 1.2 Layer sensitivity

Which layers or modules should keep higher precision, and how? These are three
independent questions. **Do not conflate them.**

| Dimension | Question | Output | Section |
|---|---|---|---|
| 1. `layer_id` (depth) | Which layers need fallback? | Layer IDs | §1.2.2 |
| 2. `layer_type` (module) | Which Linear types need fallback? | Module names | §1.2.3 |
| 3. Error source | Are weights or activations sensitive? | Quantization method | §§1.2.4–1.2.5 |

The first two decide **what to skip**. The third decides **how to quantize what
remains**. Changing scale granularity can be cheaper than skipping a layer.

Use two passes. **Do not jump straight to fine ranking.**

#### 1.2.1 Two-pass strategy for `layer_id`

| Pass | Goal | Method | Cost |
|---|---|---|---|
| Screen | Find sensitive layers | Rank existing GPTQ or Hessian-weighted errors. | Reuse existing results. |
| Rank | Pick N layers within a depth range | Measure ΔKL on individual splices. | One scoring pass per variant. |

**The two rankings need not agree.** Weight error is local to the input space;
ΔKL measures the output distribution. Depth amplification, actual router activation
and alignment with downstream Jacobian directions intervene.

- A proxy can prioritize sensitive regions, including trends correlated with depth.
- A proxy cannot reliably order layers within a narrow depth range. Never convert
  the absolute weight error into a KL budget.

#### 1.2.2 Skip selected `layer_id` values (depth)

To promote the routed experts of layer N from 4 to 8 bits, screen by the weight-error
profile, then **measure ΔKL** for the individual splice where supported (see below).

Skipping layers costs performance. Set the budget using §2.2:

- Do not fall back to BF16 for MoE. For an eligible packed expert recipe, promote
  whole layers to MXFP8. **At most 10% of the eligible trunk expert layers may
  fall back.** Once the budget is exhausted, return to §1.2.4 instead of adding layers.
- Layer 0 and the vision tower are already BF16. They do not count against the budget.
- MTP follows the trunk format. Do not leave a corresponding draft layer in a
  different format when changing a trunk layer.
- In a `linear_gate` / `o_proj`-only Linear recipe, neither projection may fall back (§2.2).

#### 1.2.3 Skip selected Linear `layer_type` values (module)

This is independent of depth. Compare `linear_gate`, `o_proj`, `q_a_proj`, `q_b_proj`,
`kv_a_proj_with_mqa` and shared experts where present. Latent MoE also has
`routed_expert_up_proj` and `routed_expert_down_proj`.

**Enable one group at a time.** The control keeps all trunk Linear modules in BF16
and quantizes MoE with the target recipe. Each variant quantizes just one Linear
group and keeps the rest in BF16. Its ΔKL relative to the control is attributable
to that group.

```bash
# Enable one Linear group per variant.
python3 tools/autoquant/quant/genconfig.py --spec "$RUN_DIR/lin_sens.yaml" --list
```

Three pitfalls:

1. **The control and variant must have identical MoE recipes.** Comparing GPTQ
   with and without `alpha_list` changes two variables. Check both expert groups
   with `--list` before interpreting the difference.
2. **Use the performance order in §2.2, not just absolute ΔKL.** Start with the
   least expensive projection to keep at higher precision. A small ΔKL is not
   a reason to drop an expensive `linear_gate` projection.
3. **The two metrics can rank groups in opposite orders. Report both.** A group
   can change the top-1 choice at high-entropy positions while barely moving `fkl`.
   For classification, the flip may matter more. When they disagree, use the
   measure that tracks the affected benchmark under the same settings.

#### 1.2.4 Separate weight sensitivity from activation sensitivity

ΔKL tells you there is a loss, not where it comes from. The remedies differ.
Separate the two effects before skipping more layers. For MXFP8 Linear emulation,
fix `--linear-backend emulation` and compare:

| Measurement | How to run | What changes |
|---|---|---|
| Weights only (W8A16) | `score` without activation rounding | Weight QDQ; Linear activations remain BF16. |
| Weights and activations (W8A8) | Append `@act` in `score.sh` or use `--linear-act-probe`. | Linear activations also undergo QDQ. |

```text
Weight sensitivity     = fkl(weight only) - fkl(control)
Activation sensitivity = fkl(@act)        - fkl(weight only)
```

For the still-BF16 routed projection pair, use `@re_w` (weights only) and `@re_wa`
(weights and activations). Take the same differences.

**Two requirements:**

- **Do not mix scoring settings.** Activation rounding can mask a weight difference,
  or vice versa. For W8A8 deployment, use W8A8 to explain downstream losses and
  W8A16 only to isolate the weight contribution. State which one you measured.
- Peak activation memory scales with tokens per forward pass. For `@act`, reduce
  `max_num_batched_tokens`, **not `max_model_len`**. Changing the latter invalidates
  the comparison.

#### 1.2.5 Choose the remedy by error source

**Activation-sensitive** (large `@act - weight only`):

| Remedy | How to test | Interpretation |
|---|---|---|
| Change the outer activation scale from per-tensor to per-token | Compare `--moe-backend emulation` and `emulation_pertoken` on a supported checkpoint. | The difference measures the effect of granularity. |
| Reduce the activation batch | Lower `max_num_batched_tokens`. | This controls peak memory, not the quantization recipe. |

**Weight-sensitive** (large `weight only - control`):

| Remedy | How to test | Scope |
|---|---|---|
| Search block scales | Compare the same recipe with and without `alpha_list`. | Only formats with adjustable block scales (§1.1). |

> These are examples, not an exhaustive list. The goal is to reduce the larger
> contribution in §1.2.4. Changing formats, regrouping `config_groups` or adjusting
> the calibration mix may also help. Verify the new recipe under the same protocol.

#### Do not add single-layer ΔKL values to predict combinations

Gains are not additive. A combination can exceed the sum of its members or even
change sign. Small blocks do not predict a larger block. Use a single-layer scan
to **rule out** regions, not to extrapolate a combination.

> Screen first, then **measure contiguous blocks directly** in the candidate
> regions with `judger/score.sh`. Check every conclusion on the current base model.
> Do not assume that deeper layers or contiguous blocks are always better.

#### 1.2.6 Common sensitivity data format

One JSON file contains a set of tables. Each table supplies its own columns and rows.
Example layout, with measured rows omitted:

```json
{
  "title": "Per-layer scan",
  "note": "Candidate minus anchor; negative means lower error. t is paired.",
  "tables": [
    {
      "name": "physics",
      "columns": ["layer", "n", "Δfkl", "Δent_w_top1_flip"],
      "rows": [],
      "bar": {"x": "layer", "y": "Δfkl", "good": "low"}
    }
  ]
}
```

- `tables[]` can contain multiple tables. Each has `name`, `columns` and `rows`.
- A cell is a number, a string, `null` or `{"val": x, "t": t}`. A missing t statistic
  is not zero.
- The optional `bar` selects columns with `x` and `y`. `good: "low"` means lower is better.

Generate the tables with the paired report:

```bash
python3 tools/autoquant/judger/report.py --kl-dir "$RUN_DIR/kl" --baseline "$anchor" \
  --layers-of "$RUN_DIR/configs" --group "$group" --per-source \
  --sensitivity-dir "$RUN_DIR/kl"
```

The command writes `sens_per_layer.json`, `sens_block4.json` and `sens_variants.json`
when the corresponding data exists. To import existing Linear tables, use
`--sensitivity-md FILE --sensitivity-dir DIR`. The resulting `sens_linear_ablation.json`
is for display only.

#### Tools

| Tool | Purpose |
|---|---|
| `tools/autoquant/quant/splice.py` | Splice selected trunk expert layers from two quantized checkpoints using hard links. |
| `tools/autoquant/judger/score.sh` | Score variants serially. Use `@act`, `@re_w` and `@re_wa` for separate controls. |
| `tools/autoquant/judger/report.py` | Report absolute scores or paired ΔKL and t statistics with `--baseline`. |
| `tools/autoquant/quant/genconfig.py` | Enable one Linear group per variant for `layer_type` ablations. |

`report.py` uses a **paired t statistic**. Subtract the scores for each matched sample:
`t = mean(d) / (stdev(d) / sqrt(n))`, with `n - 1` degrees of freedom.
Pairing removes between-sample variation from the comparison.

Two cautions: testing many metrics and datasets does not correct for multiple
comparisons. `fkl`, `jsd`, top-1 flips and entropy-weighted flips are highly correlated.
Four metrics moving together are not four independent observations. Check how often
the **per-sample differences agree in direction**.

#### Splice layers without requantizing

If only the routed expert format changes in a few layers, first quantize a base
and a compatible MXFP8 donor. Then replace whole shards. Check that the selected
shards contain only those experts, not attention, normalization, shared experts or
unselected layers. The two manifests must refer to the same source model.

```bash
python3 tools/autoquant/quant/splice.py --run-dir "$RUN_DIR" --mode trunk \
  --base "$SAVE_ROOT/$anchor/out" --from "$SAVE_ROOT/$donor/out" \
  --layers "$layers" --max-fallback-layers "$budget" --out "$SAVE_ROOT/$v/out" --hardlink
```

- Prefer `--hardlink` on the same filesystem. Do not modify shared weights. Use `--copy`
  across filesystems.
- Rebuild the index from the selected shards. Packed weights and MXFP8 weights use
  different tensor names and scale fields.
- Verify all three metadata locations: top-level `format` for mixed precision, each
  group's `format` and `text_config.quantization_config` when present. The nested
  configuration must match the top-level `quantization_config`. `splice.py` rebuilds them.
- **Build the control through the same splice path.** Otherwise differences in inherited
  groups or ignore lists can contaminate the comparison. Do not substitute scores
  from the unspliced donor.

---

## 2. Write YAML

### 2.1 Existing templates (choose one before editing)

Start from a complete PTQ YAML in `configs/`. Use a copy, not the repository file.

| Template | Trunk Linear | Routed experts | Draft |
|---|---|---|---|
| [HY4 Flash](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml) | MXFP8 | Block FP8 | MTP follows the trunk formats; DFly uses FP8. |

- **Derived templates:** use the selected template as the anchor for its variants.
- **Long context:** derive from the same template. Change only `max_seq_length` / `ctx`,
  `mode` and collection limits. Decide from sensitivity and long-context losses (§3.1).
- The template fixes the **precision combination**. Search algorithms as in §1.1.
  Generate changes with `genconfig.py`. Do not edit the source template.

### 2.2 Generate variant YAMLs

**Mixed-precision allocation rules. Apply these before writing the spec.**

1. **Do not quantize the vision tower.** Keep `visual.*` and `vit.*` in BF16 via `ignore_layers`.
2. **Do not quantize layer 0.** Keep its Linear and other non-expert modules in BF16.
   Exclude it with `(?!0\.)` in `targets`.
3. **MTP follows the trunk.** Use the same Linear and MoE formats in `mtp_layers`,
   but always use `rtn`. Do not run Hessian collection or GPTQ on the draft.
4. **Use RTN for DFly**, with `fp8_block` (128×128) or `mxfp8` as specified by the
   template. Keep the matching draft groups when the checkpoint contains draft weights.
5. **For a two-projection Linear recipe, quantize only `linear_gate` and `o_proj`.**
   Do not remove either from that template or revert it to BF16.
6. **Order Linear exclusions by their performance cost on the deployment device.**
   Start with the smallest impact. Check the cost of the combination directly.
7. **Never revert routed experts to BF16.** Try algorithm, calibration and supported
   scale changes first. Only if those fail, promote selected packed expert layers
   from 4 to 8 bits. **Fallback is limited to 10% of eligible trunk expert layers,
   rounded down.** Do not choose from the weight-error profile alone. Measure ΔKL.

Use the generator. Writing target patterns from scratch makes it easy to miss modules.
The spec declares the base template, model, calibration input and variants. Inspect
the matches with `--list`, then generate only the selected variants.

```bash
python3 tools/autoquant/quant/genconfig.py --spec "$RUN_DIR/spec.yaml" --model "$MODEL" --list
python3 tools/autoquant/quant/genconfig.py --spec "$RUN_DIR/spec.yaml" --model "$MODEL" \
  --save-root "$SAVE_ROOT" --only "$v"
```

Key details:

- Match `targets` against checkpoint module names and `calibrate.args.modules`
  against runtime hook names. Check whether experts use fused `gate_up_proj`
  and `down_proj` or separate `gate_proj`, `up_proj` and `down_proj` tensors.
- **Group order determines routing.** `Router` takes the first matching group.
  Put any narrow MXFP8 replacement before the general expert group.
- **Verify the counts.** `genconfig.py` checks every group against the real
  checkpoint index. Zero matches cause a nonzero exit. Use the template's group
  names and targets rather than guessing projection aliases.
- For a checkpoint with embedded draft weights, keep the draft format consistent
  with the saved metadata. A BF16 tensor must not be interpreted as FP8.

Configuration example (excerpt from the Flash template; retain its other groups,
`targets` and `ignore_layers`):

```yaml
compression:
  quantization:
    name: mixed
    save_name: compressed-tensors
    algorithm: gptq
    config_groups:
      linear_mxfp8:
        format: mxfp8
        algorithm: gptq
        targets:
          - 're:model\.layers\.(?!0\.)\d+\.self_attn\.(?:linear_gate|o_proj|q_b_proj)$'
          - 're:model\.layers\.(?!0\.)\d+\.mlp\.shared_experts\.(?:gate_proj|up_proj|down_proj)$'
      moe_fp8:
        format: fp8_block
        block_size: [128, 128]
        algorithm: gptq
        targets:
          - 're:model\.layers\.(?!0\.)\d+\.mlp\.experts\.(?:gate_up_proj|down_proj)$'
          - 're:model\.layers\.(?!0\.)\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$'
```

**Do not add `alpha_list` to the MXFP8 group.** Its E8M0 block scales are powers of
two. Search adjustable block scales instead.

---

## 3. Run quantization

### 3.1 Calibration data

The calibration distribution determines where quantization error shows up.
Using only agent or code rollouts can hurt physics and science first: code may
never exercise the activation ranges those tasks need.

Cover at least the following families in each calibration mix. **Set a minimum
quota for every family.** Uniform random sampling can let code crowd out science
and image-text examples.

| Family | Calibration sources | Why include it |
|---|---|---|
| Code agents | Code and tool-use rollouts | Tool use and long context |
| STEM agents | Reasoning and proof traces | Multi-step reasoning |
| Science | Physics and chemistry | Detect missing science coverage early. |
| Mathematics | Mathematical reasoning | Calculation and symbolic work |
| Logic | Logic and constraint problems | Conditional reasoning |
| Knowledge and open QA | Questions and answers | Open-domain text |
| Image-text | Visual questions with local images | Vision tower activation ranges |

Render the sources and mix by quota. Fill gaps from the supplementary calibration
data. Set the [source quotas](../../tools/autoquant/README.md#calibration-quotas)
in `RUN_DIR/calibration/mix.yaml`.

```bash
python3 tools/autoquant/quant/prepare.py --src "$CALIB" --hf "$MODEL" \
  --ctx "$CTX" --mode "$MODE" --out "$RUN_DIR/calibration/main.jsonl"
python3 tools/autoquant/quant/calib_data.py mix -c "$RUN_DIR/calibration/mix.yaml" \
  --out "$RUN_DIR/calibration/ptq_data.jsonl"
```

- Supply image files locally with `--images-root`. Preserve entire image spans and
  keep the image files next to `ptq_data.jsonl` in `images/`. Missing assets must
  be fixed before calibration.
- For long text use `chunked`. Image-text rows stay intact. Do not split an image span.
- Do not confuse the image count limit (`max_images_per_prompt`) with the extra
  token budget after expansion (`vision_budget`). Check both.
- **The fraction of image rows is not the fraction of image tokens.** One long
  rollout can produce many more chunks than one visual QA example. Increase the
  image-text quota or render that source with `--mode whole` to keep one row per example.
- **Verify the output.** `images/` must be nonempty and at least one row of
  `ptq_data.jsonl` must have a nonempty `images` list. Otherwise the run did
  not cover multimodal inputs.
- **Before starting, print the counts by source and ability. Confirm that no
  single source exceeds 20% of the total and every family above is covered.**
  Count the prepared rows by `source` and check the original source labels if
  the mixing spec renames buckets.

#### If a dataset regresses, check for missing calibration data before changing formats

| Regression | Likely gap | What to add |
|---|---|---|
| Vision | Too few chunks with images | Supplementary image-text rows, or `--mode whole` for that source |
| Science, logic or math | Reasoning traces | Training examples from the corresponding family |
| Long context | Short context or unsuitable mode | Increase `ctx` and try chunking. |

Check topic counts **before starting**. Fill missing families from `{extra_calib_path}`
in the [task prompt](../../tools/autoquant/PROMPT.md), then generate `ptq_data.jsonl`.
If scores fall after quantization, **return to the mix or mode and recollect H**.
Use a fresh cache key. Changing the format is not the only option.

#### Context length and collection mode are search variables

Set `ctx` (= `dataset.max_seq_length`) and `mode` together. Both trade coverage
against cost. **Choose based on the current model's sensitivity, not a fixed recipe.**

- `mode` controls how much of a long sample contributes to H. `chunked` includes
  the beginning, middle and end. `whole` keeps one row. With `keep-tail`, the
  middle is lost. `mixed` combines adjacent short text rows from the same source.
- Larger `ctx` means fewer but more expensive steps for a fixed token budget.
  Use it to address a measured long-context regression. Search formats and
  algorithms at a smaller `ctx` first.
- `max_tokens_per_module` and `rows_per_expert` stop collection in arrival order,
  favoring earlier rows. Set the corresponding limit to 0 to disable that stop.
  Sampling rows and changing the set used to estimate H are different operations.
- Start with small `ctx` and `chunked`. Try larger `ctx` or `mixed` separately if
  long-context scores drop. Decide from the current KL and evaluation results.

#### `tools/autoquant/quant/prepare.py`: source to `ptq_data.jsonl`

Render rollouts or conversations into rows with `applied_message` and `images`.
Store images by content in the adjacent `images/` directory.

- **Source:** use `--source rollout` for rendered `input` and `output`, or `sft`
  for conversations. Use the checkpoint's chat template with `tools` and
  `reasoning_effort` when supplied.
- **Sampling:** `--limit` reads the first N rows. `--num-samples` randomly selects
  N rows with `--seed`. `--max-length` is an alias for `--ctx`.
- **Mode:**
  - `chunked`: split each long text into chunks that fit `ctx`.
  - `whole`: keep one row per example. Use `--truncate` for overlong text.
  - `mixed`: pack adjacent short texts, retain the final partial pack and leave
    image rows intact.
- **Truncation:** for `whole` or `mixed`, `head` discards the end and `keep-tail`
  keeps tokens from both ends. Without an explicit truncation policy, overflow fails.
- **Images:** `--images-root` points to the local image directory. Check placeholders
  and expanded length with `calib_data.py check -c "$cfg" --require-images`.

### 3.2 Calibration and quantization: TP 8, `mp`, one job per host

For the eight-GPU Flash recipe, use one host for each calibration or scoring job.
Use `tp_size: 8` and `distributed_executor_backend: mp`, not Ray.

```yaml
compression:
  calibrate:
    tp_size: 8
    distributed_executor_backend: mp
```

The calibration stage dispatches as needed. GPTQ uses `hessian_collect` for H.
If only activation maxima are needed, use the lighter `calibrate` path.
**Calibrate once and reuse the results** across compatible variants.

```bash
# 1) Check the calibration inputs.
cfg="$RUN_DIR/configs/$v.yaml"
python3 tools/autoquant/quant/run_ptq.py -c "$cfg" --require-images --dry-run

# 2) Collect once, or reuse matching statistics, then quantize.
python3 tools/autoquant/quant/run_ptq.py -c "$cfg" --require-images
```

- **Calibration artifacts are shared.** Check `cache_dir` in the manifest. Reuse H
  and statistics only when the collection inputs match. When the mix or collection
  settings change, **recollect H** rather than silently using the previous estimate.
- The output is `out/` under the YAML's `global.save_path`.
- Check free devices with `nvidia-smi`. Run separate jobs on separate hosts.
  Competing jobs on one host can slow both down or exhaust memory.
- **H is outside the `gpu_memory_utilization` budget.** For the Flash template:
  - Set `enable_mtp: false`. Draft expert Hessians can concentrate on a single rank.
    RTN draft groups do not need them.
  - Leave room for KV cache. A layer of FP32 expert Hessians costs
    `n_experts * d² * 4` bytes. Do not rely on utilization alone to make H fit.
  - **`dataset.num_samples` must equal the number of prepared rows in
    `dataset.data_path`, or be 0 to read all rows.** A prefix breaks the topic quotas.
    Control sampling during preparation. Keep the total at or below 1,000 rows
    where possible. For many rows or long contexts, adjust `max_tokens_per_module`,
    `rows_per_expert` or `row_stride` first.
- Check the export immediately: `out/config.json` exists, `config_groups` covers the
  intended layers and the expected embedded draft tensors are present.

---

## 4. QDQ emulation scoring

### 4.1 Draw validation samples from the baseline evaluation datasets

Do not maintain an unrelated KL corpus. **Sample the datasets used by the baseline
tasks.** Measure KL on the abilities the drop budget is supposed to protect.

1. Identify the datasets and versions used by the baseline.
2. Obtain the approved development cases and recorded trajectories for those datasets.
3. Convert the local exports into the input format accepted by `kl_score.py --val`.

```bash
python3 tools/autoquant/judger/build_val_set.py --model "$MODEL" \
  --input code="$CODE_ROWS" --input physics="$PHYSICS_ROWS" \
  --per-source 16 --max-tokens 32768 --out "$RUN_DIR/val.jsonl"
```

With enough input, this selects 16 code trajectories and 16 physics examples
(prompt and recorded response). Each is capped at `--max-tokens`. For a different
benchmark, change the input sources and sample counts accordingly.

### 4.2 How to score

Set `K` to the top-k size. For the per-token comparison in §1.2.5, replace
`kernels=()` with `kernels=(--moe-backend emulation_pertoken)` only on a
supported expert checkpoint.

```bash
J=tools/autoquant/judger
kernels=()
opts=(--run-dir "$RUN_DIR" --val "$RUN_DIR/val.jsonl" --tp 8 --max-num-seqs 4 --k "$K")
# Only for a new reference.
python3 "$J/kl_score.py" ref --model "$MODEL" "${opts[@]}"
python3 "$J/kl_score.py" score --bf16 --model "$MODEL" "${opts[@]}"
# Score the candidate.
python3 "$J/kl_score.py" score --name "$v" --model "$SAVE_ROOT/$v/out" \
  "${opts[@]}" "${kernels[@]}"
```

- **Use deterministic execution.** Set the supported runtime flags before launching
  each process. See the [reference setup](../../tools/autoquant/judger/README.md#fix-the-reference).
- Cache the reference in `baseline/ref/ref.npz`. After a zero-error BF16 self-check,
  **do not recompute it** for the same protocol.
- `--moe-backend emulation_pertoken` uses a dynamic outer activation scale per token
  on supported expert formats. Use the same option for compatible mixed checkpoints;
  MXFP8 experts keep their block scales.
- Run one TP 8 scoring job per host. Put parallel jobs on different hosts.
- **If memory is still in use after a crash, check your own workers first.**
  A TP worker can outlive the main process. Its command line may not contain
  the model path. A host PID may not be visible inside the container.
  Confirm ownership and stop only your own stalled workers before retrying.
- Choose `--gpu-memory-utilization` for the device. Do not hard-code a value
  from another machine.
- **Distinguish weight memory from activation memory.** A small change in weight
  size can coincide with a large activation peak under emulation. Lower utilization
  does not shrink a fixed peak. Use `Model loading took` and `Available KV cache memory`
  to estimate `budget - weights - KV headroom` for activations and overhead.
  Reduce `max_num_batched_tokens`, **not `max_model_len`**.
- **After changing any scoring parameter, rescore an existing result under the new
  settings and compare it bit for bit.** Do not compare incompatible runs.
- Results go to `<out>/kl_<variant>.json`. Use distinct `--name` values when several
  variants point to the same model directory. Do not overwrite another result.
- Summarize with `python3 tools/autoquant/judger/report.py --kl-dir "$RUN_DIR/kl" --baseline "$anchor" --per-source`.

### 4.3 Scoring metrics

#### All fields

The scorer reports each sample and the averages `mean` and `mean_<source>`.
See [metric definitions](../../tools/autoquant/judger/README.md#reading-the-scores).

| Category | Field | Meaning |
|---|---|---|
| Divergence | `fkl` | Forward KL: penalizes probability mass lost by the candidate. **Primary.** |
| | `rkl` | Reverse KL: sensitive to mass present in the candidate but not the reference. |
| | `jsd` | Jensen-Shannon divergence, symmetric and bounded. |
| | `fkl_stable` | Same input, different arithmetic. Diagnostic only. |
| | `fkl_formula_err` | Absolute difference between the two FKL calculations. A large value suggests a numerical issue. |
| Flips | `top1_flip` | Fraction of greedy tokens that differ from BF16. |
| | `ent_w_top1_flip` | Flip rate weighted by reference entropy. **Primary.** |
| | `ent_ref` | Mean reference entropy, which varies by topic. |
| Likelihood | `nll` / `ppl` | Candidate NLL on the observed next token; `ppl = exp(mean nll)`. |
| | `nll_cov` / `ppl_cov` | Use only positions where both top-k sets contain the target. |
| | `nll_ref` / `ppl_ref` | Corresponding reference metrics. |
| | `nll_ref_cov` / `ppl_ref_cov` | Reference metrics on jointly covered positions. |
| | `coverage` | Fraction of targets in both top-k sets. |
| | `target_in_topk` | Fraction of targets in the reference top-k. |
| Metadata | `positions` | Number of tokens minus one; the first token has no prediction. |
| | `ref_tail` / `cand_tail` | Average missing probability mass on each side. Large tails invalidate the approximation. |
| | `id` / `source` | Sample identifier and source. |

#### Use two metrics for selection

| Primary metric | Why |
|---|---|
| `fkl` | Measures how much of the reference distribution is lost. Reverse KL answers a different question. |
| `ent_w_top1_flip` | Plain `top1_flip` weighs every change equally. The weighted rate uses reference entropy, so high-entropy positions contribute more. |

**Inspect both.** Weight rounding can change the argmax, while activation rounding
can change the shape of the distribution. If the metrics disagree, favor the one
that tracks downstream evaluation more closely.

Use the other fields for diagnosis:

| Question | Check |
|---|---|
| Did the distribution collapse or diverge? | Look for spikes in `jsd` and `rkl`. |
| Is the approximation reliable? | Check `ref_tail`, `cand_tail` and the arithmetic check `fkl_formula_err`. |
| Did likelihood deteriorate sharply? | Read `nll_cov`, not `nll`, together with `coverage`. |

**Do not use NLL as a primary selection metric.** When a target is outside top-k,
its log probability is estimated by distributing the tail uniformly. This can
inflate `nll`. Use `nll_cov` and check how much is covered.

**Never compare absolute KL across topics.** Token counts, entropy, distributions
and truncation bias differ. Subtract paired scores within each topic.

**Scoring requirements:**

- **Bias is not variance.** Increasing `k` addresses truncation bias. It does not
  replace independent samples or consistent paired differences.
- Rank by **paired, per-sample t statistics**, not by mean differences alone.
  **Treat `|t| < 2` as a tie.**
- Sample size limits the smallest resolvable difference. Add samples if necessary.
  If that is not possible, use the downstream benchmark.
- **Do not rank layers with an unvalidated k.** Single-layer effects can be as
  small as the noise, and rankings can reverse.

**Repeat two checks on the current base model:**

1. **BF16 self-comparison.** Both `fkl` and `top1_flip` must be **exactly zero**.
   Otherwise check determinism and the scoring path. Disregard candidate scores
   until the control passes.
2. **Resolution.** Use a pair with a known difference to measure the two-standard-error
   resolution. An effect below that resolution is inconclusive.

Drop budgets, task noise and passing scores belong to the current evaluation.
**Do not reuse historical values.**

---

## 5. Create a model card

The local card records the completed evaluation. Create it after §7, once `track.py`
lists the completed variant in `eligible`.

```bash
python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR" card "$v" --note "$description"
```

### Naming convention (required)

**Experiment name (`exp_name`) = variant ID = checkpoint parent directory =
`expctl.py`'s `<variant>`.**

```text
linear_{format}_{modules}_{algorithm}{_linear_options}-moe_{format}{_algorithm}{_moe_options}{-calibration}
```

Example: `linear_mxfp8_lg_o_qb_gptq-moe_fp8_block_gptq_alphalist`.

| Part | Values | Rule |
|---|---|---|
| `linear_{format}` | `linear_mxfp8`, `linear_fp8_block`, `linear_bf16` | Covers attention projections and shared experts. For BF16, omit the module and algorithm fields. |
| `{modules}` | `lg` = `linear_gate`, `kva` = `kv_a_proj_with_mqa`, `o` = `o_proj`, `qa` = `q_a_proj`, `qb` = `q_b_proj`, `sh` = shared experts | Join aliases alphabetically with `_`. Omit layer IDs for full coverage; otherwise append `l<ids>`, e.g. `l1_20_30`. Omit `sh` when shared experts follow attention. |
| `{algorithm}` | `rtn`, `gptq` | Use the group's `algorithm`. |
| `moe_{format}` | `moe_fp8_block`, `moe_mxfp8` | Routed expert format. |
| `{_algorithm}` | `rtn`, `gptq` | Routed expert algorithm. |
| `{_moe_options}` | `alphalist`, `skip<ids>_<format>`, `ctrl` | Include every fallback layer ID. Mark a control with `ctrl`. |
| `{-calibration}` | Calibration change | Omit for standard calibration. |

- Use `_` **within** a part and `-` **between** Linear, MoE and calibration.
- **Name the experiment once.** Use the same string in `configs/<variant>.yaml`,
  `<variant>/state.json`, `kl/kl_<variant>.json`, `<save_root>/<variant>/out`,
  the `expctl.py` command and the local card directory.
- Choose the name before creating the card. State **which layers and which recipe**
  changed in `--note`. Check the expected draft weights first (§2).

---

## 7. Set up evaluation tasks and resources

### 7.1 Acceptance criteria

**Confirm the passing threshold before evaluation.** Do not reject a candidate
against an assumed threshold.

Use the current task definition and its `allowed_drop`. For a higher-is-better
score, `test >= baseline - allowed_drop`. Different dataset versions are different
tasks, not alternative thresholds for the same score.

**State how repeated runs are aggregated.** A mean, a trimmed mean and the higher
score from a permitted retest can give different verdicts for the same candidate.
Use the rule agreed for that task. Recheck the active rule before submission;
do not copy thresholds from an old snapshot.

### 7.4 Create and track evaluation tasks

Start from the baseline task. Change the checkpoint, requested dataset scope and
allocated resources. Inherit the inference and decoding settings, including parallelism,
KV cache and backend options. Do not reconstruct the task just from its name.
Use a separate run directory for a [validation subset](../../tools/autoquant/benchmarks/README.md).
Keep `TASKS` and the run directory identical within each baseline and candidate pair.

```bash
bench=(python3 tools/autoquant/benchmarks/run.py --run-dir "$RUN_DIR" --config "$TASKS" \
       --tp 8 --max-num-seqs 4)
"${bench[@]}" --baseline --model "$MODEL"
"${bench[@]}" --variant "$v" --model "$SAVE_ROOT/$v/out" "${kernels[@]}"
```

**Full evaluation** runs every dataset in the selected suite without a subset filter.
One or two sensitive datasets do not constitute a full run.

**Evaluation order** (do not start with the full suite):

1. Run the validation datasets first.
2. Only if **every validation dataset** meets its budget (§7.1), run the **full suite**.
3. **Allow one retest** on a dataset that loses accuracy. A grader error or null score
   requires a rerun; it is not a score.
4. If the retest still fails, isolate that dataset for validation (§4.1). Use KL and
   entropy-weighted top-1 flips to identify the affected capability, then test Linear
   sensitivity or adjust that family's calibration quota. **Do not guess by rerunning
   the benchmark repeatedly.**

Use `python3 tools/autoquant/track.py --run-dir "$RUN_DIR"` to summarize progress,
candidate verdicts, task scores and KL results in `report.md` and `summary.json`.

### 7.5 Record progress with `expctl.py` and `MEMORY.md` at every stage change

The tracker reads KL and evaluation scores. It cannot infer what a variant is doing
from the scores alone. Record each transition or an active job may appear pending.

```bash
ctl=(python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR")
"${ctl[@]}" set "$v" --stage pending --config "$RUN_DIR/configs/$v.yaml"
# run_ptq.py records calibration and quantization.
"${ctl[@]}" set "$v" --stage scoring --ckpt "$SAVE_ROOT/$v/out"
"${ctl[@]}" set "$v" --stage scored --kl "$RUN_DIR/kl/kl_$v.json"
"${ctl[@]}" set "$v" --stage evaluating
"${ctl[@]}" set "$v" --stage done --eval "$RUN_DIR/eval/$v/metrics.json"
"${ctl[@]}" ls --json
```

- Stages: `pending`, `calibrating`, `quantizing`, `quantized`, `scoring`, `scored`,
  `evaluating`, `done`, `failed`. **Report failures as `failed` with the cause in
  `--note`**. Otherwise a failed job just looks slow.
- **`<variant>` must be the `exp_name` from §5.** Do not introduce a shorter alias.
- **Register unstarted variants as `pending`** with `--config` to show the size
  of the search.
- Calibration can be shared. Record each distinct calibration job that runs in parallel.
- Use `--note` to explain why a job is waiting.
- Update `WORK_DIR/MEMORY.md` at every stage change. Record progress, candidates,
  conclusions, open questions and failed TP, memory or parameter combinations.
  Use this record to resume after an interruption.

---

## 8. Complete command sequence: a few fallback layers

Start with the prepared data, BF16 control (§4) and task baseline (§7.4).
This example requires a [spec with a supported packed expert group](../../tools/autoquant/README.md#expert-fallback).
It does not apply to the stock Flash FP8 expert group.
Set `anchor`, `err2`, `err3`, `block` and `ends` to the full variant names for
the control, two error-ranked sets, a contiguous block and a split set within
the §2.2 budget. Use the same candidate kernel flags for scoring and evaluation.

```bash
set -euo pipefail
AQ=tools/autoquant
ctl=(python3 "$AQ/expctl.py" --run-dir "$RUN_DIR")
variants=("$anchor" "$err2" "$err3" "$block" "$ends")

# 0) Generate the configs.
python3 "$AQ/quant/genconfig.py" --spec "$RUN_DIR/spec.yaml" --model "$MODEL" \
  --save-root "$SAVE_ROOT" --only "${variants[@]}"
for v in "${variants[@]}"; do
  "${ctl[@]}" set "$v" --stage pending --config "$RUN_DIR/configs/$v.yaml"
done

# 1) Quantize one variant at a time.
for v in "${variants[@]}"; do
  python3 "$AQ/quant/run_ptq.py" -c "$RUN_DIR/configs/$v.yaml"
done

# 2) Score serially on one host. Record each stage as it happens.
for v in "${variants[@]}"; do
  "${ctl[@]}" set "$v" --stage scoring --ckpt "$SAVE_ROOT/$v/out"
  if RUN_DIR="$RUN_DIR" VARIANT_ROOT="$SAVE_ROOT" bash "$AQ/judger/score.sh" "$v" -- \
       --tp 8 --max-num-seqs 4 --k "$K" "${kernels[@]}"; then
    "${ctl[@]}" set "$v" --stage scored --kl "$RUN_DIR/kl/kl_$v.json"
  else
    "${ctl[@]}" set "$v" --stage failed --note "KL scoring failed"
    exit 1
  fi
done

# 3) Summarize.
unset v
python3 "$AQ/judger/report.py" --kl-dir "$RUN_DIR/kl" --baseline "$anchor" --per-source
```

Set `v` to the selected experiment name from the comparison. After validation
passes, use `bench` from §7.4 with the full suite and its matching baseline.

```bash
# 4) Evaluate the selected candidate on the full suite.
"${ctl[@]}" set "$v" --stage evaluating
if "${bench[@]}" --variant "$v" --model "$SAVE_ROOT/$v/out" "${kernels[@]}"; then
  "${ctl[@]}" set "$v" --stage done --eval "$RUN_DIR/eval/$v/metrics.json"
else
  "${ctl[@]}" set "$v" --stage failed --note "Evaluation failed"
  exit 1
fi

# 5) Refresh the scores.
python3 "$AQ/track.py" --run-dir "$RUN_DIR"

# 6) Only after the full evaluation passes, create the local card (§5).
# "${ctl[@]}" card "$v" --note "$description"
```

---

## 9. File map

### Reference documents

| File | Contents |
|---|---|
| [AutoQuant README](../../tools/autoquant/README.md) | Local templates, calibration, command examples and runtime options |
| [Scoring guide](../../tools/autoquant/judger/README.md) | Reference setup, fields and interpretation |
| [Evaluation guide](../../tools/autoquant/benchmarks/README.md) | Task configuration and acceptance criteria |

### Experiment scripts

| File | Purpose |
|---|---|
| [expctl.py](../../tools/autoquant/expctl.py) | Record and query each variant's stage (§7.5). |
| [report.py](../../tools/autoquant/judger/report.py) | Export layer, block and Linear sensitivity data as JSON tables (§1.2.6). |

### Tools

| Path under `tools/autoquant/` | Purpose |
|---|---|
| [judger/kl_score.py](../../tools/autoquant/judger/kl_score.py) | Build the reference and score QDQ emulation with `ref` and `score`. |
| [quant/genconfig.py](../../tools/autoquant/quant/genconfig.py) | Expand `spec.yaml` into PTQ YAMLs and reject groups with no matches. |
| [judger/report.py](../../tools/autoquant/judger/report.py) | Compare absolute scores, paired ΔKL and t statistics by topic. |
| [track.py](../../tools/autoquant/track.py) | Summarize evaluation status and scores. |
| [quant/splice.py](../../tools/autoquant/quant/splice.py) | Splice compatible trunk expert layers. |
| [judger/score.sh](../../tools/autoquant/judger/score.sh) | Score a queue with optional `@act`, `@re_w` or `@re_wa` controls. |
| [judger/build_val_set.py](../../tools/autoquant/judger/build_val_set.py) | Build validation trajectories from local exports. |
| [quant/prepare.py](../../tools/autoquant/quant/prepare.py), [quant/calib_data.py](../../tools/autoquant/quant/calib_data.py) | Render, mix and check calibration inputs. |
| [quant/run_ptq.py](../../tools/autoquant/quant/run_ptq.py) | Collect statistics and export quantized weights. |
| [benchmarks/run.py](../../tools/autoquant/benchmarks/run.py) | Run the baseline and candidate tasks. |
| [judger/emulation](../../tools/autoquant/judger/emulation/README.md) | Expert scales, Linear activation QDQ and projection ablations. |
