---
name: quant-search
description: Search AngelSlim quantization recipes, run layer and W/A sensitivity analysis, diagnose accuracy drops, compare transforms and Hessian weighting, score candidates with multi-metric QDQ emulation, and validate with offline benchmarks. Use when searching quantization configs, analyzing layer sensitivity, debugging quantization accuracy loss, tuning calibration data, or evaluating quantized checkpoints locally.
disable-model-invocation: true
---

# Quantization Search Workflow

Find the smallest deployable change that meets the accuracy and resource budgets. For diagnosis, stop at a reproducible comparison and the next controlled experiment. For export, return the chosen YAML, checkpoint, runtime requirements, baseline, paired multi-metric distribution scores, and offline benchmark results. Never promote emulated timing as native throughput.

> This skill defines **how to run the search** and contains no measured scores. Verify a zero BF16 self-check noise floor on the **current** model and protocol, and read all baselines, drop budgets, and noise floors from the current run.
> Conventions: `tools/` and `configs/` are relative to the repo root; `RUN_DIR=<WORK_DIR>/<group>`, `SAVE_ROOT=$RUN_DIR/checkpoints`, `MODEL` is the BF16 checkpoint, `CALIB` is calibration JSONL, `TASKS` is the offline task YAML, and `v` is the canonical experiment name (`exp_name`).

## Workflow

Inputs: `MODEL` + `CALIB` (+ optional extra calibration) + target formats + drop budget (default: **<= 1 point** drop, retesting allowed; §7.1).

1. **Design search space & analyze sensitivity (§1):** Separate weight from activation sensitivity; pick transforms, scale search, Hessian weighting, or layer fallback.
2. **Prepare & mix calibration data (§3.1):** Verify topic coverage first; fill gaps from supplementary data.
3. **Calibrate & quantize (§§2–3):** Share cached BF16 Hessians across compatible variants; fit transform plans per variant.
4. **Score with QDQ emulation (§4):** Shortlist deployable candidates by paired `fkl` and `ent_w_top1_flip`.
5. **Evaluate on offline datasets (§7):** Run sensitive validation tasks directly on the quantized checkpoint (`SAVE_ROOT/<v>/out`); run the full offline suite (and optional holdout) only after all validation tasks pass.
6. **If a candidate fails:** Follow the decision tree below. If a task still fails after retesting, isolate it as a KL validation source (§4.1) before changing recipes.
7. Stop at the requested scope or trial budget; if nothing passes, report the best measured trade-off and failed gates.

### States and guards

Use `expctl.py` stages (§7.2). Every transition requires evidence:

| State -> next state | Guard |
|---|---|
| `pending` -> `calibrating` | `configs/<v>.yaml` exists and every group's `targets` match > 0 tensors. |
| `calibrating` -> `quantizing` | Required Hessian shards, activation stats, and variant transform plan are complete. |
| `pending` -> `quantizing` | Recipe requires no separate calibration pass (data-free / RTN without static input stats). |
| `quantizing` -> `quantized` | `out/config.json` exists, `config_groups` matches intended layers, and online sidecars exist if used. |
| `quantized` -> `scoring` | Complete checkpoint reloads on every rank; BF16 self-check passes. |
| `scoring` -> `scored` | `kl_<v>.json` is complete, `quality.rankable` is true, and BF16 noise floor is zero. |
| `scored` -> `evaluating` | Deployable candidate ranks in top N by paired `fkl` + `ent_w_top1_flip`. |
| `evaluating` -> `done` | All required offline tasks finished; verify pass/retest verdicts via `track.py` (§7.1). |

Return paths: **`scored` -> `quantizing`** (KL too high: change algorithm/format/layers); **`evaluating` -> `calibrating`** (calibration gap: update mix or H weighting and recollect H under a new cache key); **`evaluating` -> `scoring`** (retest still fails: isolate dataset for KL scoring); **`failed` -> `pending`** (fix root cause and record in `--note`).

### Accuracy-drop decision tree

1. **BF16 control nonzero or all topics collapse** -> fix determinism, input rendering, `group_hits`, `[gptq->rtn]` fallbacks, or hook coverage before tuning.
2. **Single domain regresses** (vision, science, or long context) -> check calibration topic quotas and `ctx`/`mode` (§3.1); add missing family data and recollect H.
3. **Broad regression or unclear root cause** -> run W/A decomposition (§1.2) and Linear module ablation:
   - **Activation-sensitive** (`@act - weight_only` large) -> test offline transforms (`smooth`, `awq`, `r1_rot`), local-only `ostquant`/`flatquant`, or `--moe-backend emulation_pertoken` (verify serving support before deployment).
   - **Weight-sensitive** (`weight_only - control` large) -> drop `smooth`; test `alpha_list` on adjustable float-scale formats (`fp8_block`, `int4_group`); test router-weighted MoE H (`gate_weight: router`) or `token_weight` (`entropy`/`high_entropy`/`fisher`/`margin`).
4. **Still slightly below budget** -> within the §2.2 budget (MoE <= 10%), measure contiguous-block fallbacks via `splice.py` or keep the lowest-cost Linear projection at higher precision.

## 0. Tools (read this first)

Run from the repository root. Paths below are relative to `tools/autoquant/`.

| Purpose | Tool | Key arguments |
|---|---|---|
| Record/inspect experiment stages | `expctl.py` | `--run-dir`, `set` / `ls --json` |
| Prepare and mix calibration data | `quant/prepare.py` | `--src` / `--mix`, `--hf`, `--ctx`, `--mode`, `--out` |
| Generate and validate PTQ YAMLs | `quant/genconfig.py`, `quant/run_ptq.py` | `--spec` / `--template`, `--list`; `-c`, `--dry-run` |
| Build distribution val set, run multi-metric scoring, and report | `judger/build_val_set.py`, `judger/kl_score.py`, `judger/report.py` | `ref` / `score`, `--baseline`, `--per-source`, `--sensitivity-dir` |
| Run offline benchmarks and track verdicts | `benchmarks/run.py`, `track.py` | `--config`, `--model`, `--baseline` / `--variant`; `--run-dir` |

```bash
python3 tools/autoquant/expctl.py --help
python3 tools/autoquant/benchmarks/run.py --help
```

## 1. Design the search space

Set pass criteria first (default: <= 1 point drop with retest allowed, plus protected topics). Follow four principles:
1. **Change one group of variables at a time** (never change Linear and MoE together).
2. **Fall back whole routed expert layers** (`gate_up_proj` + `down_proj` together; vLLM requires one scheme per routed layer).
3. **Do not default to the maximum fallback budget**; test smaller layer counts first.
4. **Let evidence drive search order**: the dimensions below are an optional space, not a mandatory sweep. State a hypothesis and control for every experiment.

### 1.1 Quantization algorithm search space

Use **`PTQWeightOnly` (`quantization.name: mixed`)** for mixed-precision search (HY4, MoE, transforms, weighted Hessians). Native **`PTQ`** applies one whole-model recipe (`int4_awq`, `int4_gptq`/`gptaq`, `fp8_*`, `fp8_lepto`, `int8_dynamic`, `w4a8_fp8`, `daq`, `SpinQuant`). Full format parameters, conversion order, and unimplemented methods are in [references/algorithms.md](references/algorithms.md).

| Dimension | Supported values | Key constraint |
|---|---|---|
| Format | `fp8_block`, `int8_channel`, `int4_group`, `mxfp4`, `mxfp8` (model-dependent) | Respect model adapter and runtime kernel support. |
| Quantizer | `rtn`, `gptq` (`damp`, `batch_rows`, `mode`: `per_column` \| `static_groups`) | GPTQ requires Hessians (`H`). |
| Pre-transform | `smooth`, `awq`, `r1_rot`, `ostquant`, `flatquant` | At most one transform before `rtn`/`gptq`. |
| Scale search | `alpha_list` | Adjustable float scales only (`fp8_block`, `int4_group`); **not** MX E8M0. |
| H weighting | `gate_weight: router` (AGQ), `token_weight: entropy \| high_entropy \| fisher \| margin` | Changing inputs requires a fresh H cache key. |
| KV-cache calib | `kv_granularity`, `search_kv_scale` (`vllm_calib/calibrate.py`) | Orthogonal to weight quantization. |
| Mixed precision | `config_groups` + `ignore_layers`, or `splice.py` | `ignore_layers` first; groups match in declaration order. |

#### Choose one transform before RTN or GPTQ

Specify `[transform, quantizer]` on a group (e.g. `[ostquant, gptq]`) and compare against plain `[quantizer]` on identical modules.
- **`smooth` / `awq`**: offline-folded power-of-two channel scaling. In `convert.py`, both require non-legacy `fp8_block` (128x128, `scale_fmt: float`) and **no `alpha_list`**. Folded pairs cover attention and `shared_experts.up_proj -> down_proj`; **routed experts are silently skipped** (verify `genconfig.py` resolved count and `smooth/search.json`).
- **`r1_rot`**: global block Hadamard rotation across the **entire** residual stream (power-of-two `block_size` dividing hidden width). Cannot mix with local transforms, static input scales, or layer splicing.
- **`ostquant` / `flatquant`**: learned block orthogonal (`ostquant`) or Kronecker (`flatquant`, with `linear`/`subblock`/`block` replay and optional `learnable_clipping`) transforms for `fp8_block`, `mxfp8`, or `int4_group` (`act: fp8`). **Require online activation hooks** (`out/angelslim/linear_transforms.safetensors`); restrict deployable shortlists to folded/untransformed checkpoints unless the serving runtime mounts these hooks.

**Hard constraints:** (1) Respect the model adapter—never edit `model.name`. (2) Never put `alpha_list` on `mxfp4`/`mxfp8` (E8M0 power-of-two scales) or on `smooth`/`awq` groups. (3) Let `genconfig.py`/`run_ptq.py` derive `calibrate.args.modules` (or keep a verified template regex) to avoid missing Linear H or unused draft H. (4) Keep `save_name: compressed-tensors` so experts are stored separately. (5) Verify every `config_groups` hit count—unmatched targets stay BF16 silently.

### 1.2 Layer sensitivity

Separate three orthogonal dimensions—never conflate them:

| Dimension | Question | Method |
|---|---|---|
| 1. `layer_id` (depth) | Which layers need fallback? | Screen by weight/H error -> rank by paired ΔKL on contiguous splices. |
| 2. `layer_type` (module) | Which Linear projections regress? | Enable one Linear group at a time via `genconfig.py`; order fallbacks by runtime cost. |
| 3. Error source (W vs A) | Weights or activations? | Compare weight-only vs `@act` / `@re_w` / `@re_wa` probes on the same checkpoint. |

- **Depth (`layer_id`)**: Local weight error cannot reliably rank layers within a narrow depth band, and single-layer ΔKL is **non-additive**. Rule out regions via single-layer scans, then measure contiguous blocks directly. Switch whole expert layers to MXFP8 within the adapter budget (§2.2); keep the remaining experts quantized.
- **Module (`layer_type`)**: Keep the MoE recipe byte-identical between control (all trunk Linear BF16) and each single-group Linear variant. Report both `fkl` and `ent_w_top1_flip` (they can rank inversely).
- **W vs A decomposition**: For MXFP8 Linear (`--linear-backend emulation`), `Weight sensitivity = fkl(weight_only) - fkl(control)` and `Activation sensitivity = fkl(@act) - fkl(weight_only)` (similarly `@re_w`/`@re_wa` for unquantized latent routed projections; `--moe-weight-only` for packed experts). **Native W8A8 FP8 Linear already quantizes activations—never treat its default score as W8A16.** If `@act` OOMs, reduce `max_num_batched_tokens`, never `max_model_len`.
- **Splice without requantizing** (excluded for `r1_rot` and online transforms; build the control through the same `splice.py` path and verify top-level, group, and `text_config.quantization_config` metadata):

```bash
python3 tools/autoquant/quant/splice.py --run-dir "$RUN_DIR" --mode trunk \
  --base "$SAVE_ROOT/$anchor/out" --from "$SAVE_ROOT/$donor/out" \
  --layers "$layers" --max-fallback-layers "$budget" --out "$SAVE_ROOT/$v/out" --hardlink
python3 tools/autoquant/judger/report.py --kl-dir "$RUN_DIR/kl" --baseline "$anchor" \
  --layers-of "$RUN_DIR/configs" --group "$group" --per-source --sensitivity-dir "$RUN_DIR/kl"
```

See [references/pipeline.md](references/pipeline.md) for the `sens_*.json` schema.

## 2. Write YAML

### 2.1 Existing templates (choose one before editing)

Copy a template from `configs/` into `RUN_DIR/configs/`—never edit the repo template.

| Template | Trunk Linear | Routed experts | Draft |
|---|---|---|---|
| [HY4 Flash](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml) | MXFP8 | Block FP8 | MTP follows trunk; DFly FP8 |
| [HY4 text trunk](../../configs/Hy4/ptq/mixed/Hy4_autoquant_fp8.yaml) | MXFP8 | Block FP8 | Excluded; RTN anchor |

For Qwen/GLM templates and HY4 text-only runtime checks (`check_runtime.py --model "$MODEL" --hy4-text-only` + real BF16 prefill), see [AutoQuant README](../../tools/autoquant/README.md). Do not copy HY4 layer-0/draft rules to other families.

### 2.2 Generate variant YAMLs

**HY4 mixed-precision allocation rules (apply before writing `spec.yaml`):**
1. Keep the vision tower (`visual.*`, `vit.*`) in BF16 via `ignore_layers`.
2. Keep layer 0 non-expert modules in BF16 (`(?!0\.)` in `targets`).
3. `mtp_layers` follow the trunk formats with `algorithm: rtn` (never GPTQ on drafts).
4. Keep `dfly_layers` in `fp8_block` (128x128) or `mxfp8` RTN when draft weights exist.
5. In a two-projection Linear recipe (`linear_gate`, `o_proj`), do not drop either.
6. Order any Linear BF16 exclusions from lowest to highest target-device runtime cost.
7. Keep routed experts quantized. After algorithm, calibration and scale tuning, use measured ΔKL to switch at most **10% of eligible trunk expert layers** (rounded down) from block FP8 to MXFP8. Both use 8-bit weights but different scale layouts.

```bash
python3 tools/autoquant/quant/genconfig.py --spec "$RUN_DIR/spec.yaml" --model "$MODEL" --list
python3 tools/autoquant/quant/genconfig.py --spec "$RUN_DIR/spec.yaml" --model "$MODEL" \
  --save-root "$SAVE_ROOT" --only "$v"
```

```yaml
base:
  template: auto
  dataset: {data_path: calibration/ptq_data.jsonl, max_seq_length: 2048}
  calibrate:
    tp_size: 8
    max_num_seqs: 1
    args: {language_model_only: true}
variants:
  anchor: {}
  linear_ostquant:
    groups: {linear_mxfp8: {algorithm: [ostquant, gptq]}}
    calibrate:
      args:
        smooth:
          num_samples: 16
          sample_tokens: 128
          ostquant: {block_size: 64, steps: 20, lr: 0.01}
  router_weighted:
    calibrate: {args: {gate_weight: router, gate_weight_power: 1.0}}
  uncertain_tokens:
    calibrate: {args: {token_weight: high_entropy, token_weight_floor: 0.25}}
```

## 3. Run quantization

### 3.1 Calibration data

Uniform sampling from one source (e.g. code rollouts) often hurts science first. Print counts by source before running; ensure **no single source exceeds 20%** and cover all seven families using [source quotas](../../tools/autoquant/README.md#calibration-quotas):

| Family | Typical content | Why include it |
|---|---|---|
| Code agents | Code & tool-use trajectories | Tool calling & long context |
| STEM agents | Multi-step reasoning / proofs | Deep reasoning traces |
| Science | Physics & chemistry | Early indicator of missing domain coverage |
| Mathematics | Symbolic & numerical math | Calculation accuracy |
| Logic | Constraint & conditional logic | Structured deduction |
| Knowledge & QA | Open-domain Q&A | General language distribution |
| Image-text | Local visual Q&A with images | Vision tower activation ranges |

```bash
python3 tools/autoquant/quant/prepare.py --src "$CALIB" --hf "$MODEL" \
  --ctx "$CTX" --mode "$MODE" --out "$RUN_DIR/calibration/main.jsonl"
python3 tools/autoquant/quant/prepare.py --mix "$RUN_DIR/calibration/mix.yaml" \
  --out "$RUN_DIR/calibration/ptq_data.jsonl"
```

- **Multimodal checks**: pass local images via `--images-root`, never split image spans, distinguish `max_images_per_prompt` from `vision_budget`, and verify `images/` is nonempty with > 0 image rows (use `--mode whole` or higher quota if long text chunks dilute image tokens).
- **Regression -> data gap**: vision drop -> add image-text rows / `--mode whole`; science/math/logic drop -> add reasoning traces from that family; long-context drop -> raise `ctx` and test `chunked` vs `mixed`.
- `ctx` (`dataset.max_seq_length`), `mode` (`chunked`/`whole`/`mixed`), and collector limits (`max_tokens_per_module`, `rows_per_expert`) are search variables; see [references/pipeline.md](references/pipeline.md).

### 3.2 Calibration and quantization

For local 8-GPU runs, use `tp_size: 8` and `distributed_executor_backend: mp` (one job per host; verify free devices via `nvidia-smi`). Omit `--require-images` for text-only runs.

```bash
cfg="$RUN_DIR/configs/$v.yaml"
python3 tools/autoquant/quant/run_ptq.py -c "$cfg" --require-images --dry-run
python3 tools/autoquant/quant/run_ptq.py -c "$cfg" --require-images
```

- **Cache & memory**: `run_ptq.py` keys `SAVE_ROOT/.calibration/<key>` by model, data SHA-256, weighting, and runtime. FP32 H (`n_experts * d^2 * 4` B/layer) sits outside `gpu_memory_utilization`: keep `enable_mtp: false`, set `dataset.num_samples: 0` (or exact row count, <= 1,000 rows), and tune `max_tokens_per_module`/`rows_per_expert`/`row_stride` first.
- **Verify export**: inspect `out/config.json`, `manifest.json` (`group_hits`, `gptq_fallbacks`), embedded drafts, and `out/angelslim/linear_transforms.safetensors` for online transforms.

## 4. QDQ emulation scoring

### 4.1 Validation set

Sample validation trajectories from the datasets protected by offline benchmarks (disjoint from calibration and holdout rows):

```bash
python3 tools/autoquant/judger/build_val_set.py --model "$MODEL" \
  --input code="$CODE_ROWS" --input science="$SCIENCE_ROWS" \
  --per-source 16 --max-tokens 32768 --out "$RUN_DIR/val.jsonl"
```

### 4.2 Scoring commands

```bash
J=tools/autoquant/judger
kernels=()
opts=(--run-dir "$RUN_DIR" --val "$RUN_DIR/val.jsonl" --tp 8 --max-num-seqs 4 --k "$K")
python3 "$J/kl_score.py" ref --model "$MODEL" "${opts[@]}"
python3 "$J/kl_score.py" score --bf16 --model "$MODEL" "${opts[@]}"
python3 "$J/kl_score.py" score --name "$v" --model "$SAVE_ROOT/$v/out" "${opts[@]}" "${kernels[@]}"
python3 "$J/report.py" --kl-dir "$RUN_DIR/kl" --baseline "$anchor" --per-source
```

Keep deterministic flags consistent ([judger/README.md](../../tools/autoquant/judger/README.md#fix-the-reference)), use identical `kernels` for KL and offline benchmarks, and rescore an anchor bit-for-bit after any scoring-parameter change.

### 4.3 Primary metrics and checks

Full definitions and formulas for all 18 fields are in [references/metrics.md](references/metrics.md).
- **Primary metrics (inspect both)**: `fkl` (distribution loss; activation-sensitive) and `ent_w_top1_flip` (entropy-weighted greedy flips; weight-sensitive).
- **Diagnostics**: `jsd`/`rkl` (collapse/divergence), `ref_tail`/`cand_tail` and `fkl_formula_err` (approximation health), `nll_cov` + `coverage` (never rank by raw `nll`).
- **Statistical discipline**: never compare absolute KL across topics; rank by paired per-sample `t` within each topic (`|t| < 2` is a tie); verify directional agreement.
- **Mandatory checks**: (1) BF16 self-check yields exact zero `fkl` and `top1_flip`; (2) calibrate 2-SE resolution on a known pair before ranking subtle changes.

## 5. Experiment naming

### Naming convention (required)

Use one canonical `exp_name` everywhere (`configs/<v>.yaml`, `<v>/state.json`, `kl/kl_<v>.json`, `SAVE_ROOT/<v>/out`, `eval/<v>/metrics.json`, and `expctl.py`):

```text
linear_{format}_{modules}_{algorithm}-moe_{format}_{algorithm}{_moe_options}{-calib_opt}{-kernel_opt}
```

Example: `linear_mxfp8_lg_o_qb_gptq-moe_fp8_block_gptq_alphalist-calib_agq`.

| Segment | Values / rules |
|---|---|
| `linear_{format}` | `linear_mxfp8`, `linear_fp8_block`, `linear_bf16` (omit modules/algo for BF16). |
| `{modules}` | Alphabetical `_`-joined aliases: `kva`, `lg`, `o`, `qa`, `qb`, `sh` (omit `sh` if same as attn; append `l<ids>` for partial layers). |
| `{algorithm}` | `[transform_]rtn` or `[transform_]gptq` (e.g. `ostquant_gptq`, `r1_rot128_gptq`). |
| `moe_{format}` / `{algorithm}` | Routed expert format and quantizer/transform. |
| `{_moe_options}` | `alphalist`, `skip<ids>_<format>`, `ctrl`. |
| `{-calib_opt}` / `{-kernel_opt}` | Optional `calib_agq`, `calib_entropy`, `calib_fisher`, `calib_margin`; `act_pertoken`. Omit defaults. |

## 6. Troubleshooting quick reference

| Symptom | Root cause | Fix |
|---|---|---|
| GPU stays occupied after crash | Orphaned `VLLM::Worker_TP*` process | Confirm ownership via `ps aux`/`nvidia-smi` and stop only your own stalled workers. |
| High `[gptq->rtn]` / `no_hessian` | `calibrate.args.modules` mismatch or rows < `2 * in_features` | Remove manual `modules` override, increase calibration tokens, and recollect H. |
| Group stays silently BF16 | `targets` matched 0 tensors or `smooth` on routed experts | Check `genconfig.py --list`, `run_ptq.py --dry-run`, and `smooth/search.json`. |
| Conflicting quantization metadata | Top-level, group, and `text_config` metadata diverged | Rebuild via `splice.py` or re-export cleanly; verify `out/config.json`. |
| Scoring OOM despite low utilization | Activation peak, not weight footprint | Lower `max_num_batched_tokens`, **not `max_model_len`**; re-verify anchor. |
| `quality.rankable` is false | Sample `ref_tail` or `cand_tail` > `--max-tail` | Increase `--k` and rebuild `ref`, BF16 control, and candidate scores. |

## 7. Offline dataset evaluation and progress tracking

### 7.1 Acceptance criteria

- **Default drop threshold**: Set `allowed_drop: 1` (at most **1 point** drop on a 0–100 scale, i.e. `test >= baseline - 1` for higher-is-better tasks; for lower-is-better tasks, `test <= baseline + allowed_drop`), unless the user provides a different per-task budget in `tasks.yaml`.
- **Retesting allowed**: If a candidate drops more than 1 point on a dataset, allow **1–2 retests** under identical inference settings to rule out evaluation variance. A grader/runner error or `null` score requires a rerun and does not count as a score.
- **Explicit aggregation rule**: Always state how repeated runs are aggregated (e.g. mean vs best of permitted retests) when reporting verdicts, and never mix dataset versions or sample subsets.
- **Optional holdout gate**: Create `RUN_DIR/holdout` before searching if a final holdout is required; evaluate only BF16 and the locked finalist there, and never tune on holdout results ([benchmarks/README.md](../../tools/autoquant/benchmarks/README.md)).

### 7.2 Run offline benchmarks and track progress

Keep `TASKS`, `RUN_DIR`, inference options, and candidate `kernels` identical between BF16 baseline and candidates (use a separate run dir for a validation subset):

```bash
bench=(python3 tools/autoquant/benchmarks/run.py --run-dir "$RUN_DIR" --config "$TASKS" --tp 8 --max-num-seqs 4)
"${bench[@]}" --baseline --model "$MODEL"
"${bench[@]}" --variant "$v" --model "$SAVE_ROOT/$v/out" "${kernels[@]}"
python3 tools/autoquant/track.py --run-dir "$RUN_DIR"
```

**Evaluation order:** (1) Run sensitive validation datasets first. (2) Run the **full** offline suite (all tasks in `TASKS`) only after every validation task meets the <= 1 point budget (§7.1). (3) Allow 1–2 retests on any regressing task; if it still fails, isolate it for KL scoring (§4.1) instead of rerunning blindly.

Record every stage change with `expctl.py` and keep `WORK_DIR/MEMORY.md` updated:

```bash
ctl=(python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR")
"${ctl[@]}" set "$v" --stage pending --config "$RUN_DIR/configs/$v.yaml"
# run_ptq.py records calibrating, quantizing, and quantized.
"${ctl[@]}" set "$v" --stage scoring --ckpt "$SAVE_ROOT/$v/out"
"${ctl[@]}" set "$v" --stage scored --kl "$RUN_DIR/kl/kl_$v.json"
"${ctl[@]}" set "$v" --stage evaluating
"${ctl[@]}" set "$v" --stage done --eval "$RUN_DIR/eval/$v/metrics.json"
"${ctl[@]}" ls --json
```

## 8. Complete command sequence: a few fallback layers

Requires prepared data, BF16 KL control (§4), task baseline (§7.2), and a spec with a supported packed or block FP8 expert group ([AutoQuant README](../../tools/autoquant/README.md#expert-fallback)). Set `anchor`, `err2`, `err3`, `block`, and `ends` to canonical variant names within the §2.2 budget.

```bash
set -euo pipefail
AQ=tools/autoquant
ctl=(python3 "$AQ/expctl.py" --run-dir "$RUN_DIR")
variants=("$anchor" "$err2" "$err3" "$block" "$ends")

# 0) Generate configs and register pending.
python3 "$AQ/quant/genconfig.py" --spec "$RUN_DIR/spec.yaml" --model "$MODEL" \
  --save-root "$SAVE_ROOT" --only "${variants[@]}"
for v in "${variants[@]}"; do
  "${ctl[@]}" set "$v" --stage pending --config "$RUN_DIR/configs/$v.yaml"
done

# 1) Quantize serially.
for v in "${variants[@]}"; do
  python3 "$AQ/quant/run_ptq.py" -c "$RUN_DIR/configs/$v.yaml"
done

# 2) Score serially and record stages.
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

# 3) Summarize paired KL scores.
unset v
python3 "$AQ/judger/report.py" --kl-dir "$RUN_DIR/kl" --baseline "$anchor" --per-source
```

Set `v` to the chosen finalist, run offline benchmarks directly on `SAVE_ROOT/$v/out`, and refresh `track.py` to check pass verdicts (<= 1 point drop, retest allowed):

```bash
"${ctl[@]}" set "$v" --stage evaluating
if "${bench[@]}" --variant "$v" --model "$SAVE_ROOT/$v/out" "${kernels[@]}"; then
  "${ctl[@]}" set "$v" --stage done --eval "$RUN_DIR/eval/$v/metrics.json"
else
  "${ctl[@]}" set "$v" --stage failed --note "Evaluation failed"
  exit 1
fi
python3 "$AQ/track.py" --run-dir "$RUN_DIR"
```

## 9. File map

### Skill references (read on demand)

| File | Contents |
|---|---|
| [references/algorithms.md](references/algorithms.md) | Pipeline A vs B, format constraints, transforms, GPTQ, H weighting, KV search, unimplemented methods |
| [references/pipeline.md](references/pipeline.md) | Local stages, cache keys, YAML schema, `modules` vs `targets`, `prepare.py`, `sens_*.json` |
| [references/metrics.md](references/metrics.md) | All 18 distribution scorer fields (divergence, flips, likelihood), formulas, primary metric interpretation, statistical checks |

### Repository guides and tools

| Path | Purpose |
|---|---|
| [tools/autoquant/README.md](../../tools/autoquant/README.md) | Templates, calibration quotas, runtime options, Qwen/GLM/HY4 guides |
| [tools/autoquant/judger/README.md](../../tools/autoquant/judger/README.md) | Reference setup, determinism, kernel checks, sensitivity reports |
| [tools/autoquant/benchmarks/README.md](../../tools/autoquant/benchmarks/README.md) | Offline task YAML, graders, holdout gate, generation-only mode |
| [tools/autoquant/judger/emulation/README.md](../../tools/autoquant/judger/emulation/README.md) | Expert scales, Linear activation QDQ, projection ablations |
| [expctl.py](../../tools/autoquant/expctl.py), [track.py](../../tools/autoquant/track.py) | Stage journaling and offline verdict tracking |
| [prepare.py](../../tools/autoquant/quant/prepare.py), [genconfig.py](../../tools/autoquant/quant/genconfig.py), [run_ptq.py](../../tools/autoquant/quant/run_ptq.py), [splice.py](../../tools/autoquant/quant/splice.py) | Calibration data preparation, config generation, PTQ export, layer splicing |
| [build_val_set.py](../../tools/autoquant/judger/build_val_set.py), [kl_score.py](../../tools/autoquant/judger/kl_score.py), [score.sh](../../tools/autoquant/judger/score.sh), [report.py](../../tools/autoquant/judger/report.py) | Validation set creation, multi-metric QDQ scoring, paired reporting |
| [benchmarks/run.py](../../tools/autoquant/benchmarks/run.py) | Offline baseline and candidate evaluation runner |
