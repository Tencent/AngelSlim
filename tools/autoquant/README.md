# Local AutoQuant for Qwen, GLM and HY4

[Chinese guide](README_cn.md) · [Installation](#pure-open-source-install-check) ·
[Qwen3 Dense](#qwen3-dense-example) · [HY V4 text only](#hy-v4-vl-text-only) ·
[Offline tests](#offline-tests)

Give a shell-capable agent the filled-in [prompt](PROMPT.md) and the
[search skill](../../skills/quant-search/SKILL.md), or run the same CLIs yourself.
The agent proposes variants and interprets evidence. The tools validate, quantize, score and
track them locally. No agent SDK, hosted judge, model registry or remote job scheduler is required.
See [KL scoring and kernel options](judger/README.md) and
[downstream task formats](benchmarks/README.md) for the evaluation side.

`quant/` prepares calibration data, checks recipes and exports checkpoints. `judger/`
compares token distributions. [Dataset preparation](../../dataset/README.md) and
[task evaluation](../../evaluation/README.md) are reusable outside AutoQuant;
`benchmarks/` manages experiment runs and comparisons against BF16.
[expctl.py](expctl.py) records progress. [track.py](track.py) independently checks the
artifacts, actual kernels and task budgets. All model families use the same
[calibration CLI](quant/prepare.py) and [quant-search workflow](../../skills/quant-search/SKILL.md).

## Local execution modes

- **Plan:** inspect the model, inputs and resource budget without writing files or starting jobs.
- **Preflight:** prepare approved inputs, generate candidate YAMLs and stop after
  `run_ptq.py --dry-run`. This does not load a model on GPUs.
- **Search:** measure the BF16 task baseline, build the KL reference and run the
  independent BF16 control. Verify the anchor and one controlled change before
  expanding the search. Count failed runs and ablations against the agreed budget.

Stop if a required input is missing or the budget runs out. Report the closest
candidate, measured gaps and untested tasks. Do not publish artifacts automatically.

## Pick the recipe

Start from an AngelSlim PTQ YAML in `configs/`. Copy it to `RUN_DIR/configs/<variant>.yaml`.
Edit **only the copy**: set `model.model_path`, `dataset.data_path` if needed, and
`global.save_path` to `SAVE_ROOT/<variant>`. Adjust resources and the selected groups'
algorithms. Check the copy directly with `quant/run_ptq.py --dry-run -c <copy>`.
The YAML stem, output directory and variant name must agree. No search spec is required.

For a checked copy with paths filled in, use `quant/genconfig.py --template ...` as below.
Omit `--template` to select by `config.json` and actual weight names. `--list` shows matches
without writing. For a batch or layer scan, use a [run-local spec](#batch-and-layer-scan).

`PTQWeightOnly` uses the checkpoint converter. `mixed` supports group overrides, layer
ablations and explicit MoE fallback budgets. `fp8_blockwise` uses its native targets.
`PTQ` templates use the separate Transformers pipeline; compare whole recipes, not mixed groups.
Data-free recipes skip calibration. A detected VLM must have a compatible template; only HY4
image calibration is supported here. All paths produce `<save_root>/<variant>/out`.

The [skill](../../skills/quant-search/SKILL.md) describes the HY4 search policy.
Use the same tools with the appropriate [adapter](quant/adapters/__init__.py) for other
models. Do not transfer HY4 layer exclusions or fallback limits to a different family.
The [converter](../../angelslim/compressor/quant/ckpt_convert/formats/mxfp4.py) supports
MX exponent search via `alpha_list`; that capability is distinct from the skill's
instruction to leave MX scale search off.

### Qwen

- Qwen2/3 Dense defaults to [INT4 GPTQ](../../configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml).
  `dense` covers attention q/k/v/o and MLP gate/up/down, including layer 0.
  GPTQ needs Hessians only. RTN on this group is data-free.
- [Qwen2/3 MoE](../../configs/qwen3/ptq/mixed/) separates `attention` from `routed`.
  To test Linear RTN alone, use `groups: {attention: {algorithm: rtn}}`. The default
  experts still need input peaks with RTN. Scan `group: attention` for depth sensitivity.
- Qwen3.5 defaults to a data-free `int8_channel` template. Check other vision
  architectures for a compatible template and image processor.

### GLM

- Dense text models default to [dynamic FP8](../../configs/glm4/fp8_dynamic/glm4_6-fp8_dynamic.yaml).
  Check fused `gate_up_proj`, the manifest's `fp8_targets` and exported `weight_scale`
  tensors. Runtime fusion changes module counts.
- The [adapter](quant/adapters/base.py) selects a [mixed template](../../configs/glm5/ptq/mixed/)
  for GLM-4 MoE and GLM-5 DSA. It excludes flat draft layers using the checkpoint depth.
  `fp8_dense` covers attention, dense MLP and shared experts. Change only the routed group
  shown by `--list` for an expert comparison. Expert-only recipes have no Linear group to scan.
- If a candidate needs `--linear-backend triton`, use it for both KL and downstream runs.

### HY4 Flash

Use the [Flash template](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml)
and the [precision rules](../../skills/quant-search/SKILL.md#22-generate-variant-yamls).
For a first comparison, keep `moe_fp8` fixed and change only `linear_mxfp8.algorithm`
to `rtn` in the second copy. Keep only the draft groups present in the index.
Use a separate group for [HY V4 VL text only](#hy-v4-vl-text-only).

The equivalent batch spec also defines a Linear control, an output projection
ablation and an expert scale search. Adjust the resource settings to your allocation.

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

Use `--only anchor linear_rtn` for the first pair. `moe_control` disables only the trunk
Linear group. `no_o` requires actual `o_proj` matches. `expert_grid` searches the FP8
expert group only. To see the covered layers in the KL report, pass
`--layers-of "$RUN_DIR/configs" --group linear_mxfp8` to [report.py](judger/report.py).
Use the [skill's naming convention](../../skills/quant-search/SKILL.md#naming-convention-required)
for actual experiments; the short names above label the comparisons.

### Batch and layer scan

Save the spec as `RUN_DIR/spec.yaml` in a fresh group. `base` is shared.
Each `variants` entry overrides it independently. Paths are relative
to the spec; template paths can also be relative to the repository root.

This Qwen3 Dense example requires layers 1 and 3 and `o_proj`. Adjust the layer IDs
and projections to the actual checkpoint.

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

After [preparing calibration data](#1-prepare-a-new-experiment-and-preflight-without-gpus),
use these commands **instead of** the single-template generator:

```bash
gen=(python3 tools/autoquant/quant/genconfig.py --spec "$RUN_DIR/spec.yaml" --model "$MODEL" \
     --save-root "$SAVE_ROOT")
"${gen[@]}" --list
"${gen[@]}" --only anchor anchor_skip_l1 anchor_skip_l3 no_o
# Generate the pair only after testing each layer.
# "${gen[@]}" --only pair
```

Use `linear_scan` for depth, `no_o` for projection type and `pair` for the combined
two-layer exclusion. Do not put `skip_layers` on the scan anchor. To isolate one
projection at specific depths, use a precise `ignore_layers` rule in the full YAML.
`layers` specifies which layers to quantize; it does not scope `skip_modules`.

### Expert fallback

For the [few-layer example](../../skills/quant-search/SKILL.md#8-complete-command-sequence-a-few-fallback-layers),
start from a compatible **packed MoE** template, not the Dense or Flash examples above.
Set `base.fallback_format: mxfp8` and `base.max_fallback_layers` or `base.max_fallback_ratio`.
Select actual layer IDs from one packed group in `variants.<name>.fallback_layers`.
Define the control and the error-ranked, contiguous and split sets in that spec.
Each shell variable in the example must match a `variants` key.

### Calibration quotas

`quant/calib_data.py mix` reads `src` relative to `mix.yaml`. Each `n` counts prepared
rows, not tokens. The example below assumes seven distinct sources in `main.jsonl`
and takes eight rows from each. Adapt the labels and quotas to the inputs.

```yaml
seed: 0
picks:
  - {src: main.jsonl, n: 8, where: {source: code}}
  - {src: main.jsonl, n: 8, where: {source: stem}}
  - {src: main.jsonl, n: 8, where: {source: science}}
  - {src: main.jsonl, n: 8, where: {source: math}}
  - {src: main.jsonl, n: 8, where: {source: logic}}
  - {src: main.jsonl, n: 8, where: {source: qa}}
  - {src: main.jsonl, n: 8, where: {source: vision, images: true}}
```

The mixer samples in declaration order without reusing rows and interleaves the
selected buckets. `n: 0` takes all remaining matches. Check actual source counts
before starting: the [HY4 calibration rule](../../skills/quant-search/SKILL.md#31-calibration-data)
is an instruction to the agent, not a limit enforced by the general-purpose mixer.

## Prerequisites

- Linux, Python 3.10+, the [AngelSlim dependencies](../../requirements/requirements.txt),
  a local BF16 HF checkpoint with tokenizer and safetensors, and sufficient writable disk.
  Use only trusted model directories: the underlying calibration code can load custom model code.
- For vLLM calibration and scoring, check GPU capacity, the exact model architecture,
  required kernel/quantization formats, MoE hooks when applicable and `prompt_logprobs`.
  Export support alone does **not** imply inference support. For images also provide a compatible
  local processor and Pillow. The benchmark runner uses `lm_eval`. SymPy backs the optional
  `math_boxed` grader. Follow the [preparation instructions](../../evaluation/README.md#prepare-local-tasks)
  for the [evaluation datasets](../../dataset/README.md#evaluation-datasets). Apex is local-only,
  and AA-LCR requires separate source documents. Respect the [data licenses](../../dataset/README.md#sources-and-licenses).
- Keep calibration, KL validation and downstream evaluation data separate. For the first run use
  small, disjoint local files. Do not put results or private samples in the source tree outside
  the ignored `runs/` directory.

### Pure open-source install check

From the repository root, use a new directory on a disk with room for packages, model
weights, Hessians and temporary output. `uv` and Python 3.12 are assumed below. A venv
isolates Python packages, **not** the host driver or system libraries. These commands
install from PyPI and run AngelSlim from source. Do not use `--system-site-packages`.

```bash
LAB=/path/to/local/autoquant-024
mkdir -p "$LAB/tmp"
export UV_CACHE_DIR="$LAB/uv" TMPDIR="$LAB/tmp"
uv --no-config venv --no-project --python python3.12 "$LAB/venv"
uv --no-config pip install --python "$LAB/venv/bin/python" --default-index https://pypi.org/simple \
  -r requirements/requirements.txt 'vllm==0.24.0' 'transformers==5.10.2' 'lm_eval==0.4.13'
uv --no-config pip check --python "$LAB/venv/bin/python"
source "$LAB/venv/bin/activate"
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$LAB/hf" XDG_CACHE_HOME="$LAB/cache" TRITON_CACHE_DIR="$LAB/triton"
export VLLM_CACHE_ROOT="$LAB/vllm" TORCHINDUCTOR_CACHE_DIR="$LAB/inductor"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES='' python3 -m unittest discover -s tests/autoquant -p 'test_*.py' -v
CUDA_VISIBLE_DEVICES=0 python3 tools/autoquant/check_runtime.py --cuda \
  --model /path/to/bf16
```

The 0.24.0 environment resolved Torch 2.11.0 (CUDA 13.0), Triton 3.6.0 and
compressed-tensors 0.17.0. To check another release use a **new** `LAB` and clean shell.
For the 0.35.0 comparison replace the two version pins with `vllm==0.35.0` and
`transformers==5.25.1` (Torch 2.14.0, Triton 3.8.0, compressed-tensors 0.20.1).
Keep a separate `uv pip freeze` and results directory per environment. An import or a
version range in the project-wide requirements is not evidence of inference compatibility.

The [preflight](check_runtime.py) prints actual package locations, checks every supplied
`--model` against both the vLLM registry and the config parser, and optionally tests CUDA
and worker imports. Use `--expert-emulation` to check the optional expert worker.
The preflight never loads weights.
Follow with **real** BF16 generation, a fresh independent KL self-check and a complete
candidate reload. See [kernel and determinism notes](judger/README.md).
Obtain public holdouts under their own licenses (Apex is CC BY-NC-SA 4.0).

For the following Qwen and GLM checks, start with TP 1 and one request at a time:

- **0.24.0 Dense:** `export VLLM_BATCH_INVARIANT=1` before starting the whole group. The
  default Qwen3 Dense INT4 path used Machete; GLM-4 Dense dynamic FP8 used CUTLASS.
- **0.35.0:** leave the invariant flag unset for the default Dense kernels. Native HF
  PTQ sets `USE_HUB_KERNELS=0` in its subprocess: Transformers 5.25.1 can otherwise
  request extra Hub kernels even when loading a local checkpoint.
- **GLM sparse MLA:** `unset VLLM_BATCH_INVARIANT` before starting a fresh group.
  Neither tested release offered a compatible sparse backend with this flag enabled.
  Keep the setting consistent across calibration, the reference and candidate evaluation.
- **Qwen3-30B-A3B on either stack:** use a separate group; on 0.35.0,
  `export VLLM_BATCH_INVARIANT=1 FLASHINFER_NO_DOWNLOAD=1` selected Triton BF16 experts
  offline. Set `kernels=(--linear-backend emulation --mxfp8-linear-qdq --moe-backend emulation)`
  for the mixed candidate only. These are **software** emulation paths, not native
  throughput measurements. Exporting a smaller checkpoint does not guarantee a speedup.
  For the alternative default FlashInfer path, provision matching binaries first.
- For HY4, a registered class alone does not mean a local checkpoint's `model_type`
  is compatible. Never rename the architecture to pass the check.

### HY V4 VL text only

This opt-in path uses the built-in `hy_v4_vl` parser on upstream vLLM **0.35.0**;
0.24.0 lacks this architecture. A matching outer/text model-type pair and a
`HYV4VLForConditionalGeneration` config are required. No source file or architecture
is rewritten. The parser check does not establish numerical equivalence. For a new
checkpoint compare real BF16 outputs against its trusted reference first.

Use a fresh group and the matching FlashInfer binaries if required. Provision a GPU
allocation that fits both passes; the example has TP 8. The default BF16 offload
budget is **zero**. Set it on the shared CLI arguments below.
Offloading uses pinned host memory per GPU and can be much slower than resident inference.
Do not multiply the per-GPU budget by TP a second time on the CLI.

```bash
unset VLLM_BATCH_INVARIANT
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
export FLASHINFER_NO_DOWNLOAD=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
AQ=tools/autoquant
MODEL=/path/to/bf16
RUN_DIR=/path/to/new/local-run
SAVE_ROOT="$RUN_DIR/checkpoints"
mkdir -p "$RUN_DIR/configs"
python3 "$AQ/check_runtime.py" --model "$MODEL" --hy4-text-only
python3 "$AQ/quant/genconfig.py" --template configs/Hy4/ptq/mixed/Hy4_autoquant_fp8.yaml \
  --name grid --model "$MODEL" --out-dir "$RUN_DIR/configs" --save-root "$SAVE_ROOT"
# Check compression.quantization.num_workers in the local copy.
python3 "$AQ/quant/run_ptq.py" --dry-run -c "$RUN_DIR/configs/grid.yaml"
hy=(--hy4-text-only --tp 8 --attention-backend FLASHMLA_SPARSE --block-size 64 \
    --max-model-len 2048 --max-num-batched-tokens 1024 --gpu-memory-utilization 0.87 \
    --bf16-expert-offload-gb 0)
kernels=()  # verify the actual linear and expert kernels on the target device
```

Use `"${hy[@]}"` for **all** KL and benchmark passes in steps 2–4 instead of their
example TP/length settings. Add `"${kernels[@]}"` only for the candidate. Use `grid`
as the variant, and `SAVE_ROOT="$RUN_DIR/checkpoints"`. See the
[judger example](judger/README.md#hy-v4-vl-bf16-and-quantized-passes) for the exact commands.
Only BF16 uses expert offload. The example runs RTN in both groups and searches block
scales for FP8 experts. It needs no calibration data. MTP, DFly, vision, layer 0, routers
and the output head stay at source precision. For a GPTQ comparison use a new copy, change
the selected group's `algorithm`, and add `dataset` and `compression.calibrate` as follows
(merge into the existing `compression` mapping; the fragment is not a complete recipe):

```yaml
dataset: {name: VLMRollout, data_path: /path/to/ptq_data.jsonl, max_seq_length: 2048, num_samples: 0}
compression:
  calibrate:
    backend: vllm
    distributed_executor_backend: mp
    tp_size: 8
    max_num_seqs: 2
    args:
      language_model_only: true
      hf_overrides: {model_type: hy_v4_vl}
      cpu_offload_gb: 0
```

Match TP and the per-GPU BF16 offload budget to the reference. AutoQuant restricts offload
to the routed expert matrices. Do not include images or draft groups in a text-only run.

### Qwen3 Dense example

Run the following Bash commands from the repository root in the same shell. Replace the input
paths. This example uses a small Qwen3 Dense model. Set `TP` for inference and, for mixed
templates, `compression.calibrate.tp_size` and `compression.quantization.num_workers`
for your allocation. Only expose the
assigned GPUs via `CUDA_VISIBLE_DEVICES`.

### 1. Prepare a new experiment and preflight without GPUs

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
MODEL=/path/to/local-qwen3-bf16
CALIB=/path/to/calibration.jsonl
VAL_INPUT=/path/to/validation.jsonl
TASKS=/path/to/tasks.yaml
TP=1
RUN_DIR="${LAB:-$PWD}/runs/quant-demo"
SAVE_ROOT="$RUN_DIR/checkpoints"
AQ=tools/autoquant
ctl=(python3 "$AQ/expctl.py" --run-dir "$RUN_DIR")
mkdir -p "$RUN_DIR/calibration"
# If a final holdout is required, reserve it before searching:
# mkdir -p "$RUN_DIR/holdout"
python3 "$AQ/quant/prepare.py" --src "$CALIB" --hf "$MODEL" \
  --out "$RUN_DIR/calibration/ptq_data.jsonl" --mode chunked --ctx 2048
TEMPLATE=configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml
gen=(python3 "$AQ/quant/genconfig.py" --template "$TEMPLATE" --model "$MODEL" \
     --data "$RUN_DIR/calibration/ptq_data.jsonl" --out-dir "$RUN_DIR/configs" \
     --save-root "$SAVE_ROOT" --name anchor)
"${gen[@]}" --list
"${gen[@]}"
python3 "$AQ/quant/run_ptq.py" --dry-run -c "$RUN_DIR/configs/anchor.yaml"
```

The calibration file accepts `{"text":"..."}`, `{"messages":[...]}` or already rendered
`{"input":"...","output":"..."}`. Keep `--ctx` equal to `dataset.max_seq_length`.
`--mode mixed` packs adjacent short text from the same source. Overlong rows in `whole`
or `mixed` require an explicit `--truncate head` or `--truncate keep-tail` to discard
content; `chunked` preserves long text without merging examples. Large windows and
unlimited collection are search options, not defaults. The validation file accepts text,
messages or `input_ids`, with optional `source` and `id`.
See [calibration data and cache reuse](../../skills/quant-search/SKILL.md#3-run-quantization).
The single-file example is a smoke test, not a source mix for a full HY4 search.
For mixed recipes, inspect `inputs.collector`, `collect_hessian` and `collect_moe_stats`.
The cache at `SAVE_ROOT/.calibration/<key>` depends on model identity, data, collector
settings, runtime versions and determinism. Check `inputs.data.sha256` and
`inputs.calibrate` after changes. Reuse only validated results with the same key.
The dry run checks routing and any required input data. It does not run vLLM or prove GPU fit.
For data-free recipes skip `prepare.py` and `--data`. For a native PTQ example, set
`TEMPLATE=configs/qwen3/ptq/int4_gptq/qwen3-0_6b_int4_gptq.yaml` **before**
generating the first YAML. Do not use vLLM calibration options with native HF PTQ.

For a second Qwen3 Dense candidate copy `anchor.yaml` to `dense_rtn.yaml`, update
`global.save_path` to end in `dense_rtn` and set `compression.quantization.config_groups.dense.algorithm`
to `rtn`. Preflight that copy and add `dense_rtn` to the array below. For other models use
the actual group names shown by `--dry-run`.

### 2. Measure BF16 before testing candidates

For example, `tasks.yaml` can point to a local JSONL of `{"prompt":"...","answer":"..."}`.
Paths inside this file are relative to the YAML. Set `allowed_drop` in scaled score units only
when the user has supplied a budget; `null` reports differences without a pass decision.

```yaml
tasks:
  local_qa:
    data_path: held_out.jsonl
    metric: exact_match,none
    scale: 100
    allowed_drop: null
```

```bash
bench=(python3 "$AQ/benchmarks/run.py" --run-dir "$RUN_DIR" --config "$TASKS" --tp "$TP")
"${bench[@]}" --baseline --model "$MODEL"
python3 "$AQ/judger/build_val_set.py" --model "$MODEL" --input "$VAL_INPUT" \
  --out "$RUN_DIR/val.jsonl" --seed 0
kl=(--run-dir "$RUN_DIR" --val "$RUN_DIR/val.jsonl" --tp "$TP" --k 1024)
python3 "$AQ/judger/kl_score.py" ref --model "$MODEL" "${kl[@]}"
python3 "$AQ/judger/kl_score.py" score --bf16 --model "$MODEL" "${kl[@]}"
```

Stop on a failed self-check. Do not mix references or compare different inference settings.
If the baseline almost always emits the same token or is near chance, check the formatting
on **training** examples first. A template change needs a fresh group and BF16 baseline.
If `quality.rankable` is false, the top-k approximation is too uncertain for selection:
increase `--k` and rebuild the reference, control and candidate measurements.

### 3. Export and score one candidate at a time

```bash
variants=(anchor)
# Supply the same kernel overrides when scoring and evaluating candidates.
kernels=()
for v in "${variants[@]}"; do
  python3 "$AQ/quant/run_ptq.py" -c "$RUN_DIR/configs/$v.yaml"
  "${ctl[@]}" set "$v" --stage scoring
  if ! python3 "$AQ/judger/kl_score.py" score --model "$SAVE_ROOT/$v/out" \
        --name "$v" "${kl[@]}" "${kernels[@]}"; then
    "${ctl[@]}" set "$v" --stage failed --note 'KL scoring failed; inspect the engine log'
    exit 1
  fi
  "${ctl[@]}" set "$v" --stage scored --kl "$RUN_DIR/kl/kl_$v.json"
done
python3 "$AQ/judger/report.py" --kl-dir "$RUN_DIR/kl" --baseline anchor --per-source \
  --out "$RUN_DIR/kl/comparison.md"
```

The anchor is a smoke test, not a full search. Use
[layer scans and controlled fallbacks](../../skills/quant-search/SKILL.md#12-layer-sensitivity)
to expand the experiment. Use `--resume` for interrupted runs with unchanged inputs.
Sharded conversion reuses completed shards; native HF PTQ restarts. Use a new variant
for changed inputs or settings. Check `group_hits`, `quantized_tensors`, `fallback_layers`
and `gptq_fallbacks`. Do not raise the fallback limit to mask missing Hessians.

### 4. Evaluate shortlisted variants and report

```bash
v=anchor  # replace with a shortlisted name; repeat for each finalist
"${ctl[@]}" set "$v" --stage evaluating
if ! "${bench[@]}" --variant "$v" --model "$SAVE_ROOT/$v/out" "${kernels[@]}"; then
  "${ctl[@]}" set "$v" --stage failed --note 'Benchmark execution failed'
  exit 1
fi
"${ctl[@]}" set "$v" --stage done --eval "$RUN_DIR/eval/$v/metrics.json"
python3 "$AQ/track.py" --run-dir "$RUN_DIR"
```

Read `report.md` and `summary.json` in `RUN_DIR`. A completed job is not necessarily eligible.
Check `actual_kernels`, not just the requested flags. Plan the next round from the paired
metrics and measured task losses. Record the decision before generating additional variants;
keep the other settings fixed and use fresh names. For a separate final test, lock the
selection and run the [holdout gate](benchmarks/README.md).
`done` records completion. Only a passing result with a matching quantization manifest
can enter `eligible`. `unassessed` means missing results or budget; `incomparable`
means mismatched model, samples or execution settings. If reusing a BF16 task baseline,
give `track.py` and `card` the same `--baseline-json`. The independent KL self-check is still required.
Use the [decision rules](../../skills/quant-search/SKILL.md#71-acceptance-criteria) before recommending
a checkpoint. For a passing finalist, run `"${ctl[@]}" card "$v" --note "$evidence"` with
your measured performance, selection rationale, reproduction steps and limitations. This writes
`<variant>/model_card.md` locally and never publishes anything. Keep `runs/MEMORY.md` and
each `<variant>/{state,manifest}.json` with the run.

## Offline tests

Run the complete CPU suite from the checkout with `pytest` installed. The explicit GPU
tests are opt-in; leave both flags unset for a local review without model downloads.

```bash
unset AUTOQUANT_GPU_TEST AUTOQUANT_MODEL_GPU_TEST
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
  python3 -m pytest -q tests/autoquant tests/test_vllm_calibrate_hooks.py
```

CPU tests use synthetic weights and statistics. The opt-in producer integration tests use
local random models and real GPU calibration through the same CLI (no downloads):

```bash
CUDA_VISIBLE_DEVICES=0 AUTOQUANT_MODEL_GPU_TEST=1 HF_HUB_OFFLINE=1 \
  python3 -m pytest -q tests/autoquant/test_gpu.py
```

These tests establish pipeline compatibility, not model accuracy. The scoring side has its own
[integration test](judger/README.md).
