# Local AutoQuant

[Chinese guide](README_cn.md) · [Installation](#pure-open-source-install-check) ·
[Quickstart](#quickstart) · [Offline tests](#offline-tests)

Give a shell-capable agent the filled-in [prompt](PROMPT.md) and the
[search skill](../../skills/quant-search/SKILL.md), or run the same CLIs yourself.
The agent proposes variants and interprets evidence. The tools validate, quantize, score and
track them locally. No agent SDK, hosted judge, model registry or remote job scheduler is required.
See [multi-metric distribution scoring and kernel options](judger/README.md) and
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
- **Search:** measure the BF16 task baseline, build the distribution reference and run the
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
Data-free recipes skip calibration. A detected VLM requires a compatible template and local
image processor. All paths produce `<save_root>/<variant>/out`.

The [skill](../../skills/quant-search/SKILL.md) defines the general search workflow, and
each model family uses its own [adapter](quant/adapters/__init__.py) and template.
Do not transfer model-specific layer exclusions or fallback limits across different families.
The [converter](../../angelslim/compressor/quant/ckpt_convert/formats/mxfp4.py) supports
MX exponent search via `alpha_list`; that capability is distinct from the skill's
instruction to leave MX scale search off.

### Model templates and adapters

`quant/adapters/` automatically detects the model family from `config.json` and the
checkpoint weight index, selects a default template under `configs/`, protects
non-trunk modules (such as heads, vision towers, or draft layers where applicable),
and validates format and fallback constraints.

- **Dense and MoE LLMs** (e.g. `configs/qwen3/ptq/mixed/`, `configs/glm4/`,
  `configs/glm5/ptq/mixed/`): inspect matched groups and tensor counts with
  `genconfig.py --list` and `run_ptq.py --dry-run` before running. For mixed recipes,
  keep unrelated groups fixed and change one algorithm or group at a time.
- **VLMs** (e.g. `configs/Hy4/ptq/mixed/`, `configs/Hy4_flash/ptq/mixed/`): keep only
  groups present in the checkpoint index, verify image processor compatibility for
  multimodal calibration, and check runtime kernel support before scoring.
- **Online transforms & custom backends**: if a recipe uses a learned transform whose
  activation sidecar must travel with the weights, or requires a specific backend flag
  (such as `--linear-backend triton`), pass identical runtime options to both KL
  scoring and downstream evaluation.

### Batch and layer scan

Save the spec as `RUN_DIR/spec.yaml` in a fresh group. `base` is shared.
Each `variants` entry overrides it independently. Paths are relative
to the spec; template paths can also be relative to the repository root.
To change Hessian weighting or fit a transform, set `calibrate.args` on that variant.
The sampler and fit settings live under `args.smooth`. Raw BF16 statistics can be
shared, but a fitted plan belongs to one variant. Use `run_ptq.py --dry-run` to
check routing, collection requirements and the cache key before allocating GPUs.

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
start from one packed or block FP8 expert group. Block FP8 to MXFP8 changes scale
granularity, not weight bit width. The same layer budget applies to both routes.
Set `base.fallback_format: mxfp8` and `base.max_fallback_layers` or `base.max_fallback_ratio`.
Select actual layer IDs in `variants.<name>.fallback_layers`.
Define the control and the error-ranked, contiguous and split sets in that spec.
Each shell variable in the example must match a `variants` key.

### Calibration quotas

`quant/prepare.py --mix` reads `src` relative to `mix.yaml`. Each `n` counts prepared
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
before starting: the [calibration quota rule](../../skills/quant-search/SKILL.md#31-calibration-data)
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
- Keep calibration, distribution-scoring validation and downstream evaluation data separate. For the first run use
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
- For any VLM or MoE checkpoint, a registered class alone does not mean a local
  checkpoint's `model_type` is compatible. Never rename the architecture to pass the check.

## Quickstart

Run the following Bash commands from the repository root in the same shell. Replace the input
paths. The example below uses a small dense model template. Set `TP` for inference and, for mixed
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
