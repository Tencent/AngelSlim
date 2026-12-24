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

## Pick the recipe

Start from an AngelSlim PTQ YAML in `configs/`. Copy it to `RUN_DIR/configs/<variant>.yaml`.
Edit **only the copy**: set `model.model_path`, `dataset.data_path` if needed, and
`global.save_path` to `SAVE_ROOT/<variant>`. Adjust resources and the selected groups'
algorithms. Check the copy directly with `quant/run_ptq.py --dry-run -c <copy>`.
The YAML stem, output directory and variant name must agree. No search spec is required.

For a checked copy with paths filled in, use `quant/genconfig.py --template ...` as below.
Omit `--template` to select by `config.json` and actual weight names. `--list` shows matches
without writing. For a batch or layer scan, use an optional [run-local spec](README_cn.md).

- [Qwen](../../skills/quant-search/SKILL.md#qwen): Qwen2/3 Dense defaults to
  [INT4 GPTQ](../../configs/qwen3/ptq/mixed/qwen3_int4_gptq.yaml). Qwen2/3 MoE has separate
  attention and routed expert groups. Block zero is eligible.
- [GLM](../../skills/quant-search/SKILL.md#glm): GLM Dense defaults to dynamic
  FP8. GLM-4 MoE and GLM-5 DSA use the mixed template and exclude flat draft layers.
- [HY4](../../skills/quant-search/SKILL.md#hy4-flash): use the
  [Flash template](../../configs/Hy4_flash/ptq/mixed/Hy4_flash_autoquant_fp8.yaml)
  for MXFP8 linears and block FP8 experts. Keep expert coverage fixed when comparing algorithms.
  For the text trunk of **HYV4VLForConditionalGeneration** on upstream vLLM, use the
  [text-only template](../../configs/Hy4/ptq/mixed/Hy4_autoquant_fp8.yaml)
  and [runtime options](#hy-v4-vl-text-only).

`PTQWeightOnly` uses the checkpoint converter. `mixed` supports group overrides, layer
ablations and explicit MoE fallback budgets. `fp8_blockwise` uses its native targets.
`PTQ` templates use the separate Transformers pipeline; compare whole recipes, not mixed groups.
Data-free recipes skip calibration. A detected VLM must have a compatible template; only HY4
image calibration is supported here. All paths produce `<save_root>/<variant>/out`.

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
