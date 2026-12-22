# Downstream evaluation

Use the same `tasks.yaml`, decoding settings and data for the BF16 baseline and each
shortlisted candidate. This is separate from [KL validation](../judger/README.md).
See [how public quantized model cards choose tasks](SUITES.md) for examples.

## Dataset inventory

The following adapters operate on **user-provided** data. The names in backticks are
subcommands of [adapters/prepare.py](adapters/prepare.py), not lm-eval task names.
For source examples packaged with AngelSlim, see the [repository inventory](../../../dataset/README.md).

- [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) (`arc-challenge`) and
  [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) (`mmlu-pro`):
  `choice_letter`, greedy one-token exact accuracy, no extra chat template.
- [MathArena Apex 2025](https://huggingface.co/datasets/MathArena/apex_2025) (`apex`):
  12 problems, `math_boxed`, limited local arithmetic equivalence, **CC BY-NC-SA 4.0**.
- [Pencil Puzzle Bench](https://huggingface.co/datasets/bluecoconut/pencil-puzzle-bench)
  (`pencil --board`): `golden_30` or `golden_300`; `pencil_board` verifies the final state
  using ppbench and Node.js. Plain move-list equality is diagnostic only.
- [OpenAI MRCR](https://huggingface.co/datasets/openai/mrcr) (`mrcr`): 2/4/8 needles;
  strict prefix then similarity. Keep length bins and tokenizer conventions separate.
- [AA-LCR](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR) (`aa-lcr`):
  documents plus questions; [generate.py](generate.py) produces answers for separate judging.
- [CritPt](https://huggingface.co/datasets/CritPt-Benchmark/CritPt) (`critpt`, `critpt-pack`):
  generate and package responses only. No execution, submission or local accuracy.

ARC-Easy, GSM8K, MMLU, HellaSwag and other cached lm-eval tasks may also be used with
the pinned harness's actual leaf task and metric key. For custom MATH-500, AIME, BBEH
or multilingual protocols, supply an explicit conversion and matching grader or keep
the scores external. There is no implicit downloader or official scorer for these suites.
Record the release, license, split, sample count, prompt and decoding policy, and each
drop budget **before** tuning. A required generation-only task stays pending until separately
graded; the local tracker cannot certify that external requirement.

## Task configuration

```yaml
tasks:
  local_qa:
    data_path: held_out.jsonl
    max_gen_toks: 64
    metric: exact_match,none
    scale: 100
    allowed_drop: null
  # For a pre-cached lm-eval leaf task, omit data_path and specify its exact metric key.
  # hellaswag:
  #   metric: acc_norm,none
  #   scale: 100
  #   allowed_drop: null
```

`data_path` is relative to the YAML. Each line is a JSON object with non-empty string
fields `prompt` and `answer`. The local adapter uses greedy generation. Exact match
ignores leading/trailing whitespace only. Optional local fields:

- `grader`: `exact_match` (default), `choice_letter`, `math_boxed` and `json_equal` use `exact_match,none`.
  `pencil_board` uses `pencil_board,none`; `mrcr` uses `mrcr,none`.
- `until`: stop strings, default `["\n"]` for `exact_match`, `[]` otherwise.
  MRCR and `choice_letter` do not allow extra stop strings.
- `max_gen_toks`: positive integer, default 64 (always 1 for `choice_letter`).
  Set this explicitly for long answers.

`math_boxed` extracts the last `\boxed{...}` / `\fbox{...}` or a bare expression. A
bounded arithmetic parser supports numbers, fractions, π, simple roots and small powers;
SymPy compares the resulting values. Unsupported references abort before inference,
unsupported predictions score zero. This local diagnostic is not the MathArena grader.
`json_equal` compares raw or fenced JSON values, not the semantics of a puzzle solution.
A local test file cannot supply few-shot demonstrations. Named tasks use lm-eval's own
grading and splits. Use individual task names, not aggregate groups. Missing or
unavailable scores are not zeros.

```bash
AQ=tools/autoquant
RUN_DIR="$PWD/runs/demo"
bench=(python3 "$AQ/benchmarks/run.py" --run-dir "$RUN_DIR" --config /data/tasks.yaml --tp 1)
"${bench[@]}" --baseline --model /path/to/bf16
# After export, BF16 control and candidate KL scoring:
"${bench[@]}" --variant anchor --model "$RUN_DIR/checkpoints/anchor/out"
python3 "$AQ/track.py" --run-dir "$RUN_DIR"
```

Run from the repository root. See [the stage commands](../README.md) when using `expctl`.
The default backend is `vllm`; `--backend hf` is available for models Transformers supports.
HF-only scores are useful in isolation but cannot establish the vLLM KL execution contract.
For joint eligibility run BF16 and candidates with vLLM, using the same candidate kernel
options as in [KL scoring](../judger/README.md). The tracker compares observed kernels,
activation scale policy and numerical settings on every rank, not just CLI arguments.
HF Hub and Datasets are offline by default. `--allow-downloads` permits the environment's
normal caching policy for a named task, without overriding explicit offline variables.
No remote judge or automatic approval for executing generated code is used.

- The baseline is `baseline/metrics.json`; results are `eval/<variant>/metrics.json`.
  Summaries record only metrics, settings, identities, counts and sample fingerprints.
  The tracker checks those against the local KL control and, when available, the PTQ
  manifest and stage record. `--baseline-json` selects an existing compatible baseline.
- `score = raw metric × scale`. With a fractional accuracy and `scale: 100`, a budget
  is in percentage points. Use `scale: 1` for metrics already in the desired units.
  Set `allowed_drop` only from an explicit budget. Zero is strict; `null` is unassessed.
  Direction is taken from the task. All required metrics must pass for eligibility.
- `report.md` and `summary.json` distinguish quality failures, incomplete runs and
  incomparable experiments. A change in runtime, data, prompt hashes, task version,
  metric, scale or budget requires a comparable new run. Keep final test data out of
  calibration and search. An eligible checkpoint is not automatically published.

## Optional final holdout

Before tuning, specify the validation and holdout budgets in their respective task files.
Select the model using validation only and record the decision. To require an additional
test set, reserve `RUN_DIR/holdout` for the final BF16 and finalist results. For example:

```bash
v=anchor  # replace with the locked selection
final=(python3 "$AQ/benchmarks/run.py" --run-dir "$RUN_DIR/holdout" \
       --config /data/holdout_tasks.yaml --tp 1)
"${final[@]}" --baseline --model /path/to/bf16
"${final[@]}" --variant "$v" --model "$RUN_DIR/checkpoints/$v/out" "${kernels[@]}"
python3 "$AQ/track.py" --run-dir "$RUN_DIR"
```

Adapt `kernels` and all inference settings to match the validation run. Once the `holdout/`
directory exists, only a candidate with complete passing results on **both** sets can be
eligible or receive a card. An identical sample-set fingerprint is rejected. Ensure the
splits are disjoint at data preparation time; aggregate hashes cannot detect partial overlap.
Do not tune further on the holdout, even if the selected model fails.

## Public holdout adapters

Adapters live under [`adapters/prepare.py`](adapters/prepare.py). They convert **already
local** exports into scored JSONL or generation-only packs. Datasets are not
vendored in this repository. Prepare once under `runs/` or another ignored path, lock the
budget before search, and never retune on the holdout.

```bash
HOLD=/path/to/local/holdouts
MODEL=/path/to/local/checkpoint
PREP=(python3 tools/autoquant/benchmarks/adapters/prepare.py)
GEN=(python3 tools/autoquant/benchmarks/generate.py --model "$MODEL")
"${PREP[@]}" example-yaml --output "$HOLD/tasks.yaml"
```

Use only authorized data. The example is a template, not an automatically selected suite.
Remove unavailable tasks before starting a group. `generate.py` is for **AA-LCR and
CritPt only**. It applies the chat template once and rejects oversized requests. Add
`--preflight` instead of `--output` to check token counts without loading weights.
Generation saves a new JSONL and a `.manifest.json` with settings and input hashes;
`finish_reason: length` is a capped output. Neither this manifest nor any external
judge result enters `track.py`. Do not feed `gold.jsonl` or templates to the model
as answers. `run.py` rejects generation-only rows and legacy placeholder answers.

### ARC-Challenge and MMLU-Pro: one-letter protocol

Prepare the original [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc)
and [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) test exports locally.
The adapter preserves the original option order and variable option count. Numeric
ARC labels map to letters by position; MMLU-Pro's `answer_index` must agree with
`answer`. Do not mix these test examples into calibration, KL or recipe selection.

```bash
"${PREP[@]}" arc-challenge --input /data/ARC-Challenge/test*.parquet \
  --hf "$MODEL" --no-thinking --output "$HOLD/arc.jsonl"
"${PREP[@]}" mmlu-pro --input /data/mmlu/data/test*.parquet \
  --hf "$MODEL" --no-thinking --output "$HOLD/mmlu.jsonl"
```

Save `choices.yaml` in `$HOLD`:

```yaml
tasks:
  arc_c_letter: {data_path: arc.jsonl, grader: choice_letter, max_gen_toks: 1}
  mmlu_pro_letter: {data_path: mmlu.jsonl, grader: choice_letter, max_gen_toks: 1}
```

```bash
choices=(python3 tools/autoquant/benchmarks/run.py --config "$HOLD/choices.yaml" \
         --run-dir "$RUN_DIR/choices" --max-model-len 2048 --batch-size 1)
"${choices[@]}" --baseline --model "$MODEL"
"${choices[@]}" --variant "$v" --model "$SAVE_ROOT/$v/out" "${kernels[@]}"
```

The renderer uses one user turn, an answer prefix (`The correct answer is (`) and
one unconstrained greedy token. Invalid letters count as incorrect. `--no-thinking`
requests `reasoning_effort="no_think"` for `HYV4VLForConditionalGeneration` and
`enable_thinking=False` otherwise. Verify that the template implements the option.
For [HY V4 VL text mode](../README.md#hy-v4-vl-text-only), include the same
`"${hy[@]}"` options in both runs, replacing `--max-model-len 2048`. Do not add
`--apply-chat-template` at inference. The vLLM runner checks the prepared token
hashes, single-token letters and available context; choose a larger context if
the checkpoint template needs it. Subject breakdowns are saved under `buckets`.
This is a paired, zero-shot comparison, **not** the standard few-shot or CoT leaderboard.

### MathArena Apex 2025

- Source: [`MathArena/apex_2025`](https://huggingface.co/datasets/MathArena/apex_2025)
  (12 final-answer problems). License **CC BY-NC-SA 4.0** — non-commercial; do not commit
  the converted JSONL into the open repo.
- Grader: `math_boxed` (local SymPy). For leaderboard-identical parsing, use the upstream
  [MathArena](https://github.com/eth-sri/matharena) tooling separately and keep AutoQuant
  off that path.

```bash
"${PREP[@]}" apex --input /data/apex_2025.jsonl --output "$HOLD/apex_2025.jsonl"
# or, when explicitly allowed:
# "${PREP[@]}" apex --allow-downloads --output "$HOLD/apex_2025.jsonl"
```

### Pencil Puzzle Bench

- Source: [`bluecoconut/pencil-puzzle-bench`](https://huggingface.co/datasets/bluecoconut/pencil-puzzle-bench)
  (`golden_30.jsonl` / `golden_300.jsonl`). License **MIT**.
- `--board` uses the upstream [`ppbench`](https://github.com/approximatelabs/pencil-puzzle-bench)
  puzzle engine: render rules and a board without reading the solution, replay one JSON
  list of play actions in a fresh puzzle and check the final board. Alternative valid
  solutions can score. Invalid action formats score zero. This is a local **single-turn**
  text protocol, not an agent benchmark or a reproduction of every upstream prompt.
- Install optional `ppbench==0.1.0` and Node.js (tested with 24). Ensure Node is on
  `PATH`, with the bundled pzpr.js available offline. Use a separate environment or
  dependency directory for this task. The board-only imports require `javascript`
  and `gymnasium`; the agent clients declared by the full package are not used.

```bash
export npm_config_offline=true
"${PREP[@]}" pencil --input /data/golden_30.jsonl --board --output "$HOLD/pencil_golden_30.jsonl"
```

Set `grader: pencil_board`. Without `--board`, the legacy `json_equal` mode compares a
specific move list for diagnostics only. It cannot be assigned an `allowed_drop` budget.

### CritPt

- Source: [`CritPt-Benchmark/CritPt`](https://huggingface.co/datasets/CritPt-Benchmark/CritPt).
- Test-only physics problems. AutoQuant does **not** execute generated code, call an API
  or assign local correctness. Review the output format before any separate use of the
  [official evaluation pipeline](https://github.com/CritPt-Benchmark/CritPt_Eval).

```bash
"${PREP[@]}" critpt --input /data/critpt.parquet --output "$HOLD/critpt"
"${GEN[@]}" --prompts "$HOLD/critpt/prompts.jsonl" --max-model-len 32768 \
  --max-gen-toks 8192 --output "$HOLD/critpt/generations.jsonl"
"${PREP[@]}" critpt-pack \
  --templates "$HOLD/critpt/templates.json" \
  --generations "$HOLD/critpt/generations.jsonl" \
  --output "$HOLD/critpt/batch_submission.json" \
  --model my-local-checkpoint
```

Each `generations.jsonl` line needs `problem_id` and `generated_code` (or `completion`).
The packer rejects unknown/duplicate IDs, incomplete batches, non-stop finish reasons and
mixed model IDs. It does not verify Python syntax or correctness.

### AA-LCR and MRCR

Use the [long-context guide](adapters/LONG_CONTEXT.md) for the input layout, dataset
revisions, template, source of the length bins and anti-truncation checks. AA-LCR needs
external equality judging. MRCR is scored locally with a strict prefix gate followed by
`SequenceMatcher.ratio()`. For a prepared MRCR file:

```yaml
tasks:
  mrcr_2needle:
    data_path: mrcr.jsonl
    grader: mrcr
    metric: mrcr,none
    max_gen_toks: 4096
    allowed_drop: null
```

Use a **separate** group and the same model settings for both measurements. Do not
add `--apply-chat-template`; the conversation has already been rendered. `buckets`
in `metrics.json` breaks down the scores by tokenizer, needle count and length.

```bash
long=(python3 tools/autoquant/benchmarks/run.py --config "$HOLD/mrcr.yaml" \
      --run-dir "$RUN_DIR/mrcr" --max-model-len 40960 --max-num-seqs 1 --batch-size 1)
"${long[@]}" --baseline --model "$MODEL"
"${long[@]}" --variant "$v" --model "$SAVE_ROOT/$v/out" "${kernels[@]}"
```
