# AutoQuant downstream comparisons

[run.py](run.py) measures one checkpoint per call. Use the same `tasks.yaml`, decoding
settings and data for the BF16 baseline and each shortlisted candidate. This is separate
from [KL validation](../judger/README.md).

The [evaluation package](../../../evaluation/local_lmeval.py) owns task loading, grading
and per-subject or length-bucket scores. AutoQuant selects the runtime, records the paired
protocol and applies [drop budgets](../track.py) when tracking candidates.

## Dataset inventory

- [Dataset inventory](../../../dataset/README.md#evaluation-datasets) and
  [source revisions and licenses](../../../dataset/README.md#sources-and-licenses).
- Long-context data preparation: [AA-LCR](../../../dataset/README.md#aa-lcr)
  and [MRCR](../../../dataset/README.md#mrcr).
- [Benchmark evaluation](../../../evaluation/README.md): graders, optional
  dependencies and answer generation for AA-LCR and CritPt.
- [Choosing tasks](../../../evaluation/README.md#choosing-non-agent-tasks-for-quantization): match tasks to the workload and keep final tests separate.

ARC-Easy, GSM8K, MMLU, HellaSwag and other cached lm-eval tasks may also be used with
the pinned harness's actual leaf task and metric key. For custom MATH-500, AIME, BBEH
or multilingual MMMLU protocols, supply an explicit conversion and matching grader or keep
the scores external. There is no implicit downloader or official scorer for these suites.
Record the release, license, split, sample count, prompt and decoding policy, and each
drop budget **before** tuning. A required generation-only task stays pending until separately
graded; the local tracker cannot certify that external requirement.

Use independent development rows for iteration even if the same dataset has a
published test split. Compare BF16 and the candidate on the same selected IDs, not
different shards. Keep intermediate experiments on a separate run path if they use
only a subset of the agreed tasks. A passing subset does not certify omitted tasks.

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

`data_path` is relative to the YAML and selects a local `prompt` / `answer` JSONL.
See [local scoring](../../../evaluation/README.md#local-scoring) for `grader`,
`until`, `max_gen_toks` and compatible metric keys. Never supply test rows as few-shot
demonstrations. Use individual named tasks, not aggregate groups. Missing or unavailable
scores are not zeros. `run.py` rejects generation-only rows, legacy placeholder answers
and drop budgets on diagnostic puzzle move-list comparisons.

```bash
AQ=tools/autoquant
DATA="$PWD/local-data"
MODEL="$DATA/bf16"
RUN_DIR="$PWD/runs/demo"
SAVE_ROOT="$RUN_DIR/checkpoints"
v=anchor
kernels=()  # Use the same candidate-only flags as in the KL run.
bench=(python3 "$AQ/benchmarks/run.py" --run-dir "$RUN_DIR" --config "$DATA/tasks.yaml" --tp 1)
"${bench[@]}" --baseline --model "$MODEL"
# Run downstream tasks for a shortlisted candidate after the separate KL comparison.
"${bench[@]}" --variant "$v" --model "$SAVE_ROOT/$v/out" "${kernels[@]}"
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
  The tracker checks those against the local KL control. Standalone results can show
  a passing score, but selection requires a matching PTQ manifest and a `done` record.
  `--baseline-json` selects an existing compatible baseline.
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
To require an additional test set, create `"$RUN_DIR/holdout"` **before** the search.
Select one finalist using validation only and record the decision. Then run:

```bash
v=anchor  # replace with the locked selection
final=(python3 "$AQ/benchmarks/run.py" --run-dir "$RUN_DIR/holdout" \
       --config "$DATA/holdout_tasks.yaml" --tp 1)
"${final[@]}" --baseline --model "$MODEL"
"${final[@]}" --variant "$v" --model "$RUN_DIR/checkpoints/$v/out" "${kernels[@]}"
python3 "$AQ/track.py" --run-dir "$RUN_DIR"
```

Adapt `kernels` and all inference settings to match the validation run. Once the `holdout/`
directory exists, only a candidate with complete passing results on **both** sets can be
eligible or receive a card. An identical sample-set fingerprint is rejected. Ensure the
splits are disjoint at data preparation time; aggregate hashes cannot detect partial overlap.
Do not tune further on the holdout, even if the selected model fails.

## Generation only

For native vLLM use [generate_answers.py](../../../evaluation/generate_answers.py) directly.
When an AA-LCR or CritPt run needs the same text-mode options or QDQ as the KL run,
replace `python3 evaluation/generate_answers.py` with
`python3 tools/autoquant/benchmarks/run.py generate`. Keep the same generation arguments.
Using the variables from [Task configuration](#task-configuration) and a prepared CritPt pack:

```bash
PACK="$RUN_DIR/inputs/critpt"
gen=(python3 tools/autoquant/benchmarks/run.py generate --model "$SAVE_ROOT/$v/out" \
     --prompts "$PACK/prompts.jsonl" --max-model-len 32768 --max-gen-toks 8192 \
     "${kernels[@]}")
"${gen[@]}" --preflight
"${gen[@]}" --output "$PACK/$v.jsonl"
```

This writes responses and a manifest with the observed per-rank kernel profiles.
It does not grade responses, change the candidate's stage or write `metrics.json`.
Use a new output filename for every comparison.

## Public holdout adapters

Prepare the files once with the [dataset scripts](../../../evaluation/README.md#prepare-local-tasks)
or the [combined CLI](../../../evaluation/prepare_eval_data.py). Do not count the bundled
ARC-Challenge or MMLU-Pro validation rows as independent test results.
The combined CLI's `example-yaml` command includes Apex and board replay. The following examples show
how to compare already rendered tasks in separate groups. They do not replace a complete
holdout run. Keep model-specific text-mode options and context limits identical within
each pair and omit `--apply-chat-template`.

For ARC-Challenge and MMLU-Pro, save `choices.yaml` beside the prepared files:

```yaml
tasks:
  arc_c_letter: {data_path: arc.jsonl, grader: choice_letter, max_gen_toks: 1}
  mmlu_pro_letter: {data_path: mmlu.jsonl, grader: choice_letter, max_gen_toks: 1}
```

```bash
HOLD="$RUN_DIR/inputs"
choices=(python3 "$AQ/benchmarks/run.py" --config "$HOLD/choices.yaml" \
         --run-dir "$RUN_DIR/choices" --max-model-len 2048 --batch-size 1)
"${choices[@]}" --baseline --model "$MODEL"
"${choices[@]}" --variant "$v" --model "$RUN_DIR/checkpoints/$v/out" "${kernels[@]}"
```

For [prepared MRCR](../../../dataset/README.md#mrcr), save `mrcr.yaml` next to
`mrcr.jsonl`, using the same generation allowance and context as in preparation:

```yaml
tasks:
  mrcr:
    data_path: mrcr.jsonl
    grader: mrcr
    metric: mrcr,none
    max_gen_toks: 4096
    allowed_drop: null
```

```bash
long=(python3 "$AQ/benchmarks/run.py" --config "$HOLD/mrcr.yaml" \
      --run-dir "$RUN_DIR/mrcr" --max-model-len 32768 --max-num-seqs 1 --batch-size 1)
"${long[@]}" --baseline --model "$MODEL"
"${long[@]}" --variant "$v" --model "$RUN_DIR/checkpoints/$v/out" "${kernels[@]}"
```

`buckets` in `metrics.json` breaks down one-letter scores by subject and MRCR scores
by tokenizer convention, needle count and length. These examples have no budget;
record an explicit `allowed_drop` before using a task as a gate.
