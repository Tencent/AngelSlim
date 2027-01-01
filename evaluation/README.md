# Evaluation

- **LongBench**: [lm-eval runner](longbench_lmeval.py), [parallel launcher](run_longbench_lmeval_parallel.sh)
  and [result merger](longbench_lmeval_merge.py).
- **Sparse models**: [benchmark](sparse_benchmark.py) and [launcher](run_sparse_benchmark.sh).
- **Local tasks**: [scoring](#local-scoring) or [answer generation](#answer-generation).
  See the [dataset inventory](../dataset/README.md#evaluation-datasets) and [licenses](../dataset/README.md#sources-and-licenses).

## Prepare local tasks

Run from the repository root. Use the dataset-specific instructions for
[Apex](../dataset/README.md#apex-2025), [AA-LCR](../dataset/README.md#aa-lcr) and
[MRCR](../dataset/README.md#mrcr). For ARC-Challenge and MMLU-Pro, use a local tokenizer
to render the validation questions once:

```bash
MODEL="$PWD/local-data/bf16"
RUN_DIR="$PWD/runs/demo"
python3 evaluation/prepare_eval_data.py arc-challenge \
  --input dataset/arc_challenge/question.jsonl --hf "$MODEL" --no-thinking \
  --output "$RUN_DIR/inputs/arc.jsonl"
python3 evaluation/prepare_eval_data.py mmlu-pro \
  --input dataset/mmlu_pro/question.jsonl --hf "$MODEL" --no-thinking \
  --output "$RUN_DIR/inputs/mmlu.jsonl"
```

For the bundled Pencil boards, use [prepare_pencil.py](../dataset/pencil/prepare_pencil.py):

```bash
python3 dataset/pencil/prepare_pencil.py --input dataset/pencil/question.jsonl \
  --board --output "$RUN_DIR/inputs/pencil_golden_30.jsonl"
```

Score or generate from the **converted** files, not `question.jsonl`.
The [combined CLI](prepare_eval_data.py) also accepts `apex`, `pencil`, `critpt`, `aa-lcr`
and `mrcr` with the same flags as their dataset scripts. Use `example-yaml --output FILE`
for a sample task configuration.

Choose [tasks for the intended workload](#choosing-non-agent-tasks-for-quantization) and record
the release, split, IDs, template, thinking mode, decoding limits and scoring units before comparing models.

- **Scored JSONL** contains `prompt` and `answer`. [local_lmeval.py](local_lmeval.py) validates the task
  YAML, builds lm-eval tasks, runs the harness and summarizes the results by bucket.
  [local_graders.py](local_graders.py) implements local scoring.
- **Generation only** uses a separate `prompts.jsonl` for AA-LCR or CritPt.
  [generate_answers.py](generate_answers.py) writes responses, never a correctness score.
- **AutoQuant comparisons** use [run.py and a task YAML](../tools/autoquant/benchmarks/README.md#task-configuration)
  to record paired results and check per-task drop budgets. A pending external judgment
  is not a local pass.

## Local scoring

Each JSONL row must have non-empty string `prompt` and `answer` fields. An adapter's
`benchmark` marker must match the grader. Generation-only rows, legacy placeholders
and unsupported math references are rejected before inference.

Use `local_lmeval.task_specs(path)` to validate the YAML and input files. `local_spec` sets
the generation and metric defaults. `checked_rows` validates each row and `lm_task`
builds the greedy lm-eval task. Its `for_hash=True` form records the grader instead of
a Python callback. `local_lmeval.extract(raw, specs)` can summarize an existing harness result
with `log_samples=True` without starting an engine or importing the search tools.
It checks sample counts and rendered prompts, then returns scores, hashes and buckets.
No held-out row is a few-shot demonstration. Named lm-eval tasks use the harness's
own splits, filters and grading; choose an individual leaf task and exact metric key.

- `exact_match` strips leading and trailing whitespace only. By default it stops
  at a newline and generates up to 64 tokens.
- `choice_letter` scores one unconstrained greedy token, with invalid letters
  counted as incorrect. ARC-Challenge and MMLU-Pro use this zero-shot protocol;
  it is not candidate likelihood, few-shot or chain-of-thought accuracy.
- `math_boxed` extracts the last `\boxed{...}` or `\fbox{...}`, or a bare expression.
  A bounded arithmetic parser accepts numbers, fractions, π, simple roots and small
  powers. SymPy compares their values. Unsupported predictions score zero. Use the
  upstream [MathArena tools](https://github.com/eth-sri/matharena) separately for
  leaderboard-equivalent parsing.
- `json_equal` compares JSON values, including fenced JSON. Matching one move list
  is diagnostic only; it cannot establish that a puzzle was solved.
- `pencil_board` replays permitted moves on a fresh board. Replay and rendering raw
  puzzles require [ppbench 0.1.0](https://github.com/approximatelabs/pencil-puzzle-bench),
  Node.js and the bundled pzpr.js. Alternative valid solutions can score. Invalid
  actions score zero.
- `mrcr` checks the exact prefix, then scores similarity on the remaining text.
  Report the needle count, length source, bins and sample counts using the
  [MRCR conventions](../dataset/README.md#mrcr).

Use `exact_match,none` for the first four graders, `pencil_board,none` for board
replay and `mrcr,none` for MRCR. Other than `exact_match`, the default stop list
is empty. Set `max_gen_toks` explicitly for long answers.

`choice_letter` and `mrcr` are already chat-formatted. Use vLLM with an explicit
`--max-model-len`, no extra stop strings and no second chat template. The task
checks compare prepared token hashes with the local tokenizer and the live backend,
verify single-token choice letters or MRCR answer lengths, and reject truncation.

## Answer generation

For CritPt, create a new prompt directory with [prepare_critpt.py](../dataset/critpt/prepare_critpt.py),
then generate answers without passing the submission templates to the model:

```bash
MODEL="$PWD/local-data/bf16"
PACK="$PWD/runs/demo/inputs/critpt"
python3 dataset/critpt/prepare_critpt.py --input dataset/critpt/question.jsonl --output "$PACK"
gen=(python3 evaluation/generate_answers.py --model "$MODEL" \
     --prompts "$PACK/prompts.jsonl" --max-model-len 32768 --max-gen-toks 8192)
"${gen[@]}" --preflight
"${gen[@]}" --output "$PACK/generations.jsonl"
```

Use a local Transformers tokenizer and a single benchmark per pack. Never send
`gold.jsonl` or `templates.json` to the model. Preflight applies the chat template
once and checks the rendered input plus the output allowance without loading weights.
It does not certify available device memory. Generation uses vLLM offline and verifies
that both the prompt pack and the actual prompt tokens match preflight.

The command above uses native vLLM without a worker extension. For a
[per-rank kernel profile](../tools/autoquant/judger/execution.py), model-specific text mode, expert emulation
or Linear QDQ, use the [instrumented generation entry](../tools/autoquant/benchmarks/README.md#generation-only)
with the same prompt and output arguments. Both paths use the same prompt checks
and [checkpoint fingerprint](data_utils.py).

Choose a new `.jsonl` output path. Each response records its ID, checkpoint fingerprint,
token counts and finish reason. The adjacent `.manifest.json` includes engine settings,
input hashes and finish counts; `finish_reason: length` means a capped
response. Neither the manifest nor an external grade enters the AutoQuant tracker.

Package complete CritPt responses from one model for the
[official evaluation pipeline](https://github.com/CritPt-Benchmark/CritPt_Eval).
This command does not execute generated code, submit answers or assign scores:

```bash
python3 evaluation/prepare_eval_data.py critpt-pack --templates "$PACK/templates.json" \
  --generations "$PACK/generations.jsonl" --output "$PACK/batch_submission.json" \
  --model my-local-checkpoint
```

For [AA-LCR](../dataset/README.md#aa-lcr), use its `prompts.jsonl` instead and match
responses to `gold.jsonl` by ID for external grading. Set `--max-model-len` to cover
the rendered input and output allowance. Only use `--qwen3-yarn` for a compatible,
unscaled Qwen3 checkpoint that needs the 4× context extension. Keep the same
context settings and thinking mode for all models in a comparison.

## Choosing non-agent tasks for quantization

Choose tasks before tuning. For knowledge use ARC-Challenge or MMLU-Pro; for long context,
use MRCR for retrieval and AA-LCR for multi-document reasoning. Check the
[dataset inventory](../dataset/README.md) for available splits and external grading requirements.
Keep calibration, KL samples, development and final tests disjoint. Compare against a
same-runtime baseline and report each task separately.
