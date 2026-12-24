# Local validation and candidate comparison

Run from the AngelSlim root. See the [full workflow](../README.md) for PTQ and stage
recording, and [benchmark evaluation](../benchmarks/README.md) for the downstream gate.
These commands do not change `state.json` or the handover journal.

## Fix the reference

Use independent **text-only validation** data, not calibration examples or held-out test
questions. JSONL rows contain `text`, `messages` or a list of `input_ids` (at least two).
Use the BF16 tokenizer for text/chat. `source` and `id` default to file stem and line number.
`NAME=FILE` overrides `source`; `(source, id)` must be unique. To bound a large input, set
`--per-source N` for deterministic reservoir sampling before tokenization.

```bash
J=tools/autoquant/judger
RUN_DIR="$PWD/runs/demo"
MODEL=/path/to/bf16
python3 "$J/build_val_set.py" --model "$MODEL" --seed 0 --max-tokens 4095 \
  --input math=/data/validation_math.jsonl --input reasoning=/data/validation_reasoning.jsonl \
  --out "$RUN_DIR/val.jsonl"
opts=(--run-dir "$RUN_DIR" --val "$RUN_DIR/val.jsonl" --k 128 --max-model-len 4096 --tp 1)
python3 "$J/kl_score.py" ref --model "$MODEL" "${opts[@]}"
python3 "$J/kl_score.py" score --model "$MODEL" --bf16 "${opts[@]}"
```

Set `--tp`, `--block-size` and memory limits to fit the model and the assigned devices.
Reserve one output token beyond the longest prompt. The engine runs eager, without prefix
caching. The reference is written one example at a time to `baseline/ref/ref.npz`. A second
BF16 pass must yield exactly zero forward KL and top-1 flips for every sample before a
candidate can use the cache. Rebuilding the cache invalidates the previous control.
Changing validation tokens/order, top-k, `--max-tail`, the tie rule, engine version or
inference options requires a new reference and control. Set supported runtime flags
consistently **before** starting each process. The upstream 0.24.0 and 0.35.0 wheels
tested here expose `VLLM_BATCH_INVARIANT`, not `VLLM_BITWISE`. An explicit
`VLLM_USE_V2_MODEL_RUNNER` or `VLLM_ENABLE_V1_MULTIPROCESSING` override is also
fingerprinted; only use it on releases that support it. `--no-async-scheduling`
can be used with the latter set to `0` to test synchronous enqueueing. Use a new
run directory for a changed protocol. References created before the execution
probe and content fingerprints were introduced must be rebuilt.
These variables are recorded, not a guarantee of bit-exact quantized inference. For close
calls, repeat a fixed checkpoint on the same validation prompts in a separate `--out`
directory and report the spread. Never pick the best repeat or tune on the holdout.

With upstream 0.24.0, Qwen3 Dense BF16 repeats sometimes disagreed at four
concurrent prompts, even with `VLLM_BATCH_INVARIANT=1`. `--max-num-seqs 1` with
`--batch-size 1` for the downstream runner and the same invariant flag passed both
independent controls (48 prompts each for 0.6B and 8B). This is a starting configuration,
not a tolerance: a single nonzero example still invalidates the control. On newer
releases this flag may also change the quantized kernel.

Model IDs bind the resolved local path, config and content of tokenizer sidecars. The
weight set is SHA-256 hashed when at most 2 GiB in total. Larger checkpoints use shard
names, sizes and modification times to bound I/O. Keep the model directories immutable;
this cache key is not an integrity proof for large checkpoints.

## HY V4 VL BF16 and quantized passes

Start with the [text-only setup](../README.md#hy-v4-vl-text-only), including `hy`
and `kernels`. Use independent, disjoint validation and evaluation files. A prepared
one-letter benchmark already includes the model's chat template.

```bash
J="$AQ/judger"
python3 "$J/build_val_set.py" --model "$MODEL" --input /data/validation.jsonl \
  --max-tokens 2047 --out "$RUN_DIR/val.jsonl"
opts=("${hy[@]}" --run-dir "$RUN_DIR" --val "$RUN_DIR/val.jsonl" --k 4096)
bench=(python3 "$AQ/benchmarks/run.py" --run-dir "$RUN_DIR" --config /data/choices.yaml \
       --batch-size 1 "${hy[@]}")
python3 "$J/kl_score.py" ref --model "$MODEL" "${opts[@]}"
python3 "$J/kl_score.py" score --bf16 --model "$MODEL" "${opts[@]}"
"${bench[@]}" --baseline --model "$MODEL"
python3 "$AQ/quant/run_ptq.py" -c "$RUN_DIR/configs/grid.yaml"
candidate="$RUN_DIR/checkpoints/grid/out"
python3 "$J/kl_score.py" score --name grid --model "$candidate" "${opts[@]}" "${kernels[@]}"
"${bench[@]}" --variant grid --model "$candidate" "${kernels[@]}"
```

Each CLI starts a fresh process. Stop if the BF16 repeat fails, the loaded kernels
are wrong or tail mass is too large. The top-k above is an example, not a guarantee.
The common `--bf16-expert-offload-gb` argument is a **per-GPU** host-memory budget.
Only the unquantized engine receives `cpu_offload_gb`, restricted to the routed
experts' `w13_weight` and `w2_weight`; packed candidates stay on device. The BF16
kernel policy is recorded separately as `protocol.bf16_options` on both passes.

The text path disables asynchronous scheduling and uses the built-in VL model
without the visual tower. Leave `VLLM_BATCH_INVARIANT` unset for sparse MLA.
Inspect `execution.workers[*].hy4_text` for the number of attention sinks and MoE
layers. If learned sinks are configured, all layers must have live FP32 sinks and
the prefill path must apply them. Check `swiglu_limit` against the model configuration.
This verifies execution, not equivalence to an HF model.

## Score a candidate

```bash
python3 "$J/kl_score.py" score --name anchor \
  --model "$RUN_DIR/checkpoints/anchor/out" "${opts[@]}"
python3 "$J/report.py" --kl-dir "$RUN_DIR/kl" --baseline anchor --per-source \
  --out "$RUN_DIR/kl/comparison.md" --json-out "$RUN_DIR/kl/comparison.json"
```

Alternatively, after the control, run a local queue:

```bash
RUN_DIR="$RUN_DIR" bash "$J/score.sh" anchor linear_rtn -- --k 128 --max-model-len 4096 --tp 1
```

Set `VARIANT_ROOT` or `VAL` to override the checkpoint root or validation file.
`OUT` selects a separate score directory; `KL_BACKEND` selects the MoE backend.
The queue defaults to `SKIP_DONE=1` (`kl_score.py score --skip-done`). It still
checks the current reference and BF16 control. An existing result must match
the scoring revision, checkpoint, reference, kernels, probe, sample IDs, positions,
worker evidence and recomputed summaries. A mismatch stops the queue. Use a fresh
directory for a new protocol, or `SKIP_DONE=0` for a deliberate repeat in a **new**
directory. Never skip `ref` or the independent BF16 self-control on this basis.

Each ordinary run produces `kl/kl_<variant>.json`. `--baseline` here means a **quantized ablation anchor**,
not the BF16 task scores. The report pairs both metrics by `(source, id)` and rejects
different reference IDs, settings, kernels or sample sets. `frontier` marks the non-dominated
points using the two means; inspect the paired deltas and uncertainty before choosing.
Within the returned tokens, ties use ascending token ID (also at the top-k cutoff).
`ref_tail` and `cand_tail` are mean missing probability masses per sample. If **any**
sample on either side exceeds `--max-tail` (default `0.10`), its run is diagnostic only:
no frontier, paired deltas, layer selection or promotion. The cutoff is a conservative
guard, not an accuracy guarantee. Increase `--k` and rebuild the reference and all scores
instead of relaxing the threshold after inspecting results. See [Reading the scores](#reading-the-scores).

`report.py --layers-of "$RUN_DIR/configs" --group "$group"` additionally resolves
the selected trunk layers using the generated YAML, local weight index and the real
export router. Keep the original model and generated YAMLs available for this option.
In JSON, each `paired_*` entry includes `n`, `improved` and `worsened` in addition to
the signed delta and t statistic. Ties count toward `n` only.

### Sensitivity reports

Add `--sensitivity-dir` to [report.py](report.py) to export sensitivity tables from the
same paired comparison. `--baseline` accepts a variant name or an external `kl_*.json`.
The anchor and BF16 control do not appear as sensitivity candidates.

```bash
python3 "$J/report.py" --kl-dir "$RUN_DIR/kl" --baseline anchor --per-source \
  --layers-of "$RUN_DIR/configs" --group "$group" \
  --out "$RUN_DIR/kl/comparison.md" --json-out "$RUN_DIR/kl/pairs.json" \
  --sensitivity-dir "$RUN_DIR/sensitivity"
```

- `sens_per_layer.json` accepts `anchor_skip_l<N>` and legacy `spl2_l<N>` names.
  `sens_variants.json` retains the other controls. Each table belongs to one source.
- `sens_block4.json` is the compatible block-report filename, not a fixed block size.
  With `--layers-of`, supply YAMLs for the anchor and all candidates. The file reports
  the symmetric difference between the anchor's routed layer
  set and each candidate's in the chosen group, including scattered selections.
  Without YAMLs, `skip<first>_<last>` and `block<first>_<last>` are labels only.
  No layer count, topic, checkpoint name or empirical score is hard-coded.
- Use `--ablation` instead of `--layers-of` for an isolated runtime contrast:
  `sens_linear_ablation.json` or `sens_moe_ablation.json` is diagnostic only.
  All arms must share the same weights and vary exactly one rounding axis.
- To display a previously recorded Linear Markdown table, use
  `report.py --sensitivity-md FILE --sensitivity-dir DIR` in a separate directory.
  Each `###` section has one pipe table with two label columns followed by numbers,
  `delta (t)` cells or `n/a`. The imported file is marked diagnostic, not paired
  evidence. Never substitute it for the measured JSONs.

## Reading the scores

For each input of length `T`, row zero in the compact reference predicts `input_ids[1]`;
all `T-1` targets including the final token count. `samples` records each ID and source;
`mean` and `mean_<source>` give one vote per example. The Markdown and JSON reports
retain the two ranking metrics and expose separate diagnostic columns:

- `fkl`, `rkl`, `jsd` use the normalized union of both top-k sets, not logits
  averaged across positions. `fkl_stable` uses the nonnegative per-entry form
  `p log(p/q) - p + q`. `fkl_formula_err` measures arithmetic disagreement; it does
  not measure top-k bias. Read `ref_tail` and `cand_tail` separately.
- `top1_flip` counts greedy changes. `ent_w_top1_flip` weights them by reference
  entropy, so high-entropy positions contribute more. `ent_ref` reports mean entropy.
- `nll` and `nll_ref` use each side's original log probabilities. Missing targets
  get that side's tail divided by `vocab_size - k`. `target_in_topk` is reference
  coverage. `coverage` is joint coverage. `nll_cov`, `nll_ref_cov` and `dnll`
  (candidate minus reference) use only jointly observed targets. An empty intersection
  gives `null` / `n/a`, not a zero. Check `covered_positions` in the sample and
  `covered_samples` in the summary. Different candidates can cover different targets.
- `ppl`, `ppl_ref`, `ppl_cov` and `ppl_ref_cov` are exponentials of the corresponding
  NLL means, never arithmetic means of per-example perplexities. Overflow is `null`.
  Older files missing these fields cannot supply them without rescoring.

Use [runtime QDQ controls](emulation/README.md) for the expert weight-only control, the two
MXFP8 expert GEMM inputs, latent-linear `w` / `wa`, and individual expert projections.
The queue accepts `@act`, `@re_w` and `@re_wa`. `--ablation` is a separate, same-weight
diagnostic comparison, not a way to combine different inference protocols for selection.

## Kernel semantics

- The default is vLLM's installed `auto` selection. Exporting a format does not establish
  runtime support. Check the exact `architectures` in the HF `config.json` against the
  installed vLLM; do not change model names to force loading. Registry support alone does
  not guarantee that the device, kernels or checkpoint layout work.
- `kernels` stores requests; `execution.workers` describes the loaded methods, kernels,
  effective activation precision and scales, layer counts, layout digest and numerical
  settings on each TP rank. A weight-only kernel and an activation-quantizing kernel
  can read the same weights. The tracker rejects incomplete evidence and mismatches between
  KL and benchmark even if both requested `auto`. `report.py` checks shared quantized
  formats across runs but allows an intentional change in layer coverage.
- WNA16 alone does not specify the weight precision. The worker reads the loaded
  bit width, including `quant_type.size_bits` on older upstream releases, and
  checks the packing factor.
  `DequantizeBatchInvariantMatmul` denotes an unpack followed by a high-precision
  matmul. It is not native Marlin or Machete throughput.
- Use identical candidate flags for KL and benchmark. See
  [packed checkpoints](emulation/README.md#packed-checkpoints)
  for the difference between `--moe-backend emulation` and `emulation_pertoken`,
  when to add `--mxfp8-linear-qdq`, and how to verify the activation scales and
  clamps on each rank. Emulated throughput is not native performance.
- `--trust-remote-code` is off by default. Only enable it for reviewed local code.
  A missing architecture, rejected kernel or failed control is a failed experiment.
- HF offline mode does not prevent FlashInfer from looking up CUDA binaries.
  vLLM 0.35.0 can select CuTe-DSL for **unquantized** experts. Stage compatible binaries
  via the [FlashInfer installation guide](https://docs.flashinfer.ai/installation.html)
  or test `VLLM_BATCH_INVARIANT=1 FLASHINFER_NO_DOWNLOAD=1` in a separate group.
  Look for the actual expert implementation and verify the BF16 control again.
  First-use local JIT may still need a CUDA compiler, Ninja and writable cache space.

For example, the 0.35.0 environment resolved `flashinfer-python==0.7.6.post1`.
For a separate **default** MoE backend check, this command stages its matching binary
package without modifying the venv. Use your own installed version, not an older PyPI
cubin wheel. This optional download is large and requires access to the vendor index.

```bash
FI=$(python3 -c 'from importlib.metadata import version; print(version("flashinfer-python"))')
uv --no-config pip install --python "$LAB/venv/bin/python" --target "$LAB/fi-extra" \
  --default-index https://flashinfer.ai/whl --no-deps --only-binary :all: \
  "flashinfer-cubin==$FI"
export PYTHONPATH="$PWD:$LAB/fi-extra" FLASHINFER_NO_DOWNLOAD=1
unset VLLM_BATCH_INVARIANT
```

Use a fresh group with those settings. Cold compilation on the first request can
exceed the smoke test's 300-second timeout. Warm the intended backend before testing;
don't mix its scores or timing with the Triton group.

## Reproduce the smoke tests

The CPU tests use synthetic distributions, local files and a stubbed evaluator.
`test_gpu.py` has two independent opt-ins. Use a compatible vLLM build and a single
assigned GPU; no public weights or datasets are fetched.

- `AUTOQUANT_GPU_TEST=1` constructs a random tiny Qwen2 MoE, keeps one BF16 expert
  layer, packs the other with and without MXFP8 linears, and runs the real vLLM
  and lm-eval CLIs offline. It checks native and [instrumented generation](../benchmarks/README.md#generation-only)
  and compares GPU QDQ with independent references at zero tolerance.
- `AUTOQUANT_MODEL_GPU_TEST=1` runs the producer CLIs, including calibration and
  export on tiny Qwen and GLM models. Set both flags to run both suites. The
  sparse MLA test clears `VLLM_BATCH_INVARIANT` only for that fixture; production
  CLIs never change it for you. These tests are not evidence of HY4 model quality.

```bash
python3 -m unittest discover -s tests/autoquant -b -v
CUDA_VISIBLE_DEVICES=0 AUTOQUANT_GPU_TEST=1 HF_HUB_OFFLINE=1 \
  VLLM_BATCH_INVARIANT=1 FLASHINFER_NO_DOWNLOAD=1 \
  python3 -m unittest discover -s tests/autoquant -p 'test_gpu.py' -v
```
