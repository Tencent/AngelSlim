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

Set `VARIANT_ROOT` or `VAL` to override the checkpoint root or validation file. Each run
produces `kl/kl_<variant>.json`. `--baseline` here means a **quantized ablation anchor**,
not the BF16 task scores. The report pairs both metrics by `(source, id)` and rejects
different reference IDs, settings, kernels or sample sets. `frontier` marks the non-dominated
points using the two means; inspect the paired deltas and uncertainty before choosing.
Within the returned tokens, ties use ascending token ID (also at the top-k cutoff).
`ref_tail` and `cand_tail` are mean missing probability masses per sample. If **any**
sample on either side exceeds `--max-tail` (default `0.10`), its run is diagnostic only:
no frontier, paired deltas, layer selection or promotion. The cutoff is a conservative
guard, not an accuracy guarantee. Increase `--k` and rebuild the reference and all scores
instead of relaxing the threshold after inspecting results.
For `<anchor>_skip_l<N>` variants use [gen_sensitivity.py](gen_sensitivity.py).
It writes paired differences by layer and source. See the [metric definitions](../../../skills/quant-search/references/metrics.md).

```bash
python3 tools/autoquant/judger/gen_sensitivity.py --kl-dir "$RUN_DIR/kl" \
  --base-kl "$RUN_DIR/kl/kl_anchor.json"
```

`report.py --layers-of "$RUN_DIR/configs" --group "$group"` additionally resolves
the selected trunk layers using the generated YAML, local weight index and the real
export router. Keep the original model and generated YAMLs available for this option.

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

Use [runtime QDQ controls](QDQ.md) for the expert weight-only control, the two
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
- WNA16 is not synonymous with INT4. The worker reads the loaded bit width, including
  `quant_type.size_bits` on older upstream releases, and checks the packing factor.
  `DequantizeBatchInvariantMatmul` denotes an unpack followed by a high-precision
  matmul. It is not native Marlin or Machete throughput.
- For the [Qwen MoE recipe](../../../skills/quant-search/references/models/qwen.md),
  `--moe-backend emulation` uses the checkpoint's static outer scales. `--moe-backend emulation_pertoken`
  instead recomputes the outer scale per token before gate/up and per token-expert pair
  before down. Both use E4M3 block scales (16 elements) and E2M1 values. These are
  **separate protocols**. Use identical candidate flags for KL and benchmark. Neither
  emulation establishes native performance or equivalence to the deployment kernel.
- These two modes use a local CUDA worker for compatible expert groups. Other groups, including
  unquantized experts, retain normal vLLM selection. For gated SiLU with a positive clamp,
  the worker applies `silu(min(gate, limit)) * clamp(up, -limit, limit)` and records the
  executed limits. No global kernel patch is installed. Expert parallelism and other
  clamped activations are unsupported. The adapter requires compatible vLLM
  `RoutedExperts`, compressed-tensors and Triton emulation APIs; these are
  version-dependent. Upstream 0.24.0 unpacks the expert matrices before its BF16
  Triton GEMMs; builds with the fused emulation helper handle packed weights inside
  the kernel. A failed load is not permission to silently switch to `auto`.
- MXFP8 linear emulation may only dequantize weights (W8A16). For W8A8 activation rounding
  also set `--linear-backend emulation --mxfp8-linear-qdq`. The worker verifies that every
  instrumented layer ran on every TP rank. This option does not change MoE scales.
- MXFP8 routed expert groups under either explicit emulation backend round gate/up
  inputs and post-activation down inputs using 32-wide block scales. The optional
  `--moe-weight-only mxfp8` scoring control disables both operations. The `auto`
  backend is unchanged; check the loaded expert implementation rather than assuming
  the format name implies an activation precision.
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

The CPU tests use synthetic distributions, local files and a stubbed evaluator. The opt-in
GPU suite constructs a random tiny Qwen2 MoE, keeps one BF16 expert layer, packs the
other with and without MXFP8 linears, and runs the real vLLM and lm-eval CLIs
offline. It also compares the row-wise GPU QDQ to independent one-row vLLM calls with
zero tolerance. It tests integration, **not** HY4 quality or compatibility. Use a compatible
vLLM build and a single assigned GPU; no public weights or datasets are fetched.

```bash
python3 -m unittest discover -s tests/autoquant -b -v
CUDA_VISIBLE_DEVICES=0 AUTOQUANT_GPU_TEST=1 HF_HUB_OFFLINE=1 \
  VLLM_BATCH_INVARIANT=1 FLASHINFER_NO_DOWNLOAD=1 \
  python3 -m unittest discover -s tests/autoquant -p 'test_gpu.py' -v
```
