# QDQ controls and projection ablations

Use quantize/dequantize (QDQ) controls to locate a source of error, not to certify
latency or a new checkpoint. `kl_score.py` starts a new engine per invocation.
The workers transform only their in-memory tensors. No `usercustomize`, global
backend registration, installed-package edits or rewritten model configuration
are required.

Format-specific kernels live in [mxfp8.py](mxfp8.py), [mxfp4.py](mxfp4.py),
[nvfp4.py](nvfp4.py) and [nvfp4_pertoken.py](nvfp4_pertoken.py).
The [projection probes](ablation.py) share the same target selection and layout checks.
One [expert worker](experts.py) receives the activation policy for each requested format
through vLLM's `additional_config`. Each TP rank uses its own model config. The same
policy is checked against observed layers after inference and when comparing ablations.

## Before comparing

Build `ref` and run `score --bf16` on the **unmodified** reference as described in
[the scorer guide](../README.md#fix-the-reference). Use the same `RUN_DIR`, `--val`,
`--k`, TP, context, batching and numerical settings throughout. Record the model,
selected projections and actual `execution.workers` on every rank. Stop on missing
matches or an unsupported layout. Never label a software emulation timing as
native throughput.

Below `opts` is the same Bash array used by the control. `MODEL` is the original
BF16 directory. `ckpt` is an independently exported candidate. Use fresh output
directories for each comparison. `--ablation` requires a baseline and the same
on-disk model ID on both arms. It allows the explicit rounding contrast, not a
change of hardware backend, workers or validation samples. Compare exactly one
axis per directory: Linear input, latent projection, expert projection, expert
weight-only, or expert scale policy. An ablation comparison has no Pareto frontier.
Probe outputs never qualify for a card, even if copied to the ordinary KL directory.

## Packed checkpoints

Use identical candidate flags for KL and benchmark. The default `auto` backend is
unchanged. An exported format alone does not establish the activation precision:
check the loaded kernel, precision and `activation_scale` on each TP rank.

- **MXFP8 Linear.** `--linear-backend emulation` can be weight-only (W8A16).
  Add `--mxfp8-linear-qdq` for W8A8. It rounds the input in 32-value blocks
  (E4M3 with E8M0 scales) and checks that every installed hook ran on every rank.
  This option does not change MoE scales.
- **MXFP4 Linear.** With vLLM 0.35.0 and `amd-quark`, the same flags emulate
  MXFP8 inputs only for groups exported with `act: mxfp8`. Groups with `act: none`
  stay weight-only. Omit `--mxfp8-linear-qdq` for the weight-only control.
  Check `activation_scale`: `block_fp32` is not MXFP8 (`block`).
- **Routed experts.** `--moe-backend emulation` and `--moe-backend emulation_pertoken`
  select a model-local CUDA worker only for compatible compressed-tensors expert
  groups. BF16 and block FP8 experts retain native vLLM selection, including in
  controls without MXFP8 experts. Both modes round the MXFP8
  gate/up input and post-activation down input with 32-wide block scales, including
  in a mixed checkpoint.
- **NVFP4 scale policy.** For the [Qwen MoE recipe](../../../../configs/qwen3/ptq/mixed/qwen3_moe_mxfp8_nvfp4_gptq.yaml),
  `emulation` uses the checkpoint's static outer scales. `emulation_pertoken` computes
  an outer scale per token for gate/up and per routed token/expert pair for down.
  Both use 16-wide E4M3 block scales and E2M1 values. These are **separate protocols**.
- **Weight-only control.** `--moe-weight-only mxfp8|nvfp4|all` is **scoring-only**.
  It skips both input rounding steps for the selected expert format, retaining
  the same unpack, GEMMs and routing. The requested format must be present. Hold
  the Linear options fixed. Do not compare a Marlin result to an emulation result
  as if only rounding had changed.

For gated SiLU with a positive clamp, the worker applies
`silu(min(gate, limit)) * clamp(up, -limit, limit)` and records the executed limits.
Expert parallelism and other clamped activations are unsupported. The adapter
requires compatible vLLM `RoutedExperts`, compressed-tensors and Triton emulation
APIs. Upstream 0.24.0 unpacks the expert matrices before its BF16 Triton GEMMs;
builds with the fused emulation helper handle packed weights inside the kernel.
A failed load is not permission to silently switch to `auto`.

```bash
J=tools/autoquant/judger
ckpt="$RUN_DIR/checkpoints/$v/out"
diag="$RUN_DIR/diagnostics/$v-experts"
common=(--model "$ckpt" "${opts[@]}" --moe-backend emulation --out "$diag")
python3 "$J/kl_score.py" score "${common[@]}" --moe-weight-only all --name weights
python3 "$J/kl_score.py" score "${common[@]}" --name activations
python3 "$J/report.py" --kl-dir "$diag" --baseline weights --ablation --per-source
```

## Unquantized projections

- `--routed-expert-mxfp8 w` rounds **only** the still-BF16
  `routed_expert_up_proj` and `routed_expert_down_proj` linears. `wa` adds input QDQ.
  It requires complete pairs and actual forward calls. Do not confuse these latent
  linears with the individual routed experts. Use the original checkpoint or one
  where the two projections are unquantized.
- `--moe-nvfp4-proj gate|up|down|gate_up|all` (also `--moe-ablate-proj`) uses the original BF16 checkpoint.
  Comma lists such as `gate,down` are accepted. It requires an unshuffled Triton
  layout `[E,2I,H]` / `[E,H,I]`, no expert parallelism, and a model that permits
  this format. It applies RTN NVFP4 weight QDQ with one global scale per selected
  expert matrix on each rank. `gate_up` and `gate,up` share one scale across both
  halves. The matrix probe computes the block scale as `(global * block_max) * (1 / 6)`
  before E4M3 rounding and divides weights by the resulting effective scale.
  Activation kernels use a different arithmetic order near rounding boundaries.
  Zero-scale blocks reconstruct to zero. `all` is the weight-only control.
  This is not GPTQ or block-scale search. A deployable candidate must still
  quantize the complete expert layer.
- `--moe-mxfp4-proj` accepts the same projections on the original BF16 model. It
  uses independent 32-value blocks, E8M0 power-of-two scales and E2M1 rounding,
  matching the MXFP4 RTN exporter. It leaves activations unchanged. This is a
  **weight-only diagnostic**, not a packed-checkpoint kernel. Use a separate
  diagnostics directory for each format and compare against the BF16 control.

```bash
diag="$RUN_DIR/diagnostics/projections"
for proj in gate up down gate_up all; do
  python3 "$J/kl_score.py" score --model "$MODEL" "${opts[@]}" \
    --moe-ablate-proj "$proj" --name "probe_$proj" --out "$diag" || exit 1
done
python3 "$J/report.py" --kl-dir "$diag" --baseline "$RUN_DIR/kl/kl_bf16.json" \
  --ablation --per-source
```

For a supported latent-linear model use a new `diag`, first score the unchanged
weights as `base` (or use `kl_bf16.json` for the BF16 source), then score the same
path as `w` and `wa`. Compare `w − base` and `wa − w` separately. The two contributions
depend on the chosen control. Neither single-layer deltas nor differences in accuracy
can be added to predict a combination.

```bash
diag="$RUN_DIR/diagnostics/routed"
for mode in w wa; do
  python3 "$J/kl_score.py" score --model "$MODEL" "${opts[@]}" --name "routed_$mode" \
    --routed-expert-mxfp8 "$mode" --out "$diag" || exit 1
done
python3 "$J/report.py" --kl-dir "$diag" --baseline "$RUN_DIR/kl/kl_bf16.json" \
  --ablation --per-source
python3 "$J/report.py" --kl-dir "$diag" --baseline routed_w \
  --ablation --sensitivity-dir "$RUN_DIR/sensitivity/routed"
```

The second comparison uses `w` as anchor, so the `wa` row measures the extra
activation effect. The worker records the matched module count, name digest and
algorithm. Differences in these fields across probes invalidate the comparison.

## Local queue aliases

`score.sh` accepts `name@act`, `name@re_w`, `name@re_wa` for an existing
`checkpoints/name/out`. `@act` selects the diagnostic `--linear-act-probe` and
requires a real MXFP8 Linear target, unlike the candidate-wide setting used for
mixed recipes. The other two suffixes select the routed projection options above.
Suffixes go in the result name, not the checkpoint path. Unless
`--out` is explicit, the queue separates them under `diagnostics/name/`.

```bash
RUN_DIR="$RUN_DIR" bash "$J/score.sh" "$v" "$v@act" -- \
  --linear-backend emulation --out "$RUN_DIR/diagnostics/$v-linear" \
  --tp 1 --k 128 --max-model-len 4096
python3 "$J/report.py" --kl-dir "$RUN_DIR/diagnostics/$v-linear" \
  --baseline "$v" --ablation --per-source
```

For compatibility the **queue only** translates `LINEAR_MXFP8_ACT_QDQ=1`,
`ROUTED_EXPERT_MXFP8=w|wa`, `MOE_ABLATE_PROJ` (requires `KL_MODEL`),
`MXFP8_EMULATION_WEIGHT_ONLY=1` and `NVFP4_EMULATION_SKIP_ACT=1` into CLI arguments.
Use one diagnostic axis at a time. Unset these variables for routine evaluation.
For direct `kl_score.py` calls always use explicit options and a unique `--name`.
Never pass a candidate override to `ref` or `score --bf16`. The queue can reuse
only verified results (`SKIP_DONE=1`); direct diagnostic commands refuse overwrites.
