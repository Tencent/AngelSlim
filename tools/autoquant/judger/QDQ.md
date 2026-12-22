# QDQ controls and projection ablations

Use these controls to locate a source of error, not to certify latency or a new
checkpoint. `kl_score.py` starts a new engine per invocation. The workers transform
only their in-memory tensors. No `usercustomize`, global backend registration,
installed-package edits or rewritten model configuration are required.

## Before comparing

Build `ref` and run `score --bf16` on the **unmodified** reference as described in
[the scorer guide](README.md). Use the same `RUN_DIR`, `--val`, `--k`, TP, context,
batching and numerical settings throughout. Record the model, selected projections
and actual `execution.workers` on every rank. Stop on missing matches or an unsupported
layout. Never label a software emulation timing as native throughput.

Below `opts` is the same Bash array used by the control. `MODEL` is the original
BF16 directory. `ckpt` is an independently exported candidate. Use fresh output
directories for each comparison. `--ablation` requires a baseline and the same
on-disk model ID on both arms. It allows the explicit rounding contrast, not a
change of hardware backend, workers or validation samples. A diagnostic has no
Pareto frontier and is never eligible for a card.

## Packed checkpoints

- `--linear-backend emulation` on MXFP8 linears can be weight-only. Add
  `--mxfp8-linear-qdq` to round the input in 32-value blocks (E4M3 with E8M0 scales).
  Check that every installed hook ran. For real candidate evaluation use the same
  options for KL and benchmark.
- `--moe-backend emulation` selects per-layer workers for compatible compressed-tensors
  expert groups. MXFP8 rounds both the input to gate/up and the activation entering
  down. BF16 expert layers remain on the normal loader. For NVFP4 the ordinary path
  uses checkpoint input scales; `emulation_pertoken` computes an outer scale per token
  for gate/up and per routed token/expert pair for down, with 16-wide E4M3 block
  scales and E2M1 values. The MXFP8 groups in a mixed checkpoint retain block QDQ.
- `--moe-weight-only mxfp8|nvfp4|all` is a **scoring-only** control. It skips both
  input rounding steps for the selected expert format, retaining the same unpack,
  GEMMs and routing. The requested format must be present. Hold the Linear options
  fixed. Do not compare a Marlin result to an emulation result as if only rounding
  had changed.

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
- `--moe-ablate-proj gate|up|down|gate_up|all` uses the original BF16 checkpoint.
  Comma lists such as `gate,down` are accepted. It requires an unshuffled Triton
  layout `[E,2I,H]` / `[E,H,I]`, no expert parallelism, and a model that permits
  this format. It applies RTN NVFP4 weight QDQ with one global scale per selected
  expert matrix on each rank. `gate_up` and `gate,up` share one scale across both
  halves. `all` is the weight-only control. This is not GPTQ or block-scale search.
  A deployable candidate must still quantize the complete expert layer.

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

## Local queue aliases

`score.sh` accepts `name@act`, `name@re_w`, `name@re_wa` for an existing
`checkpoints/name/out`. They expand to the Linear activation or routed projection
options above. Suffixes go in the result name, not the checkpoint path. Unless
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
