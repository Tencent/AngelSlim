# AutoQuant search prompt

Fill in the placeholders and give the request to an agent with shell access.
Leave unused optional fields blank.

## Request

Follow [quant-search](../../skills/quant-search/SKILL.md) to find a local quantization
recipe for group `{group}`. Run the existing CLIs from the AngelSlim repository root.

### Inputs

- Repository: `{angelslim_repo}`
- Work directory: `{work_dir}` (default: `<angelslim_repo>/runs`)
- Local BF16 Hugging Face checkpoint and tokenizer: `{model_path}`
- PTQ YAML: `{template}`. If omitted, select a template from `configs/` using the
  model config and weight index.
- Target precision and protected modules: `{precision_constraints}` (default: template settings)
- Expert fallback format and layer or ratio limit: `{fallback_policy}` (MoE only;
  respect the model's own limits)
- Calibration JSONL: `{calib_path}` (omit for data-free recipes)
- Optional extra calibration source, quotas and seed: `{extra_calib_path}`, `{calib_mix}`, `{calib_seed}`
- Context, preparation mode and truncation: `{ctx}`, `{mode}`, `{truncate}`.
  Choose `whole`, `chunked` or `mixed`. Use `head` or `keep-tail` only with permission.
- Optional Hessian collection limits: `{max_tokens_per_module}`, `{rows_per_expert}` (experts only)
- Require image-text calibration: `{require_images}` (supported models only)
- Independent KL validation JSONL: `{validation_path}`
- Downstream tasks, metrics and drop budgets: `{benchmark_yaml}`
- Optional final holdout tasks and budgets: `{holdout_yaml}`
- Optional comparable BF16 task results: `{baseline_json}`
- Authorized GPUs, tensor parallelism and candidate limit: `{devices}`, `{tp_size}`, `{max_variants}`
- Mode: `{preflight_or_search}`. In `preflight`, prepare data and configs, run
  `run_ptq.py --dry-run` and stop before using GPUs.

### Procedure

1. Identify the model, adapter, template and matched groups. For Linear sensitivity,
   vary depth (`layer_id`) and projection type (`layer_type`) separately. Compare each
   variant against the full-coverage quantized anchor. Retest combinations and measure
   the performance cost of keeping layers in BF16.
2. For MoE, keep the target bit width if it meets the budget. Otherwise try the
   algorithm, calibration mix and supported scale search before promoting entire
   expert layers. Round ratio limits down using eligible trunk expert layers only.
3. Copy the template to `RUN_DIR/configs/<variant>.yaml`. Edit only the copy, including
   paths, resources and algorithms. Use `RUN_DIR/spec.yaml` only for batches or scans.
   Change one factor at a time. Report unsupported settings instead of substituting them.
4. Check `inputs.collector`, `collect_hessian` and `collect_moe_stats`. Dense GPTQ
   needs no expert statistics. Experts with static input scales need peaks even with
   RTN. Skip calibration for data-free recipes. Check source, length and image coverage.
   Match `prepare.py --ctx` to `dataset.max_seq_length`. Keep `--mode` and `--truncate`
   in preprocessing and Hessian limits in `compression.calibrate.args`. Record both.
5. In `search`, confirm the BF16 task baseline and budgets, build the KL reference
   and run an independent BF16 self-check. Verify each export and `ckpt_id`. Compare
   forward KL and entropy-weighted top-1 flips on paired samples by source. Check
   observed kernels, activation precision and tail mass before ranking.
6. Evaluate every required task for shortlisted candidates. Record a hypothesis before
   revising a recipe. Changed inputs need a new variant, preflight and cache-key check.
   Record command failures as `failed` with a reason, not as low scores.
7. Keep calibration, KL validation, downstream validation and holdout samples disjoint.
   If a holdout is required, create `RUN_DIR/holdout/` **before searching**. After
   validation, lock one passing `ckpt_id`. Evaluate only BF16 and that candidate in
   the holdout directory, then rerun `track.py` on the original `RUN_DIR`. Never use
   holdout results for tuning, calibration, layer selection or reselection.

### Deliverables

- Set `RUN_DIR=<WORK_DIR>/{group}` and `SAVE_ROOT=<RUN_DIR>/checkpoints`. Use the same
  variant name for `RUN_DIR/configs/<variant>.yaml`, `SAVE_ROOT/<variant>/out/`,
  `RUN_DIR/kl/kl_<variant>.json` and `RUN_DIR/eval/<variant>/metrics.json`.
- `run_ptq.py` records the export stages. Log later transitions with
  `python3 tools/autoquant/expctl.py --run-dir "$RUN_DIR" set "$v" --stage <stage> --note "$reason"`.
  Keep decisions, failures and open questions in `WORK_DIR/MEMORY.md`.
- Read `report.md` and `summary.json` from `track.py`. `done` means execution finished.
  Create a local card with `expctl.py card` only for a completed candidate listed in
  `eligible` after all required evaluations, including any holdout.
- Report what ran, what remains unverified, the recommended config and artifacts,
  per-task deltas and reproduction commands. If no candidate qualifies, report the
  closest one and the gaps. Do not publish artifacts automatically.
