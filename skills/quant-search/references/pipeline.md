# Local Pipeline, YAML Schema, and Data Preparation

This reference covers the local AutoQuant execution stages, YAML configuration fields,
hook-to-target alignment, calibration CLI flags, and sensitivity JSON exports.

---

## 1. Local Execution Stages and Cache Reuse

The unified entry point is [run_ptq.py](../../../tools/autoquant/quant/run_ptq.py).
Always run `--dry-run` before allocating GPUs.

| Stage | Tool | Outputs |
|---|---|---|
| 1. Prepare data | `quant/prepare.py` | `RUN_DIR/calibration/ptq_data.jsonl` + `images/` |
| 2. Generate & verify YAML | `quant/genconfig.py`, `quant/run_ptq.py --dry-run` | `RUN_DIR/configs/<v>.yaml`, verified `group_hits` and cache key |
| 3. Calibrate | `quant/run_ptq.py` (vLLM `mp` executor) | `SAVE_ROOT/.calibration/<key>/` (Hessians, MoE stats), variant `smooth/plan/` |
| 4. Quantize & finalize | `quant/run_ptq.py` (sharded workers) | `SAVE_ROOT/<v>/out/*.safetensors`, `config.json`, `manifest.json` |
| 5. Score & evaluate | `judger/kl_score.py`, `benchmarks/run.py`, `track.py` | `kl/kl_<v>.json`, `eval/<v>/metrics.json`, `report.md`, `summary.json` |

### Cache keys and resume rules

- `run_ptq.py` hashes model identity, calibration data SHA-256, collector settings
  (including `gate_weight`, `token_weight`, `VLLM_HESSIAN_MIN_TOKENS_FACTOR`), runtime
  versions, and determinism flags into `SAVE_ROOT/.calibration/<key>`.
- Raw BF16 Hessians and activation statistics are shared only when `<key>` matches.
  Learned or fitted transform plans (`smooth`, `awq`, `ostquant`, `flatquant`) always
  stay inside each variant's own save directory and are never shared across variants.
- Use `--resume` only to continue an interrupted sharded export with **unchanged**
  config and inputs. Whenever the recipe or calibration changes, create a **new**
  variant name and `save_path`.
- Do not override `calibrate.hessian_dir`, `calibrate.stats_dir`, or
  `skip_weight_loading` in local search YAMLs; `run_ptq.py` rejects manual overrides
  to prevent stale cache contamination.

---

## 2. YAML Configuration Reference

### `global` and `model`

| Key | Default / Notes |
|---|---|
| `global.save_path` | Must be `SAVE_ROOT/<variant>`, matching `configs/<variant>.yaml` stem and separate from `model.model_path`. |
| `global.max_seq_length` | Context length metadata (default `2048`). |
| `model.name` | Model family identifier (e.g. `hy4`, `qwen3`, `glm5`). Never edit to force an unsupported format. |
| `model.model_path` | Local BF16 Hugging Face checkpoint directory. |

### `dataset`

| Key | Notes |
|---|---|
| `name` | `VLMRollout` for rendered `applied_message` + `images` JSONL; `TextDataset` for native HF `PTQ`. |
| `data_path` | Path to prepared `ptq_data.jsonl`. |
| `max_seq_length` | Must match `prepare.py --ctx`. |
| `num_samples` | Set to `0` (read all rows) or the exact prepared row count. A smaller prefix breaks topic quotas. Keep total rows <= 1,000 where possible. |

### `compression.calibrate`

| Key | Default | Notes |
|---|---|---|
| `backend` | `vllm` | Required for `PTQWeightOnly` calibration. |
| `tp_size` | `1` | Tensor parallel size (e.g. `8` for single-host HY4 Flash). |
| `distributed_executor_backend` | `mp` | Local search requires `mp`, not Ray. |
| `max_num_seqs` | `128` | Must be `1` when `token_weight != off`. |
| `args.gpu_memory_utilization` | `0.72` | Lower for large MoE models because FP32 H is allocated outside this budget. |
| `args.max_num_batched_tokens` | `16384` | Reduce first if activation peaks cause OOM. |
| `args.vision_budget` | `8448` | Extra `max_model_len` headroom for expanded image tokens. |
| `args.max_images_per_prompt` | `4` | Must be >= the max image count in any single calibration row. |
| `args.max_tokens_per_module` | `400000` | Arrival-order stop limit per Linear module (`0` = unlimited). |
| `args.rows_per_expert` | `20000` | Arrival-order stop limit per routed expert (`0` = unlimited). |
| `args.expert_quota` / `row_stride` | `0.9` / `1` | Expert coverage quota and subsampling stride. |
| `args.enable_mtp` | `false` | Keep `false` for Flash TP 8 calibration so RTN draft Hessians do not OOM rank 0. |
| `args.language_model_only` | `false` | Set `true` for text-only VLM calibration. |
| `args.modules` | auto-derived | Leave unset or keep a verified template filter; see Section 3. |

### `compression.quantization`

| Key | Notes |
|---|---|
| `name` | `mixed` or `fp8_blockwise` for `PTQWeightOnly`; single method name for native `PTQ`. |
| `save_name` | `compressed-tensors` (default; splits experts per expert). Do not switch to batched expert export unless verified by the loader. |
| `num_workers` | Per-host shard conversion worker processes. |
| `algorithm` | Top-level default quantizer (`rtn` or `gptq`); override per group explicitly. |
| `gptq` | Default `{damp, batch_rows, mode}` for GPTQ groups. |
| `config_groups` | Ordered mapping of module groups (format, algorithm, targets, optional `alpha_list`). |
| `ignore_layers` | Highest-precedence patterns kept in BF16. |

---

## 3. `calibrate.args.modules` vs `config_groups.*.targets`

These are two separate matching systems:

| | `calibrate.args.modules` | `config_groups.*.targets` |
|---|---|---|
| Stage | Calibration (vLLM forward hooks) | Quantization (checkpoint router) |
| Matching | `re.search` | `re:` -> `re.match`; otherwise substring |
| Namespace | Runtime vLLM module names (may include `language_model.` prefix or fused `gate_up_proj`) | Checkpoint tensor names (`model.layers...`) |

- **`modules` too broad**: collects unused Hessians, wasting time and GPU memory
  (e.g. per-expert H for RTN draft layers can exhaust TP 8 memory).
- **`modules` too narrow (or name mismatch)**: GPTQ cannot find H and silently falls
  back to RTN (`[gptq->rtn]` / `no_hessian`). Transformed GPTQ groups error instead.
- **Best practice**: Let `genconfig.py` / `run_ptq.py` derive `modules` from
  `config_groups`, or keep a verified template regex. Always check `gptq_fallbacks` in
  `manifest.json` after export.

---

## 4. YAML Pre-Launch Checklist

1. `save_path` ends with `<variant>` and matches `configs/<variant>.yaml`.
2. Every group in `config_groups` has nonzero `group_hits` in `--dry-run`.
3. Narrower groups (e.g. layer-specific fallbacks) are declared **before** broad groups.
4. `ignore_layers` protects vision towers, layer 0 (HY4), heads, and any excluded drafts.
5. `dataset.num_samples` is `0` or equals the prepared row count; `max_seq_length` matches `--ctx`.
6. No `alpha_list` on MX groups or on `smooth`/`awq` groups.
7. After export, inspect `gptq_fallbacks`, `out/config.json`, and `manifest.json`.

---

## 5. Calibration Data CLI (`prepare.py`)

[prepare.py](../../../tools/autoquant/quant/prepare.py) renders text, rollouts, or
conversations into rows with `{"id", "source", "applied_message", "images"}` and saves
deduplicated local PNGs into the adjacent `images/` directory.

- **Input formats**: `--source rollout` (`input` + `output`), `sft` (chat `messages`
  rendered with the checkpoint's chat template, `tools`, and `reasoning_effort`), or
  plain `text` rows.
- **Sampling**: `--limit N` reads the first N rows; `--num-samples N --seed S` draws a
  random sample; `--ctx` (alias `--max-length`) sets the token budget.
- **Modes (`--mode`)**:
  - `chunked`: splits long texts across contiguous `ctx`-sized chunks (covers start,
    middle, and end); image spans stay intact.
  - `whole`: one output row per input example (requires explicit `--truncate` on overflow).
  - `mixed`: packs adjacent short texts from the same source up to `ctx`, keeps final
    partial pack, leaves image rows intact.
- **Truncation (`--truncate`)**: required for overlong rows in `whole`/`mixed`. `head`
  discards the tail; `keep-tail` keeps both ends (loses the middle).
- **Images**: supply `--images-root <dir>` for local image assets; rows with missing
  assets must be fixed before calibration.
- **Quota mixing (`--mix`)**: samples prepared buckets in declaration order without
  replacement and interleaves them proportionally so arrival-order collector stops still
  see every topic family:

```bash
python3 tools/autoquant/quant/prepare.py --mix "$RUN_DIR/calibration/mix.yaml" \
  --out "$RUN_DIR/calibration/ptq_data.jsonl"
```

---

## 6. Sensitivity Data JSON Format (`sens_*.json`)

[report.py](../../../tools/autoquant/judger/report.py) exports unified sensitivity
tables from paired KL runs using `--sensitivity-dir`:

```json
{
  "title": "Per-layer scan",
  "note": "Candidate minus anchor; negative means lower error. t is paired.",
  "tables": [
    {
      "name": "science",
      "columns": ["layer", "n", "Δfkl", "Δent_w_top1_flip"],
      "rows": [],
      "bar": {"x": "layer", "y": "Δfkl", "good": "low"}
    }
  ]
}
```

- Cell values are numbers, strings, `null`, or `{"val": x, "t": t}` (`|t| >= 2`
  indicates statistical significance; missing `t` is not zero).
- Optional `bar` specifies plotting axes (`good: "low"` means lower is better).
- Outputs written when matching data exists: `sens_per_layer.json`, `sens_block4.json`,
  `sens_variants.json`, and (with `--ablation`) `sens_linear_ablation.json` or
  `sens_moe_ablation.json`. Importing a Markdown table via `--sensitivity-md` produces
  diagnostic display output only; never substitute it for measured paired JSONs.
