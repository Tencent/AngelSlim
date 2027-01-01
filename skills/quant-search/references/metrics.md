# Scoring Metrics: QDQ Emulation Judger

This reference explains every metric reported by
[kl_score.py](../../../tools/autoquant/judger/kl_score.py) and
[report.py](../../../tools/autoquant/judger/report.py), how each is computed, and how
to interpret paired comparisons.

Scoring runs teacher-forcing on fixed validation token sequences and compares each
position's next-token distribution (`prompt_logprobs`) against the BF16 reference.
Position 0 has no prediction and is excluded (`positions = T - 1`).

---

## 1. Top-k Union and Tail Approximation

Both the BF16 reference and the candidate report their top-`k` token IDs and log
probabilities (ties broken by ascending token ID). Divergences are computed over the
**union** of the two top-`k` supports:

- Any token ID reported by one side but absent from the other side's top-`k` receives
  that side's missing probability mass (`tail = 1 - sum(top-k probs)`) spread uniformly
  across the missing union entries.
- Each sample records `ref_tail` and `cand_tail` (mean missing probability mass).
- If **any** sample exceeds `--max-tail` (default `0.10`), the run is marked
  `quality.rankable = false` (diagnostic only). Increase `--k` and rebuild the
  reference, BF16 control, and candidate scores instead of relaxing `--max-tail`.

---

## 2. Complete Field Reference

### Divergence metrics

Computed per position on normalized `(p, q)` where `p` is BF16 and `q` is the
candidate, then averaged across positions (`nanmean`):

| Field | Formula | Meaning |
|---|---|---|
| `fkl` | `sum p * (log p - log q)` | **Primary.** Forward KL: heavily penalizes reference mass lost by the candidate. |
| `rkl` | `sum q * (log q - log p)` | Reverse KL: sensitive to mass invented by the candidate outside `p`. |
| `jsd` | `0.5 * KL(p \|\| m) + 0.5 * KL(q \|\| m)`, `m = (p + q) / 2` | Symmetric, bounded Jensen-Shannon divergence; stable across recipes. |
| `fkl_stable` | Nonnegative centered form `p * log(p / q) - p + q` | Same inputs, alternative arithmetic path; diagnostic only. |
| `fkl_formula_err` | `abs(fkl_stable - fkl)` | Numerical discrepancy (normally ~1e-17). Large values signal an arithmetic issue. |

### Flip metrics

| Field | Formula | Meaning |
|---|---|---|
| `top1_flip` | `mean(argmax_r != argmax_c)` | Fraction of greedy next-token predictions differing from BF16. |
| `ent_w_top1_flip` | `sum(H_r * flip) / sum(H_r)` | **Primary.** Flip rate weighted by reference entropy `H_r = -sum p * log p`. |
| `ent_ref` | `mean(H_r)` | Mean reference entropy (context only; varies across topics). |

### Likelihood metrics

| Field | Meaning |
|---|---|
| `nll` / `ppl` | Candidate NLL on the observed next token; `ppl = exp(mean nll)` (never mean of sample PPLs). |
| `nll_cov` / `ppl_cov` | Candidate NLL/PPL restricted to positions where **both** top-`k` sets contain the target. |
| `nll_ref` / `ppl_ref` | Reference NLL/PPL under the same protocol. |
| `nll_ref_cov` / `ppl_ref_cov` | Reference NLL/PPL on jointly covered positions. |
| `coverage` | Fraction of targets present in **both** top-`k` sets. |
| `target_in_topk` | Fraction of targets present in the **reference** top-`k` set. |

### Metadata fields

| Field | Meaning |
|---|---|
| `positions` | Scored token positions (`len(input_ids) - 1`). |
| `ref_tail` / `cand_tail` | Mean missing top-`k` probability mass on each side. |
| `id` / `source` | Sample identifier and dataset/topic source label. |

Each `kl_<variant>.json` stores per-sample records under `samples`, overall averages
under `mean`, and per-source averages under `mean_<source>`.

---

## 3. How to Use the Metrics

### Always inspect both primary metrics together

| Primary metric | Sensitivity | Why keep both |
|---|---|---|
| `fkl` | Distribution shape (often activation-sensitive) | Measures how much of the BF16 distribution is lost. |
| `ent_w_top1_flip` | Argmax changes at high-entropy positions (often weight-sensitive) | Avoids over-counting low-entropy ties while exposing decision flips. |

Weight rounding can flip argmax with small KL change, while activation rounding can
widen the distribution with fewer flips. When the two metrics rank candidates in
opposite orders, favor the metric that correlates better with the affected downstream
benchmark on the current model.

### Diagnostic checks

| Question | Fields to inspect |
|---|---|
| Compare variant A vs B on one topic | Paired per-sample delta and **t statistic** for `fkl` and `ent_w_top1_flip` |
| Distribution collapse or divergence | Spikes in `jsd` and `rkl` |
| Top-k approximation validity | `ref_tail`, `cand_tail`, `quality.rankable`, `fkl_formula_err` |
| Catastrophic likelihood degradation | `nll_cov` (never `nll`) together with `coverage` |

**Why NLL is never a primary selection metric**: When the observed target falls outside
top-`k`, its probability is estimated from the uniform tail bucket, inflating `nll`
dramatically. Even `nll_cov` moves very little under typical quantization error
compared to tail distortion, so use it only as a sanity check.

---

## 4. Statistical Rules and Mandatory Checks

1. **Never compare absolute KL across topics.** Different topics have different token
   lengths, entropies, and truncation bias. Always subtract **paired** per-sample scores
   within the same `source`.
2. **Rank by paired t statistic, not raw mean delta.**
   `t = mean(d) / (stdev(d) / sqrt(n))` with `n - 1` degrees of freedom.
   **Treat `|t| < 2` as a tie.**
3. **Bias is not variance.** Increasing `--k` reduces truncation bias in absolute KL,
   but does **not** improve paired ranking resolution. To resolve smaller effects, add
   independent validation samples or run the downstream benchmark.
4. **Watch correlated metrics.** `fkl`, `jsd`, `top1_flip`, and `ent_w_top1_flip` are
   strongly correlated and not four independent tests. Check per-sample directional
   agreement (`improved` vs `worsened` counts in `report.py`).

### Two mandatory checks on every new base model or protocol

1. **BF16 self-comparison**: Score BF16 against its own cached reference. Both `fkl`
   and `top1_flip` must be **exact zero** on every sample. If not, fix determinism or
   runtime settings before trusting any candidate score.
2. **Resolution calibration**: Score one pair with a known difference to measure the
   two-standard-error resolution. Effects smaller than that resolution are inconclusive
   at the current sample size.
