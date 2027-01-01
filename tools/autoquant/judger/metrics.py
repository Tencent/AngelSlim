# Copyright 2026 Tencent Inc. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Teacher-forced top-k distribution comparisons. No inference engine needed here."""

from __future__ import annotations

import math

import numpy as np

PRIMARY = ("fkl", "ent_w_top1_flip")
TIE_BREAK = "descending_logprob_then_ascending_token_id"
DEFAULT_MAX_TAIL = 0.10
NLL_FIELDS = ("nll", "nll_ref", "nll_cov", "nll_ref_cov")


def tail_check(samples, limit=DEFAULT_MAX_TAIL):
    """A per-sample guard against ranking using a mostly unobserved distribution."""
    if type(limit) not in (int, float) or not 0 <= limit < 1:
        raise ValueError("max-tail must be in [0, 1)")
    if not samples:
        raise ValueError("empty sample list")
    worst = 0.0
    for row in samples:
        for field in ("ref_tail", "cand_tail"):
            value = row.get(field)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"missing or invalid {field}; cannot rank")
            worst = max(worst, value)
    return {
        "max_tail": limit,
        "worst_sample_tail": worst,
        "rankable": worst <= limit,
        "warning": (
            f"Top-k tail {worst:.2%} > {limit:.2%}; diagnostic only, increase k and rebuild ref"
            if worst > limit
            else ""
        ),
    }


def quality(result):
    protocol = result.get("protocol") or {}
    if protocol.get("tie_break") != TIE_BREAK or "max_tail" not in protocol:
        raise ValueError("missing or incompatible KL scoring protocol; rebuild reference")
    return tail_check(result.get("samples"), protocol["max_tail"])


def topk_arrays(prompt_logprobs, k):
    """vLLM may also return the observed token, even if it was outside the top k."""
    if k < 2 or len(prompt_logprobs) < 2 or prompt_logprobs[0]:
        raise ValueError("expected k >= 2 and prompt logprobs with an empty first position")
    # Position zero is unpredictable. All arrays start at prompt token 1.
    ids = np.empty((len(prompt_logprobs) - 1, k), dtype=np.int32)
    logp = np.empty_like(ids, dtype=np.float32)
    for i, row in enumerate(prompt_logprobs[1:]):
        if not row or len(row) < k:
            raise ValueError(f"position {i + 1}: missing top-{k} prompt logprobs")
        # Deterministic even if vLLM returns tied tokens in different insertion orders.
        pairs = sorted(row.items(), key=lambda x: (-x[1].logprob, x[0]))[:k]
        ids[i] = [token for token, _ in pairs]
        logp[i] = [v.logprob for _, v in pairs]
    if (ids < 0).any() or not np.isfinite(logp).all() or (logp > 1e-5).any():
        raise ValueError("invalid token IDs or log probabilities")
    mass = np.exp(logp.astype(np.float64)).sum(axis=1)
    tail = np.log(np.maximum(1 - mass, 1e-12))
    return {"ids": ids, "logp": logp, "tail": tail}


def _union(ref, cand, span):
    """On each row split a side's tail uniformly over IDs only the other side reported.

    A token ID plus its row offset identifies a unique (position, token) pair. This
    avoids a vocabulary-sized array and a Python loop over millions of positions.
    """
    left, right = ref["ids"][span], cand["ids"][span]
    n, k = left.shape
    stride = int(max(left.max(), right.max())) + 1
    keys = np.column_stack((left, right)) + np.arange(n, dtype=np.int64)[:, None] * stride
    union, idx = np.unique(keys.ravel(), return_inverse=True)
    idx = idx.reshape(n, 2 * k)
    pos = union // stride
    missing = np.maximum(np.bincount(pos) - k, 1)

    def probabilities(side, indices):
        p = (np.exp(side["tail"][span]) / missing)[pos]
        p[indices] = np.exp(side["logp"][span].astype(np.float64))
        p = np.maximum(p, np.finfo(np.float64).tiny)
        return p / np.bincount(pos, weights=p)[pos]

    return pos, probabilities(ref, idx[:, :k]), probabilities(cand, idx[:, k:])


def _stable_kl(p, q, log_ratio):
    """Sum p log(p/q) - p + q, avoiding cancellation near equality and exp overflow."""
    d = log_ratio.copy()
    near = np.abs(d) < 0.5
    d[near] = np.log1p((p[near] - q[near]) / q[near])
    # Use the larger of p and q as the multiplier, so exp's argument is nonpositive.
    positive = d >= 0
    a, b = d[positive], d[~positive]
    return (p[positive] * (a + np.expm1(-a))).sum() + (
        q[~positive] * (b * np.exp(b) - np.expm1(b))
    ).sum()


def _target_nll(side, targets, vocab):
    """Use unnormalized top-k logprobs, not the KL support union, for teacher likelihood."""
    ids = side["ids"]
    k = ids.shape[1]
    if k > vocab or ids.min() < 0 or ids.max() >= vocab:
        raise ValueError("top-k or token ID outside vocabulary")
    loss = math.log(max(1, vocab - k)) - side["tail"].astype(np.float64)
    hit = np.zeros(len(targets), dtype=bool)
    for start in range(0, len(targets), 256):
        span = slice(start, start + 256)
        rows, cols = np.nonzero(ids[span] == targets[span, None])
        rows += start
        loss[rows] = -side["logp"][rows, cols]
        hit[rows] = True
    if k == vocab and not hit.all():
        raise ValueError("target absent from a full-vocabulary row")
    return loss, hit


def _perplexities(scores):
    for field in NLL_FIELDS:
        if field in scores:
            nll = scores[field]
            scores[field.replace("nll", "ppl")] = (
                math.exp(nll) if nll is not None and nll <= math.log(np.finfo(float).max) else None
            )
    return scores


def score_sample(ref, cand, targets=None, vocab=None):
    """Compare predicted positions. If supplied, targets is the full unshifted input_ids."""
    shape = ref["ids"].shape
    for side in (ref, cand):
        if (
            side["ids"].shape != shape
            or side["logp"].shape != shape
            or side["tail"].shape != (shape[0],)
            or not shape[0]
        ):
            raise ValueError("inconsistent reference/candidate position count or top-k")
    count = shape[0]
    flip = (ref["ids"][:, 0] != cand["ids"][:, 0]).astype(np.float64)
    entropy = np.empty(count)
    fkl = stable = rkl = jsd = 0.0
    for start in range(0, count, 256):
        span = slice(start, start + 256)
        pos, p, q = _union(ref, cand, span)
        lp, lq, lm = np.log(p), np.log(q), np.log((p + q) / 2)
        fkl += (p * (lp - lq)).sum()
        stable += _stable_kl(p, q, lp - lq)
        rkl += (q * (lq - lp)).sum()
        jsd += (p * (lp - lm) + q * (lq - lm)).sum() / 2
        entropy[span] = np.bincount(pos, weights=-p * lp)
    if not np.isfinite(entropy).all() or entropy.sum() <= 0:
        raise ValueError("undefined entropy-weighted flip: check reference logprobs and k")
    scores = {
        "positions": count,
        "fkl": max(float(fkl / count), 0.0),
        "fkl_stable": float(stable / count),
        "rkl": max(float(rkl / count), 0.0),
        "jsd": max(float(jsd / count), 0.0),
        "top1_flip": float(flip.mean()),
        "ent_w_top1_flip": float(np.average(flip, weights=entropy)),
        "ent_ref": float(entropy.mean()),
        "ref_tail": float(np.exp(ref["tail"]).mean()),
        "cand_tail": float(np.exp(cand["tail"]).mean()),
    }
    scores["fkl_formula_err"] = abs(scores["fkl"] - scores["fkl_stable"])
    if targets is None:
        return scores
    tokens = np.asarray(targets)
    if (
        tokens.shape != (count + 1,)
        or tokens.dtype.kind not in "iu"
        or type(vocab) is not int
        or tokens.min() < 0
        or tokens.max() >= vocab
    ):
        raise ValueError("expected full input_ids aligned with predicted positions and vocab")
    # topk_arrays already removed prompt_logprobs[0]. Row zero predicts input_ids[1].
    r, r_hit = _target_nll(ref, tokens[1:], vocab)
    c, c_hit = _target_nll(cand, tokens[1:], vocab)
    covered = r_hit & c_hit
    n = int(covered.sum())
    scores.update(
        nll=float(c.mean()),
        nll_ref=float(r.mean()),
        nll_cov=float(c[covered].mean()) if n else None,
        nll_ref_cov=float(r[covered].mean()) if n else None,
        dnll=float((c[covered] - r[covered]).mean()) if n else None,
        target_in_topk=float(r_hit.mean()),
        coverage=n / count,
        covered_positions=n,
    )
    return _perplexities(scores)


def mean_metrics(rows):
    """Macro-average examples; zero-coverage examples have no covered NLL, not zero loss."""
    result = {}
    for key in rows[0]:
        if key in ("id", "source", "positions", "covered_positions") or key.startswith("ppl"):
            continue
        values = [row[key] for row in rows if row.get(key) is not None]
        result[key] = float(np.mean(values)) if values else None
    if "coverage" in result:
        result["covered_samples"] = sum(row["coverage"] > 0 for row in rows)
    return _perplexities(result)


def summarize(samples):
    """One vote per example. Keep unrounded scores for paired tests."""
    if not samples:
        raise ValueError("no scores")

    result = {"mean": mean_metrics(samples)}
    for source in sorted({s["source"] for s in samples}):
        result[f"mean_{source}"] = mean_metrics([s for s in samples if s["source"] == source])
    return result
