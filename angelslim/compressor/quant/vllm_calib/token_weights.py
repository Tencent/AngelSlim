# SPDX-License-Identifier: Apache-2.0
"""Next-token scores and their alignment to chunked vLLM prefills."""

import math

import torch

TOKEN_WEIGHT_MODES = ("off", "entropy", "high_entropy", "fisher", "margin")


def prompt_scores(prompt_logprobs, vocab_size, mode, k, temperature=1.0):
    """Input row t predicts token t+1. vLLM may also report a target outside the top k."""
    scores = []
    for row in prompt_logprobs[1:]:
        if not row:
            raise ValueError("missing prompt logprobs")
        top = sorted((item.logprob for item in row.values()), reverse=True)[:k]
        if not math.isfinite(top[0]) or any(math.isnan(lp) or lp > 0 for lp in top):
            raise ValueError("invalid prompt logprobs")
        if mode == "margin":
            if len(top) < 2:
                raise ValueError("margin requires two logprobs")
            scores.append(math.exp((top[1] - top[0]) / temperature))
            continue
        probs = [math.exp(lp) for lp in top]
        # Spread the unreported probability uniformly over the remaining vocabulary.
        tail = max(0.0, 1 - sum(probs)) if len(top) < vocab_size else 0.0
        spread = max(1, vocab_size - len(top))
        if mode == "fisher":
            score = 1 - sum(p * p for p in probs) - tail * tail / spread
        else:
            score = -sum(p * math.log(p) for p in probs if p)
            if tail:
                score += tail * math.log(spread / tail)
        scores.append(max(0.0, score))
    return torch.tensor(scores, dtype=torch.float64)


def weights_from_scores(scores, mode, floor=0.25, power=1.0, window=0):
    """Use a corpus-wide entropy reference and normalize once across prompts."""
    ref = 1.0
    if mode in ("entropy", "high_entropy") and any(s.numel() for s in scores):
        ref = float(torch.quantile(torch.cat(scores), 0.9))
    weights = []
    for s in scores:
        if window > 1:
            sums = torch.nn.functional.pad(s.cumsum(0), (1, 0))
            lo = torch.arange(s.numel())
            hi = (lo + window).clamp_max(s.numel())
            s = (sums[hi] - sums[lo]) / (hi - lo)
        value = (s / ref).clamp(0, 1) if ref else torch.ones_like(s)
        if mode == "entropy":
            value = 1 - value
        weights.append(floor + (1 - floor) * value.pow(power))
    flat = torch.cat(weights)
    mean = float(flat.mean()) if flat.numel() else 0.0
    if not math.isfinite(mean):
        raise ValueError("non-finite token weights")
    # The final row has no prompt target and must not enter the window or the mean.
    return [
        torch.nn.functional.pad(
            (w / mean if mean else torch.ones_like(w)).float(), (0, 1), value=1
        )
        for w in weights
    ]


class TokenWeights:
    """Match a single sequence's prefill chunks to the scoring pass on each worker."""

    def __init__(self, ids, weights):
        self.ids = ids
        self.weights = weights
        self.index = -1
        self.offset = 0
        self.current = None

    def __call__(self, model, args, kwargs):
        self.current = None
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        if not isinstance(positions, torch.Tensor):
            raise ValueError("token weighting requires positions")
        # Multi-axis rotary coordinates are not absolute token offsets.
        multi = positions.ndim == 2 and positions.shape[0] > 1
        pos = (positions[0] if multi else positions.flatten()).cpu()
        if not pos.numel():
            return
        if pos[0] == 0:
            if self.index >= 0 and self.offset != len(self.ids[self.index]):
                raise ValueError("incomplete prompt before position reset")
            self.index += 1
            self.offset = 0
        if not 0 <= self.index < len(self.ids):
            raise ValueError("unexpected prompt during token weighting")
        ids = self.ids[self.index]
        if self.offset == len(ids) and (multi or pos[0] >= self.offset):
            # MTP decoding gets one unit of mass per token, split across its routes as usual.
            self.current = torch.ones(pos.numel(), device=positions.device)
            return
        end = self.offset + pos.numel()
        if end > len(ids) or (not multi and not torch.equal(pos, torch.arange(self.offset, end))):
            raise ValueError("prompt positions do not match token weights")
        inputs = kwargs.get("input_ids", args[0] if args else None)
        if inputs is not None and not torch.equal(inputs.flatten().cpu(), ids[self.offset : end]):
            raise ValueError("prompt tokens changed or reordered during calibration")
        self.current = self.weights[self.index][self.offset : end].to(positions.device)
        self.offset = end

    def clear(self, model, args, output):
        self.current = None  # Never apply trunk labels to the draft.

    def check_complete(self):
        if self.index != len(self.ids) - 1 or self.offset != len(self.ids[-1]):
            raise ValueError("incomplete token-weighted prefill")
