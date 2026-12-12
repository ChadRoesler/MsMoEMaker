"""Gate temperature calibration - the Jev-flavoured bit of the router.

The gate's softmax probabilities are what eval, the dead-expert verdicts and
any reader treat as the router's confidence, and a freshly trained gate is
not honest about them: logits grow during training, so the reported
confidence runs hot. Temperature scaling fixes that with ONE scalar T fitted
on held-out mix rows. Because the gate is LINEAR (logits = W·x), scaling by
1/T is a plain weight rescale - W <- W / T - so the calibrated gate exports
to GGUF with no engine changes, no new tensors, no config keys. The same
architecture, honest probabilities.

THE TARGET IS DELIBERATELY BINARY. P = the softmax mass on the top-k experts
the gate chose; the outcome is whether the row's SOURCE expert is among
them. "Which expert wrote this" is the only ground truth the mix carries, so
that is what confidence is judged against - and it is the same question the
eval's routing mode asks, which keeps the train-time number comparable to
the eval-time one.

THE FIT IS PURE PYTHON ON PURPOSE. Scaling the logits does not change the
top-k ORDER, so the chosen set is fixed and the mass moves monotonically
with T - the calibration crossing is one-dimensional, found by bisection
over log T. No torch here means the scalar that comes out is reviewable by
eye and testable in the base install.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

LOG_T_RANGE = (-2.0, 2.0)
BISECT_STEPS = 40
# The top-k mass below which a token counts as "the gate was not sure".
# For top-2 over five experts, 0.6 means the two chosen experts genuinely
# split the decision; a confident gate sits at 0.8+.
UNCERTAIN_CONFIDENCE = 0.6


def _softmax(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    ex = [math.exp(x - m) for x in logits]
    s = sum(ex)
    return [e / s for e in ex]


def topk_mass(logits: Sequence[float], k: int) -> Tuple[float, List[int]]:
    """Softmax mass on the top-k experts, and which they are. Pure python."""
    order = sorted(range(len(logits)), key=lambda i: logits[i], reverse=True)
    w = _softmax(logits)
    chosen = order[:k]
    return sum(w[i] for i in chosen), chosen


def _rows_to_pairs(rows, k: int) -> List[Tuple[List[float], float]]:
    """(logits, outcome) where outcome = 1.0 when the source expert is in
    the top-k set. The set does not depend on T, so it is computed once."""
    pairs = []
    for logits, src in rows:
        _, chosen = topk_mass(logits, k)
        pairs.append((list(logits), 1.0 if src in chosen else 0.0))
    return pairs


def ece(rows, k: int, t: float = 1.0) -> float:
    """Mean |P_topk - outcome| at temperature t. The E in ECE."""
    pairs = _rows_to_pairs(rows, k)
    if not pairs:
        return 0.0
    err = 0.0
    for logits, outcome in pairs:
        mass, _ = topk_mass([x / t for x in logits], k)
        err += abs(mass - outcome)
    return err / len(pairs)


def fit_temperature(rows, k: int, lo: float = LOG_T_RANGE[0],
                    hi: float = LOG_T_RANGE[1],
                    steps: int = BISECT_STEPS) -> Tuple[float, float, float, int]:
    """Fit T so mean P_topk equals the mean hit rate, on `rows` of
    (logits, source_index). Returns (T, ece_before, ece_after, n_rows).

    Bisection over log T: mean mass is monotonically decreasing in log T and
    the outcome set is fixed, so the crossing is the calibration point. When
    the crossing lies outside the range the nearer end is returned - the
    gate was already calibrated or beyond reach, and the ECE numbers say
    which.
    """
    pairs = _rows_to_pairs(rows, k)
    if not pairs:
        raise ValueError("no rows to calibrate on")
    target = sum(outcome for _, outcome in pairs) / len(pairs)

    def mean_mass(log_t: float) -> float:
        t = math.exp(log_t)
        total = 0.0
        for logits, _outcome in pairs:
            m, _ = topk_mass([x / t for x in logits], k)
            total += m
        return total / len(pairs)

    if mean_mass(lo) - target <= 0.0:
        best = lo                    # hottest end still under-confident
    elif mean_mass(hi) - target >= 0.0:
        best = hi                    # coldest end still over-confident
    else:
        a, b = lo, hi
        for _ in range(steps):
            mid = (a + b) / 2
            if mean_mass(mid) - target >= 0.0:
                b = mid
            else:
                a = mid
        best = (a + b) / 2

    t = math.exp(best)
    return t, ece(rows, k, 1.0), ece(rows, k, t), len(pairs)


def _calibration_summary(pairs: Iterable[Tuple[float, float]]) -> dict:
    """Bucket (confidence, hit_rate) pairs into a report table.

    `pairs` are (mean gate confidence, mean hit rate) - one per probe
    source, or any other pairing of a reported probability with the outcome
    rate it claims. Returns ECE plus one row per confidence bucket, so a
    reader can see WHERE the gate is honest rather than one scalar hiding
    it. Lives here, in the pure module, so the eval harness and the tests
    share one copy of the bucketing.
    """
    pairs = [(float(c), float(h)) for c, h in pairs]
    n = len(pairs)
    bins = [(0.0, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9),
            (0.9, 1.0 + 1e-9)]
    bucket_rows = []
    for lo, hi in bins:
        sel = [p for p in pairs if lo <= p[0] < hi]
        if not sel:
            continue
        bucket_rows.append({
            "bucket": f"{lo:.1f}-{hi:.1f}",
            "n": len(sel),
            "mean_confidence": sum(c for c, _ in sel) / len(sel),
            "mean_hit_rate": sum(h for _, h in sel) / len(sel),
        })
    total_err = sum(abs(c - h) for c, h in pairs) / max(n, 1)
    return {"ece": total_err, "n": n, "buckets": bucket_rows}
