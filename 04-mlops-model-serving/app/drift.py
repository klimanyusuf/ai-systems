"""Population Stability Index (PSI) for feature drift.

Rule of thumb: < 0.1 stable, 0.1-0.2 watch, > 0.2 retrain or investigate.
"""
from __future__ import annotations

import bisect
import math


def _cutpoints(reference: list[float], bins: int) -> list[float]:
    s = sorted(reference)
    cuts = []
    for i in range(1, bins):
        c = s[int(i * len(s) / bins)]
        if not cuts or c > cuts[-1]:
            cuts.append(c)
    return cuts


def psi(reference: list[float], current: list[float], bins: int = 10) -> float:
    if not reference or not current:
        return 0.0
    cuts = _cutpoints(reference, bins)
    n_bins = len(cuts) + 1
    eps = 1e-4

    def proportions(values: list[float]) -> list[float]:
        counts = [0] * n_bins
        for v in values:
            counts[bisect.bisect_right(cuts, v)] += 1
        return [max(c / len(values), eps) for c in counts]

    ref_p, cur_p = proportions(reference), proportions(current)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_p, cur_p))


def drift_status(score: float) -> str:
    if score > 0.2:
        return "alert"
    if score > 0.1:
        return "watch"
    return "stable"
