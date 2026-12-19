"""Entropy measurements with their degenerate cases made explicit.

`shannon_fixed_edges` bins a window with edges fixed OUTSIDE the window (e.g. from an
earlier calibration period). Estimating quintile edges from the very window being scored
(the historical sleeve4 construction, kept in `legacy/`) forces equal counts and returns
exactly 1 for any window of distinct values: it measures ties, not predictability.

Ordinal (permutation) entropy is a different statistic and is unaffected by that defect.
Ties are resolved by first occurrence; the tie share is returned so it can be reported.
"""
from __future__ import annotations

from itertools import permutations
from math import factorial

import numpy as np


def shannon_fixed_edges(x: np.ndarray, edges: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    k = len(edges) + 1
    if len(x) == 0:
        return np.nan
    cnt = np.bincount(np.searchsorted(edges, x, side="right"), minlength=k).astype(float)
    p = cnt[cnt > 0] / cnt.sum()
    return float(-(p * np.log(p)).sum() / np.log(k))


def perm_entropy(x: np.ndarray, order: int = 3, delay: int = 1) -> tuple[float, float]:
    """(normalized permutation entropy, share of patterns containing ties)."""
    x = np.asarray(x, float)
    n = len(x) - (order - 1) * delay
    if n <= 0:
        return np.nan, np.nan
    idx = {p: i for i, p in enumerate(permutations(range(order)))}
    cnt = np.zeros(len(idx))
    ties = 0
    for i in range(n):
        w = x[i: i + order * delay: delay]
        if len(np.unique(w)) < order:
            ties += 1
        cnt[idx[tuple(np.argsort(w, kind="stable"))]] += 1
    p = cnt[cnt > 0] / n
    return float(-(p * np.log(p)).sum() / np.log(factorial(order))), ties / n
