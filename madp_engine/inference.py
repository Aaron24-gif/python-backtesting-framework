"""Inference with an independent scalar reference beside every optimized path (contract 5).

Grouped Welch statistics for a family of categorical states share one outcome vector. The
packed fast path stacks the codes of all families as columns of an (n_events, n_families)
matrix and flattens it ROW-major, so every flattened position must carry the outcome of
its own ROW: weights are `np.repeat(y, n_families)`. (The historical geometry code used
`np.tile`, which pairs family f of event i with outcome (n_fam*i + f) mod n.)

A code of -1 marks a missing state and is excluded from that family only.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- grouped stats
def group_stats_scalar(codes: np.ndarray, y: np.ndarray, K: list[int]):
    """Reference: explicit loops. codes (n, F) with per-family LOCAL state ids in [0, K_f)."""
    n, F = codes.shape
    out = []
    for f in range(F):
        rows = []
        for s in range(K[f]):
            cnt = tot = tot2 = 0.0
            for i in range(n):
                if codes[i, f] == s:
                    cnt += 1
                    tot += y[i]
                    tot2 += y[i] * y[i]
            rows.append((cnt, tot, tot2))
        out.append(np.array(rows))
    return out  # list over families of (K_f, 3) arrays: n, sum, sumsq


def group_stats_packed(codes: np.ndarray, y: np.ndarray, K: list[int]):
    """Optimized path: one bincount over all families with per-family offsets."""
    n, F = codes.shape
    offs = np.concatenate([[0], np.cumsum(K)[:-1]])
    packed = np.where(codes >= 0, codes + offs[None, :], -1)
    flat = packed.ravel()                  # row-major: event-major, family-minor
    w = np.repeat(y, F)                    # outcome of the SAME event for every family
    keep = flat >= 0
    NS = int(np.sum(K))
    cnt = np.bincount(flat[keep], minlength=NS).astype(float)
    tot = np.bincount(flat[keep], weights=w[keep], minlength=NS)
    tot2 = np.bincount(flat[keep], weights=(w * w)[keep], minlength=NS)
    return [np.stack([cnt[o:o + k], tot[o:o + k], tot2[o:o + k]], 1) for o, k in zip(offs, K)]


def welch_from_stats(st: np.ndarray, fam_n: float, fam_tot: float, fam_tot2: float, min_n: int):
    """Welch t of each state vs the complement WITHIN the family's non-missing rows."""
    na, sa, sa2 = st[:, 0], st[:, 1], st[:, 2]
    nb, sb, sb2 = fam_n - na, fam_tot - sa, fam_tot2 - sa2
    with np.errstate(divide="ignore", invalid="ignore"):
        ma, mb = sa / na, sb / nb
        va = (sa2 - na * ma ** 2) / (na - 1)
        vb = (sb2 - nb * mb ** 2) / (nb - 1)
        t = (ma - mb) / np.sqrt(va / na + vb / nb)
    t[(na < min_n) | (nb < min_n)] = np.nan
    return t


def family_t(codes: np.ndarray, Y: np.ndarray, K: list[int], min_n: int, packed: bool = True):
    """t for every (family, state, outcome column). Y is (n, J). Returns (sum K, J)."""
    fn = group_stats_packed if packed else group_stats_scalar
    cols = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        st = fn(codes, y, K)
        parts = []
        for f, s in enumerate(st):
            m = codes[:, f] >= 0
            parts.append(welch_from_stats(s, m.sum(), y[m].sum(), (y[m] ** 2).sum(), min_n))
        cols.append(np.concatenate(parts))
    return np.stack(cols, 1)


def max_stat_null(codes: np.ndarray, Y: np.ndarray, K: list[int], min_n: int, nperm: int,
                  kind: str, seed: int, packed: bool = True) -> np.ndarray:
    """Westfall-Young max |t| null. Rows of `codes` move together (shift or permutation);
    the outcome matrix stays fixed, so every family sees the same displaced alignment."""
    rng = np.random.default_rng(seed)
    n = codes.shape[0]
    mx = np.empty(nperm)
    for b in range(nperm):
        if kind == "shift":
            cc = np.roll(codes, int(rng.integers(1, n - 1)), axis=0)
        elif kind == "perm":
            cc = codes[rng.permutation(n)]
        else:
            raise ValueError(kind)
        t = family_t(cc, Y, K, min_n, packed)
        mx[b] = np.nanmax(np.abs(t))
    return mx


# --------------------------------------------------------------------------- dependence
def week_block_bootstrap(x: np.ndarray, week: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """Resample whole calendar weeks with replacement; returns `reps` bootstrap means.
    The returned length IS the repetition count actually used."""
    rng = np.random.default_rng(seed)
    uw, inv = np.unique(week, return_inverse=True)
    sums = np.bincount(inv, weights=x)
    cnts = np.bincount(inv).astype(float)
    W = len(uw)
    draws = rng.integers(0, W, size=(reps, W))
    out = sums[draws].sum(1) / cnts[draws].sum(1)
    assert len(out) == reps
    return out


def nw_t(x: np.ndarray, lags: int | None = None) -> float:
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100) ** (2 / 9)))
    u = x - x.mean()
    s = u @ u / n
    for L in range(1, lags + 1):
        s += 2 * (1 - L / (lags + 1)) * (u[L:] @ u[:-L]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan


def cluster_t(x: np.ndarray, cluster: np.ndarray) -> float:
    """t of the mean with cluster-robust variance (e.g. correlated index trades on one day)."""
    x = np.asarray(x, float)
    u = x - x.mean()
    _, inv = np.unique(cluster, return_inverse=True)
    g = np.bincount(inv, weights=u)
    G, n = len(g), len(x)
    v = (G / (G - 1)) * (g @ g) / n ** 2
    return float(x.mean() / np.sqrt(v)) if v > 0 else np.nan


def holm(p: dict) -> dict:
    keys = sorted(p, key=lambda k: p[k])
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def placebo_percentile(real: float, placebo: np.ndarray) -> float:
    """Percentile of the real statistic inside a distributional matched placebo."""
    placebo = np.asarray(placebo, float)
    return float((placebo < real).mean() * 100 + (placebo == real).mean() * 50)
