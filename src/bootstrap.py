"""BCa (bias-corrected and accelerated) bootstrap confidence intervals.

Generic statistical utility -- operates on any 1-D array of per-trade values
(R-multiples, $ pnl, etc.) and any scalar statistic function.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy import stats


def profit_factor_stat(R: np.ndarray) -> float:
    gp = R[R > 0].sum()
    gl = -R[R <= 0].sum()
    return float(gp / gl) if gl else float("inf")


def expectancy_stat(R: np.ndarray) -> float:
    return float(R.mean())


def win_rate_stat(R: np.ndarray) -> float:
    return float((R > 0).mean())


def bca_bootstrap_ci(data: np.ndarray, statistic: Callable[[np.ndarray], float],
                      n_boot: int = 10000, alpha: float = 0.05,
                      seed: Optional[int] = None) -> dict:
    """BCa bootstrap CI for `statistic` evaluated over `data`.

    Returns {"point", "lo", "hi", "n_boot", "confidence"}. Falls back to a
    degenerate (point==lo==hi) interval when there isn't enough data to
    resample meaningfully.
    """
    data = np.asarray(data, dtype=float)
    n = len(data)
    theta_hat = statistic(data)
    degenerate = {"point": theta_hat, "lo": theta_hat, "hi": theta_hat,
                  "n_boot": 0, "confidence": 1 - alpha}
    if n < 2 or not np.isfinite(theta_hat):
        return degenerate

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_stats = np.array([statistic(data[row]) for row in idx])
    boot_stats = boot_stats[np.isfinite(boot_stats)]
    if len(boot_stats) < 2:
        return {**degenerate, "n_boot": int(len(boot_stats))}

    # Bias correction: how far theta_hat sits inside its own bootstrap distribution.
    prop_less = float(np.clip(np.mean(boot_stats < theta_hat), 1e-6, 1 - 1e-6))
    z0 = stats.norm.ppf(prop_less)

    # Acceleration via jackknife (leave-one-out) skewness of the statistic.
    jk = np.array([statistic(np.delete(data, i)) for i in range(n)])
    jk_mean = jk.mean()
    num = np.sum((jk_mean - jk) ** 3)
    den = 6.0 * (np.sum((jk_mean - jk) ** 2) ** 1.5)
    a = float(num / den) if den else 0.0

    def adjusted_percentile(z: float) -> float:
        return float(stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) * 100)

    z_lo, z_hi = stats.norm.ppf(alpha / 2), stats.norm.ppf(1 - alpha / 2)
    lo_pct = np.clip(adjusted_percentile(z_lo), 0.1, 99.9)
    hi_pct = np.clip(adjusted_percentile(z_hi), 0.1, 99.9)
    lo, hi = np.percentile(boot_stats, [lo_pct, hi_pct])

    return {"point": float(theta_hat), "lo": float(lo), "hi": float(hi),
            "n_boot": int(len(boot_stats)), "confidence": 1 - alpha}
