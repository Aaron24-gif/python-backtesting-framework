"""One-way ledger bounds for decisions that cannot be replayed (contract 8, wave 2).

A defect that can only touch an identifiable subset of trades (for example the trades dated in the US/EU DST-mismatch
weeks for a clock defect) is bounded from a published ledger, without prices:

* most favourable: every affected trade takes the ledger's best observed outcome, and k = n_affected extra trades at
  that outcome are added (the defect may also have suppressed setups);
* least favourable (for passes): every affected trade takes the worst observed outcome, and the k best unaffected
  trades are removed.

If the binding statistic still fails (or still passes) its gate at the bound, the defect cannot reverse the decision.
This is only valid when outcomes are capped (fixed targets, or time exits with a recorded range); the caller states
the gate. It does not cover sizing or portfolio-level gates.
"""
from __future__ import annotations

import numpy as np


def ledger_bound(R: np.ndarray, affected: np.ndarray, favourable: bool = True) -> dict:
    R = np.asarray(R, float)
    a = np.asarray(affected, bool)
    if R.shape != a.shape:
        raise ValueError("R and affected must have the same shape")
    if not np.isfinite(R).all():
        raise ValueError("ledger contains non-finite outcomes")
    k = int(a.sum())
    if favourable:
        ext = float(R.max())
        Rb = np.r_[np.where(a, ext, R), np.full(k, ext)]
    else:
        ext = float(R.min())
        rest = np.sort(R[~a])
        rest = rest[: max(len(rest) - k, 0)]
        Rb = np.r_[np.full(k, ext), rest]
    n = len(Rb)
    sd = Rb.std(ddof=1) if n > 1 else np.nan
    return dict(n=len(R), affected=k, extreme=ext, n_bound=n, mean=float(R.mean()), mean_bound=float(Rb.mean()),
                t_bound=float(Rb.mean() / (sd / np.sqrt(n))) if n > 1 and sd > 0 else float("nan"))
