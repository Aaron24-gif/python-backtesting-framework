"""Synchronized mark-to-market book accounting (contract 5).

Equity is marked every minute on one common clock with the positions actually open at that
minute. Drawdown is peak-to-trough of that marked equity. Summing each trade's own worst
excursion as if they were simultaneous is NOT a drawdown and is deliberately not offered.
Exposure limits are enforced before a fill: an order that would breach the cap is rejected.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Position:
    side: int
    size: float          # units
    entry_i: int         # minute index on the common clock where exposure starts
    exit_i: int          # minute index where exposure ends (exit price applies here)
    entry_px: float
    exit_px: float


def mtm_equity(n: int, positions: list[Position], mark_long: np.ndarray, mark_short: np.ndarray,
               start_equity: float = 0.0) -> np.ndarray:
    """Equity per minute. Longs mark at `mark_long` (bid close), shorts at `mark_short`
    (ask close); realized at the exit price from exit_i onward."""
    eq = np.full(n, start_equity, float)
    for p in positions:
        a, e = p.entry_i, p.exit_i
        mark = mark_long if p.side > 0 else mark_short
        if e > a:
            eq[a:e] += p.side * p.size * (mark[a:e] - p.entry_px)
        eq[e:] += p.side * p.size * (p.exit_px - p.entry_px)
    return eq


def drawdown(eq: np.ndarray) -> dict:
    peak = np.maximum.accumulate(eq)
    dd = peak - eq
    j = int(np.argmax(dd))
    i = int(np.argmax(eq[: j + 1])) if j > 0 else 0
    rec = np.nonzero(eq[j:] >= peak[j])[0]
    dur = int(rec[0]) + (j - i) if len(rec) else len(eq) - 1 - i
    return dict(max_dd=float(dd[j]), peak_i=i, trough_i=j, duration=dur, recovered=bool(len(rec)))


class ExposureLimit:
    """Gross notional cap as a multiple of equity, checked BEFORE each fill."""

    def __init__(self, max_leverage: float):
        self.max_leverage = max_leverage
        self.open: list[tuple[int, float]] = []   # (exit_i, notional)

    def try_open(self, now_i: int, exit_i: int, notional: float, equity: float) -> bool:
        self.open = [(e, v) for e, v in self.open if e > now_i]
        gross = sum(v for _, v in self.open) + abs(notional)
        if equity <= 0 or gross > self.max_leverage * equity + 1e-9:
            return False
        self.open.append((exit_i, abs(notional)))
        return True


def daily_pnl(eq: np.ndarray, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P&L per day from the marked equity (last mark of the day minus previous day's last)."""
    ud, last = np.unique(day[::-1], return_index=True)
    last = len(day) - 1 - last
    order = np.argsort(ud)
    ud, last = ud[order], last[order]
    end = eq[last]
    return ud, np.diff(np.r_[eq[0] if len(eq) else 0.0, end])
