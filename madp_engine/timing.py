"""Information timing (contract 2).

Every decision stores: source interval, closure time, availability, first executable bar,
order activation and fill. Higher-timeframe values exist only at their bar's CLOSE, and only
when the bar is complete enough. Labels that run past the data are UNAVAILABLE, never timeouts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bars import MINUTE, Bars


@dataclass(frozen=True)
class Decision:
    src_start: int          # epoch s, first minute of the source interval
    src_end: int            # epoch s, END of the source interval (= availability)
    available: int          # earliest instant the information exists
    exec_idx: int           # first bar index whose OPEN is executable (-1 if none)


def htf_bars(b: Bars, period_min: int, min_frac: float = 0.8):
    """Aggregate M1 into HTF bars aligned to multiples of `period_min` on b.t.

    Returns dict with start, close_time (start + period), o/h/l/c, m1 count and `complete`.
    The value of a HTF bar may be used only at or after close_time and only if complete."""
    P = period_min * MINUTE
    key = b.t // P
    uk, first = np.unique(key, return_index=True)
    last = np.r_[first[1:], b.n] - 1
    hi = np.maximum.reduceat(b.h, first)
    lo = np.minimum.reduceat(b.l, first)
    cnt = last - first + 1
    return dict(start=uk * P, close_time=uk * P + P, o=b.o[first], h=hi, l=lo, c=b.c[last],
                count=cnt, complete=cnt >= min_frac * period_min)


def latest_closed(close_time: np.ndarray, complete: np.ndarray, now: int) -> int:
    """Index of the latest HTF bar closed at or before `now` and complete; -1 if none."""
    ok = np.nonzero((close_time <= now) & complete)[0]
    return int(ok[-1]) if len(ok) else -1


def first_exec_after(b: Bars, available: int, session_end: int | None = None, max_wait: int = 5 * MINUTE) -> int:
    """First bar whose START is >= availability (its open is the first executable quote).

    Returns -1 if that bar is past the session end or older quotes are stale (> max_wait)."""
    i = int(np.searchsorted(b.t, available, side="left"))
    if i >= b.n:
        return -1
    if session_end is not None and b.t[i] >= session_end:
        return -1
    if b.t[i] - available > max_wait:
        return -1
    return i


def barrier_label(b: Bars, i0: int, up: float, dn: float, horizon: int) -> str:
    """First-touch label from bar i0 (inclusive) with adverse-first ties.

    Returns 'up', 'dn', 'timeout' (horizon complete with no touch) or 'unavailable'
    (data ends before the horizon completes)."""
    end = i0 + horizon
    if end > b.n:
        # check the bars we do have: a touch is still a valid label
        for j in range(i0, b.n):
            if b.l[j] <= dn:
                return "dn"
            if b.h[j] >= up:
                return "up"
        return "unavailable"
    for j in range(i0, end):
        if b.l[j] <= dn:
            return "dn"
        if b.h[j] >= up:
            return "up"
    return "timeout"


def assert_causal(fn, b: Bars, cut: int, perturb_seed: int = 0):
    """Run `fn(bars) -> sequence of decisions keyed by bar index` on the original bars and on
    a copy whose bars at index >= cut are randomly perturbed. Decisions before `cut` must be
    identical. Raises AssertionError otherwise."""
    rng = np.random.default_rng(perturb_seed)
    b2 = b.slice(0, b.n)
    k = slice(cut, b.n)
    noise = rng.normal(0, 5 * np.nanmedian(np.abs(np.diff(b.c))) + 1e-9, b.n - cut)
    b2.o = b2.o.copy(); b2.h = b2.h.copy(); b2.l = b2.l.copy(); b2.c = b2.c.copy()
    b2.o[k] += noise; b2.c[k] += noise[::-1]
    b2.h[k] = np.maximum.reduce([b2.h[k] + np.abs(noise), b2.o[k], b2.c[k]])
    b2.l[k] = np.minimum.reduce([b2.l[k] - np.abs(noise), b2.o[k], b2.c[k]])
    d1 = {i: v for i, v in fn(b).items() if i < cut}
    d2 = {i: v for i, v in fn(b2).items() if i < cut}
    assert d1 == d2, f"future perturbation changed {len(set(d1.items()) ^ set(d2.items()))} earlier decisions"
