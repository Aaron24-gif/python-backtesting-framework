"""Minute-bar container and validation (contract 1: data and clock).

A `Bars` object holds BID OHLC per minute plus the recorded bar spread in price units.
ask = bid + spread is a *scenario*: the bar spread is not known to be the spread at every
instant of the minute. Missing minutes are absent rows, never flat rows.

Spread semantics are explicit:
- NaN        -> unknown spread (cannot price the trade without an assumption)
- 0.0        -> meaning depends on `zero_spread` ("unknown" for TG exports, "genuine" for a
                verified Raw account). With "unknown", zeros are treated exactly like NaN.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MINUTE = 60


class DataError(ValueError):
    """Raised when bars violate the data contract. Never silently repaired."""


@dataclass
class Bars:
    t: np.ndarray            # int64 epoch seconds of minute START, strictly increasing
    o: np.ndarray            # bid open
    h: np.ndarray            # bid high
    l: np.ndarray            # bid low
    c: np.ndarray            # bid close
    sp: np.ndarray           # bar spread, price units (NaN = unknown)
    zero_spread: str = "unknown"   # "unknown" | "genuine"
    tz: str = "UTC"                # clock of `t`: "UTC" or "America/New_York-wall"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        for k in ("t", "o", "h", "l", "c", "sp"):
            setattr(self, k, np.asarray(getattr(self, k)))
        self.t = self.t.astype(np.int64)
        for k in ("o", "h", "l", "c", "sp"):
            setattr(self, k, getattr(self, k).astype(float))
        if self.zero_spread not in ("unknown", "genuine"):
            raise DataError(f"zero_spread must be 'unknown' or 'genuine', got {self.zero_spread!r}")

    @property
    def n(self) -> int:
        return len(self.t)

    def spread_known(self) -> np.ndarray:
        """Boolean mask of bars whose spread is known under the declared semantics."""
        ok = np.isfinite(self.sp)
        if self.zero_spread == "unknown":
            ok &= self.sp > 0
        return ok

    def ask(self, px: np.ndarray | float, i) -> np.ndarray:
        return np.asarray(px) + self.sp[i]

    def slice(self, a: int, b: int) -> "Bars":
        return Bars(self.t[a:b], self.o[a:b], self.h[a:b], self.l[a:b], self.c[a:b],
                    self.sp[a:b], self.zero_spread, self.tz, dict(self.meta))


def validate(b: Bars, *, max_rel_jump: float = 0.2, stale_run: int = 30,
             spread_rel_bounds: tuple[float, float] | None = None) -> dict:
    """Check ordering, duplicates, OHLC consistency, price bounds, stale runs and spread scale.

    Hard violations raise DataError. Soft findings are returned as counts so they can be
    reported against a calendar denominator before anything is excluded.
    """
    t = b.t
    if b.n == 0:
        raise DataError("empty bar set")
    if np.any(t % MINUTE != 0):
        raise DataError("timestamps are not minute-aligned")
    d = np.diff(t)
    if np.any(d == 0):
        raise DataError(f"duplicate timestamps: {int((d == 0).sum())}")
    if np.any(d < 0):
        raise DataError(f"timestamps not increasing at {int((d < 0).sum())} places")
    px = np.stack([b.o, b.h, b.l, b.c])
    if not np.all(np.isfinite(px)):
        raise DataError("non-finite bid price")
    if np.any(px <= 0):
        raise DataError("non-positive bid price")
    if np.any(b.h < np.maximum(b.o, b.c) - 1e-12) or np.any(b.l > np.minimum(b.o, b.c) + 1e-12):
        raise DataError("dislocated bar: high/low do not bound open/close")
    rel = np.abs(np.diff(b.c)) / b.c[:-1]
    jumps = int((rel > max_rel_jump).sum())
    if jumps:
        raise DataError(f"{jumps} close-to-close jumps above {max_rel_jump:.0%} (unit fault or bad print)")
    if np.any(np.isfinite(b.sp) & (b.sp < 0)):
        raise DataError("negative spread")
    known = b.spread_known()
    if spread_rel_bounds is not None and known.any():
        med = float(np.median(b.sp[known] / b.c[known]))
        lo, hi = spread_rel_bounds
        if not lo <= med <= hi:
            raise DataError(f"median relative spread {med:.3g} outside declared bounds {spread_rel_bounds}"
                            " (point-unit fault?)")
    flat = (b.o == b.h) & (b.h == b.l) & (b.l == b.c)
    # longest run of identical closes = stale quote candidate
    same = np.concatenate([[False], np.diff(b.c) == 0])
    run = best = 0
    for s in same:
        run = run + 1 if s else 0
        best = max(best, run)
    gaps = d[d > MINUTE]
    return dict(rows=int(b.n), missing_minute_gaps=int(len(gaps)),
                missing_minutes=int(((gaps // MINUTE) - 1).sum()) if len(gaps) else 0,
                flat_bars=int(flat.sum()), longest_identical_close_run=int(best),
                stale_flag=bool(best >= stale_run), spread_unknown=int((~known).sum()),
                spread_zero=int((b.sp == 0).sum()))


def from_dict(z: dict, **kw) -> Bars:
    return Bars(z["t"], z["o"], z["h"], z["l"], z["c"], z["sp"], **kw)
