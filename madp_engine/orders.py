"""Order state machine and fills on M1 bid/ask paths (contract 3).

Conventions (defaults are the audit conventions; alternatives are reported, not chosen):

* Long trades enter at ASK and exit at BID; shorts enter at BID and exit at ASK.
  ask = bid + bar spread for every quote inside that bar (a scenario, flagged when unknown).
* Market order: fills at the executable OPEN of bar `activate + delay`.
* Stop entry: triggers when the entry-side quote reaches the level inside a bar. With
  delay 0 it fills at the level, or at the open if the open is already through the level
  (adverse gap). With delay k >= 1 it fills at the open of trigger bar + k. A delay that
  does not change the fill is a defect this module is built to avoid.
* Limit entry: triggers when the entry-side quote reaches the level; fills at the level
  (no assumed price improvement).
* Exposure starts at the fill. In the fill bar of an intrabar (resting) fill the order of
  events is unknown: the adverse extreme is assumed to come after the fill (stop taken,
  flagged) and a favourable extreme is NOT credited (flagged). The optimistic alternative
  is reported alongside.
* For every later bar: an open through the stop exits at that open (adverse gap, can be
  worse than -1R); an open through the target exits AT the target (targets are limits and
  are capped). If stop and target are both touched inside one bar, the stop is assumed
  first (adverse-first) and the bar is flagged ambiguous.
* A time exit closes at the executable OPEN of bar `exit_at`. Running out of data before
  an exit leaves the trade UNRESOLVED; it is never relabelled as a time exit.
* A missing minute between consecutive bars is flagged; the next available open is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bars import MINUTE, Bars

MARKET, STOP, LIMIT = "market", "stop", "limit"


class OrderError(ValueError):
    pass


@dataclass(frozen=True)
class Order:
    side: int                         # +1 long, -1 short
    kind: str                         # market | stop | limit
    activate: int                     # first bar index at which the order exists
    level: float | None = None        # trigger level for stop/limit (entry-side quote)
    expire: int | None = None         # last bar index (inclusive) on which it may trigger
    stop: float | None = None         # protective stop (exit-side quote); None = no stop
    target: float | None = None       # profit target (exit-side quote), limit semantics
    exit_at: int | None = None        # time exit at the open of this bar index
    delay: int = 0                    # bars of execution delay
    slip: float = 0.0                 # adverse price units on entry and on stop/time exits

    def check(self):
        if self.side not in (1, -1):
            raise OrderError("side must be +1 or -1")
        if self.kind not in (MARKET, STOP, LIMIT):
            raise OrderError(f"unknown order kind {self.kind!r}")
        if self.kind != MARKET and self.level is None:
            raise OrderError("stop/limit orders need a level")
        if self.delay < 0 or self.slip < 0:
            raise OrderError("delay and slip must be non-negative")


@dataclass
class Result:
    status: str                       # filled | no_fill | expired | invalid_bracket | spread_unknown
    side: int = 0
    trigger_idx: int = -1
    fill_idx: int = -1
    fill_px: float = np.nan           # executable fill INCLUDING slippage
    fill_px_noslip: float = np.nan
    fill_mid: float = np.nan
    exit_idx: int = -1
    exit_px: float = np.nan           # executable exit INCLUDING slippage
    exit_px_noslip: float = np.nan
    exit_mid: float = np.nan
    reason: str = ""                  # SL | TP | TIME | GAP_SL | UNRESOLVED
    risk: float = np.nan              # |fill_px - stop|, from the ACTUAL fill
    flags: list = field(default_factory=list)
    alt_exit_px: float = np.nan       # optimistic alternative where intrabar order is unknown
    alt_reason: str = ""

    @property
    def resolved(self) -> bool:
        return self.status == "filled" and self.reason != "UNRESOLVED"


def _entry_quote(b: Bars, side: int, i: int):
    """(open, high, low) of the entry-side quote in bar i."""
    if side > 0:  # buy at ask
        s = b.sp[i]
        return b.o[i] + s, b.h[i] + s, b.l[i] + s
    return b.o[i], b.h[i], b.l[i]


def _exit_quote(b: Bars, side: int, i: int):
    """(open, high, low) of the exit-side quote in bar i."""
    if side > 0:  # sell at bid
        return b.o[i], b.h[i], b.l[i]
    s = b.sp[i]
    return b.o[i] + s, b.h[i] + s, b.l[i] + s


def _mid(b: Bars, i: int, px_bid: float) -> float:
    return px_bid + 0.5 * b.sp[i]


def _trigger(b: Bars, o: Order) -> tuple[int, str]:
    """Index of the first bar that triggers a resting order, else (-1, status)."""
    last = b.n - 1 if o.expire is None else min(o.expire, b.n - 1)
    for i in range(o.activate, last + 1):
        eo, eh, el = _entry_quote(b, o.side, i)
        if o.kind == STOP:
            hit = eh >= o.level if o.side > 0 else el <= o.level
        else:  # LIMIT
            hit = el <= o.level if o.side > 0 else eh >= o.level
        if hit:
            return i, ""
    if o.expire is not None and o.expire <= b.n - 1:
        return -1, "expired"
    return -1, "no_fill"


LEGACY = {
    "L3_inert_delay": "resting-order delay accepted but ignored (cfd_batch20_v1/engine.py:213-226)",
    "L4_skip_fill_bar": "resting fills skip the fill bar entirely (framework.py:206-209)",
    "L5_gap_at_level": "stop exits at the level even when the open gaps through (gauntlet/core.py:124-136)",
    "L8_target_gap_at_open": "target exits at an open beyond the target (no limit cap)",
    "L9_fill_bar_stop_then_target": "resting fills scan the fill bar stop-first and CREDIT a fill-bar target "
                                    "(standalone runners, e.g. limit-entry scripts that loop from the fill minute)",
}


def simulate(b: Bars, o: Order, legacy: tuple = ()) -> Result:
    """Simulate one order. `legacy` names historical conventions to reproduce (forensics only)."""
    o.check()
    unknown = set(legacy) - set(LEGACY)
    if unknown:
        raise OrderError(f"unknown legacy convention(s): {sorted(unknown)}")
    delay = 0 if ("L3_inert_delay" in legacy and o.kind != MARKET) else o.delay
    side = o.side
    r = Result(status="no_fill", side=side)

    # ---------------- entry ----------------
    intrabar = False
    if o.kind == MARKET:
        f = o.activate + o.delay
        if f >= b.n:
            return r
        trig = o.activate
        eo, _, _ = _entry_quote(b, side, f)
        fill = eo
    else:
        trig, why = _trigger(b, o)
        if trig < 0:
            r.status = why
            return r
        if delay > 0:
            f = trig + delay
            if f >= b.n:
                r.status = "no_fill"
                r.trigger_idx = trig
                return r
            fill = _entry_quote(b, side, f)[0]
        else:
            f = trig
            eo = _entry_quote(b, side, f)[0]
            if o.kind == STOP:
                gapped = eo >= o.level if side > 0 else eo <= o.level
            else:
                gapped = eo <= o.level if side > 0 else eo >= o.level
            if gapped and o.kind == STOP:
                fill = eo                       # adverse gap through a stop entry
                r.flags.append("entry_gap")
            elif gapped:
                fill = o.level                  # limit: no assumed price improvement
                intrabar = False
            else:
                fill = o.level
                intrabar = True
    for k in (f, trig):
        if not (b.spread_known()[k]):
            r.status = "spread_unknown"
            r.trigger_idx, r.fill_idx = trig, f
            return r

    r.trigger_idx, r.fill_idx = trig, f
    r.fill_px_noslip = float(fill)
    r.fill_px = float(fill + side * o.slip)
    r.fill_mid = float(fill - side * 0.5 * b.sp[f])

    # ---------------- bracket validity (from the ACTUAL fill) ----------------
    if o.stop is not None:
        risk = (r.fill_px - o.stop) * side
        if not risk > 0:
            r.status = "invalid_bracket"
            r.flags.append("zero_or_inverted_risk")
            return r
        r.risk = float(risk)
    if o.target is not None and not (o.target - r.fill_px) * side > 0:
        r.status = "invalid_bracket"
        r.flags.append("target_not_beyond_fill")
        return r
    r.status = "filled"

    def close(j, px_noslip, reason, slip=True):
        r.exit_idx = j
        r.exit_px_noslip = float(px_noslip)
        r.exit_px = float(px_noslip - side * (o.slip if slip else 0.0))
        r.exit_mid = float(px_noslip + side * 0.5 * b.sp[j])
        r.reason = reason
        return r

    # ---------------- exits ----------------
    for j in range(f, b.n):
        if j > f and b.t[j] - b.t[j - 1] > MINUTE and "data_gap" not in r.flags:
            r.flags.append("data_gap")
        if o.exit_at is not None and j >= o.exit_at and j > f:
            xo = _exit_quote(b, side, j)[0]
            return close(j, xo, "TIME")
        xo, xh, xl = _exit_quote(b, side, j)
        adverse_ext = xl if side > 0 else xh
        fav_ext = xh if side > 0 else xl
        stop_hit = o.stop is not None and ((adverse_ext <= o.stop) if side > 0 else (adverse_ext >= o.stop))
        tgt_hit = o.target is not None and ((fav_ext >= o.target) if side > 0 else (fav_ext <= o.target))

        if j == f and intrabar and "L4_skip_fill_bar" in legacy:
            continue
        if j == f and intrabar and "L9_fill_bar_stop_then_target" in legacy:
            if stop_hit:
                return close(j, o.stop, "SL")
            if tgt_hit:
                r.flags.append("fill_bar_target_credited_legacy")
                return close(j, o.target, "TP", slip=False)
            continue
        if j == f and intrabar:
            # fill happened somewhere inside this bar: no ordering information
            if stop_hit:
                r.flags.append("fill_bar_stop_unordered")
                if tgt_hit:
                    r.flags.append("fill_bar_both_touched")
                r.alt_reason = "NOT_STOPPED_IN_FILL_BAR"
                return close(j, o.stop, "SL")
            if tgt_hit:
                r.flags.append("fill_bar_target_not_credited")
                r.alt_exit_px, r.alt_reason = float(o.target), "TP_IN_FILL_BAR"
            continue

        if True:  # whole bar is after the fill: the open is known first
            if o.stop is not None and ((xo <= o.stop) if side > 0 else (xo >= o.stop)):
                r.flags.append("stop_gap")
                return close(j, o.stop if "L5_gap_at_level" in legacy else xo, "GAP_SL")
            if o.target is not None and ((xo >= o.target) if side > 0 else (xo <= o.target)):
                r.flags.append("target_gap_capped")
                return close(j, xo if "L8_target_gap_at_open" in legacy else o.target, "TP", slip=False)
            if stop_hit and tgt_hit:
                r.flags.append("both_touched_adverse_first")
                r.alt_exit_px, r.alt_reason = float(o.target), "TP_IF_TARGET_FIRST"
                return close(j, o.stop, "SL")
            if stop_hit:
                return close(j, o.stop, "SL")
            if tgt_hit:
                return close(j, o.target, "TP", slip=False)
    r.reason = "UNRESOLVED"
    return r
