"""Order execution mechanics: fills, slippage, and OCO bracket resolution.

Strategy-agnostic: this module only knows how to turn a Signal into a filled
trade and then walk it forward to an exit. It has no opinion on why a signal
was generated -- that lives in strategy.py / strategies/*.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class Side(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class Signal:
    side: Side
    stop_ticks: float
    tp_ticks: float
    tag: str = ""
    breakeven_atr_mult: float = 0.0  # 0 disables breakeven


@dataclass
class CostModel:
    tick_size: float
    commission_per_roundturn_usd: float
    entry_slip_atr_factor: float
    entry_slip_min_ticks: float
    stop_slip_atr_factor: float
    stop_slip_min_ticks: float
    exit_slip_atr_factor: float
    exit_slip_min_ticks: float

    @classmethod
    def from_cfg(cls, cfg: dict) -> "CostModel":
        c = cfg["costs"]
        return cls(
            tick_size=float(cfg["instrument"]["tick_size"]),
            commission_per_roundturn_usd=float(c["commission_per_roundturn_usd"]),
            entry_slip_atr_factor=float(c["entry_slip_atr_factor"]),
            entry_slip_min_ticks=float(c["entry_slip_min_ticks"]),
            stop_slip_atr_factor=float(c["stop_slip_atr_factor"]),
            stop_slip_min_ticks=float(c["stop_slip_min_ticks"]),
            exit_slip_atr_factor=float(c["exit_slip_atr_factor"]),
            exit_slip_min_ticks=float(c["exit_slip_min_ticks"]),
        )

    def slip_ticks(self, atr_value: Optional[float], atr_factor: float, min_ticks: float) -> float:
        if atr_value is None or np.isnan(atr_value):
            return min_ticks
        return max(min_ticks, atr_factor * atr_value / self.tick_size)


def fill_at_next_open(open_: np.ndarray, n: int, signal_idx: int, side: Side,
                       costs: CostModel, atr_value: Optional[float]):
    """Fill at the open of the bar AFTER the signal bar.

    Causal by construction: a signal decided using bars[0..signal_idx] can only be
    acted on once bar signal_idx+1 actually opens -- the strategy never sees that
    bar's price when it produced the signal.
    """
    j = signal_idx + 1
    if j >= n:
        return -1, None
    slip = costs.slip_ticks(atr_value, costs.entry_slip_atr_factor, costs.entry_slip_min_ticks)
    slip_price = slip * costs.tick_size
    px = open_[j] + slip_price if side == Side.LONG else open_[j] - slip_price
    return j, px


def resolve_exit(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray,
                  atr: np.ndarray, n: int, fill_idx: int, fill_price: float, side: Side,
                  stop_price: float, tp_price: float, breakeven_atr_mult: float,
                  max_hold_bars: int, intrabar_method: str, costs: CostModel):
    """Walk forward from the fill bar applying stop / target / breakeven / gap rules.

    intrabar_method:
      "pessimistic" - if a single bar's range touches both stop and target, the stop
                      is assumed to trigger first (worst case for the trader).
      "optimistic"  - the target is assumed to trigger first (best case).
    Gap-through: if a bar's open already lies beyond the stop/target level, the fill
    is at that open -- we never assume a better price than the market actually printed.

    Returns (exit_reason, exit_price, exit_idx).
    """
    stop = stop_price
    at_breakeven = False
    end = min(n, fill_idx + 1 + max_hold_bars) if max_hold_bars else n

    for j in range(fill_idx, end):
        o, hi, lo = open_[j], high[j], low[j]
        a = atr[j] if j < len(atr) else np.nan

        if not at_breakeven and breakeven_atr_mult > 0 and a and not np.isnan(a):
            favorable = (hi - fill_price) if side == Side.LONG else (fill_price - lo)
            if favorable >= breakeven_atr_mult * a:
                stop = fill_price
                at_breakeven = True

        hit_stop = (lo <= stop) if side == Side.LONG else (hi >= stop)
        hit_tp = (hi >= tp_price) if side == Side.LONG else (lo <= tp_price)

        if hit_stop and hit_tp:
            hit_tp = (intrabar_method == "optimistic")
            hit_stop = not hit_tp

        if hit_stop:
            slip_price = costs.slip_ticks(a, costs.stop_slip_atr_factor,
                                           costs.stop_slip_min_ticks) * costs.tick_size
            if side == Side.LONG:
                px = (o if o < stop else stop) - slip_price
            else:
                px = (o if o > stop else stop) + slip_price
            reason = "BE_STOP" if at_breakeven else "STOP"
            return reason, px, j

        if hit_tp:
            slip_price = costs.slip_ticks(a, costs.exit_slip_atr_factor,
                                           costs.exit_slip_min_ticks) * costs.tick_size
            if side == Side.LONG:
                px = (o if o > tp_price else tp_price) - slip_price
            else:
                px = (o if o < tp_price else tp_price) + slip_price
            return "TP", px, j

    last = end - 1
    return "MAX_HOLD", close[last], last
