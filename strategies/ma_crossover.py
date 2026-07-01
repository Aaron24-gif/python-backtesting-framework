"""Moving Average Crossover -- demo strategy exercising the full pipeline.

Not a trading recommendation: it's the minimal strategy that produces enough
signals to demonstrate the engine, execution model, and reporting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.execution import Side, Signal
from src.indicators import atr as atr_fn
from src.indicators import moving_average
from src.strategy import Strategy


class MACrossoverStrategy(Strategy):
    def initialize(self, bars: pd.DataFrame, cfg: dict) -> None:
        p = cfg["strategy"]
        close = bars["close"].to_numpy()
        high = bars["high"].to_numpy()
        low = bars["low"].to_numpy()

        self.fast = moving_average(close, p["fast_period"], p["ma_type"])
        self.slow = moving_average(close, p["slow_period"], p["ma_type"])
        self.atr = atr_fn(high, low, close, p["atr_period"])
        self.tick_size = float(p["tick_size"])
        self.atr_stop_mult = float(p["atr_stop_multiplier"])
        self.atr_tp_mult = float(p["atr_tp_multiplier"])
        self.has_session = "in_session" in bars.columns
        self.in_session = bars["in_session"].to_numpy() if self.has_session else None
        self.warmup = max(p["fast_period"], p["slow_period"], p["atr_period"]) + 1

    def on_bar(self, idx: int, bars: pd.DataFrame, cfg: dict):
        if idx < self.warmup:
            return None
        if self.has_session and not self.in_session[idx]:
            return None

        a = self.atr[idx]
        if a is None or np.isnan(a) or a <= 0:
            return None

        f0, s0 = self.fast[idx - 1], self.slow[idx - 1]
        f1, s1 = self.fast[idx], self.slow[idx]
        if np.isnan(f0) or np.isnan(s0) or np.isnan(f1) or np.isnan(s1):
            return None

        stop_ticks = (self.atr_stop_mult * a) / self.tick_size
        tp_ticks = (self.atr_tp_mult * a) / self.tick_size

        if f0 <= s0 and f1 > s1:
            return Signal(side=Side.LONG, stop_ticks=stop_ticks, tp_ticks=tp_ticks, tag="ma_cross_up")
        if f0 >= s0 and f1 < s1:
            return Signal(side=Side.SHORT, stop_ticks=stop_ticks, tp_ticks=tp_ticks, tag="ma_cross_dn")
        return None
