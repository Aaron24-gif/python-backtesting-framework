import numpy as np
import pandas as pd

from src.engine import run_backtest
from src.execution import Side, Signal
from src.strategy import Strategy


def make_bars(n=20):
    idx = pd.date_range("2025-01-02 09:30", periods=n, freq="min", tz="America/New_York")
    return pd.DataFrame({
        "open": np.full(n, 100.0),
        "high": np.full(n, 101.0),
        "low": np.full(n, 99.0),
        "close": np.full(n, 100.0),
        "volume": np.full(n, 1000),
    }, index=idx)


def make_cfg():
    return {
        "instrument": {"tick_size": 1.0, "tick_value_usd": 1.0},
        "costs": {
            "commission_per_roundturn_usd": 0.0,
            "entry_slip_atr_factor": 0.0, "entry_slip_min_ticks": 0.0,
            "stop_slip_atr_factor": 0.0, "stop_slip_min_ticks": 0.0,
            "exit_slip_atr_factor": 0.0, "exit_slip_min_ticks": 0.0,
        },
        "position": {"contracts": 1, "starting_equity_usd": 10000.0},
        "intrabar": {"method": "pessimistic"},
        "strategy": {"atr_period": 3, "max_hold_bars": 0},
    }


class FireOnceStrategy(Strategy):
    """Emits exactly one signal at a fixed bar index -- used to pin down engine timing."""

    def __init__(self, fire_idx):
        self.fire_idx = fire_idx

    def initialize(self, bars, cfg):
        self.fired = False

    def on_bar(self, idx, bars, cfg):
        if idx == self.fire_idx and not self.fired:
            self.fired = True
            return Signal(side=Side.LONG, stop_ticks=5, tp_ticks=5, tag="t")
        return None


def test_entry_fills_on_bar_after_the_signal():
    bars = make_bars(20)
    trades = run_backtest(bars, make_cfg(), FireOnceStrategy(fire_idx=5))
    assert len(trades) == 1
    assert trades.iloc[0]["entry_time"] == bars.index[6]
    assert trades.iloc[0]["entry_price"] == bars["open"].iloc[6]


def test_no_lookahead_signal_bars_own_range_is_never_used_for_the_fill():
    bars = make_bars(10)
    # Give the signal bar an absurd range. If the engine (wrongly) filled off the
    # signal bar's own high/low instead of the NEXT bar's open, this would change
    # the recorded entry price / exit outcome.
    bars.iloc[5, bars.columns.get_loc("high")] = 100000.0
    bars.iloc[5, bars.columns.get_loc("low")] = -100000.0

    trades = run_backtest(bars, make_cfg(), FireOnceStrategy(fire_idx=5))
    assert len(trades) == 1
    assert trades.iloc[0]["entry_price"] == bars["open"].iloc[6]
    assert trades.iloc[0]["entry_price"] == 100.0


def test_sequential_trades_do_not_overlap():
    bars = make_bars(30)
    cfg = make_cfg()
    cfg["strategy"]["max_hold_bars"] = 3  # force trade 1 to close so trade 2 can open later

    class TwoSignals(Strategy):
        def initialize(self, bars, cfg):
            self.fired = set()

        def on_bar(self, idx, bars, cfg):
            if idx in (2, 15) and idx not in self.fired:
                self.fired.add(idx)
                return Signal(side=Side.LONG, stop_ticks=5, tp_ticks=5, tag="t")
            return None

    trades = run_backtest(bars, cfg, TwoSignals())
    assert len(trades) == 2
    assert trades.iloc[0]["exit_time"] < trades.iloc[1]["entry_time"]
