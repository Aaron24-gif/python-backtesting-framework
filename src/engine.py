"""Event-driven backtest loop.

Iterates bar by bar, asking the strategy for a signal using only bars it has
already seen, then hands off to execution.py to simulate the fill and exit.
Positions are never overlapped: once a trade opens the loop stays flat until
it closes before asking the strategy for the next signal.
"""

from __future__ import annotations

import pandas as pd

from src import indicators
from src.execution import CostModel, Side, fill_at_next_open, resolve_exit


def run_backtest(bars: pd.DataFrame, cfg: dict, strategy) -> pd.DataFrame:
    strategy.initialize(bars, cfg)

    o = bars["open"].to_numpy()
    h = bars["high"].to_numpy()
    l = bars["low"].to_numpy()
    c = bars["close"].to_numpy()
    n = len(bars)

    costs = CostModel.from_cfg(cfg)
    atr_period = int(cfg["strategy"].get("atr_period", 14))
    atr_vals = indicators.atr(h, l, c, atr_period)

    tick_size = float(cfg["instrument"]["tick_size"])
    tick_value = float(cfg["instrument"]["tick_value_usd"])
    contracts = int(cfg["position"]["contracts"])
    max_hold_bars = int(cfg["strategy"].get("max_hold_bars", 0) or 0)
    intrabar_method = cfg["intrabar"]["method"]

    trades = []
    idx = 0
    while idx < n - 1:
        sig = strategy.on_bar(idx, bars, cfg)
        if sig is None:
            idx += 1
            continue

        a = atr_vals[idx]
        fill_idx, fill_price = fill_at_next_open(o, n, idx, sig.side, costs, a)
        if fill_idx < 0:
            break  # ran out of bars to fill on

        if sig.side == Side.LONG:
            stop_price = fill_price - sig.stop_ticks * tick_size
            tp_price = fill_price + sig.tp_ticks * tick_size
        else:
            stop_price = fill_price + sig.stop_ticks * tick_size
            tp_price = fill_price - sig.tp_ticks * tick_size

        reason, exit_price, exit_idx = resolve_exit(
            o, h, l, c, atr_vals, n, fill_idx, fill_price, sig.side,
            stop_price, tp_price, sig.breakeven_atr_mult,
            max_hold_bars, intrabar_method, costs,
        )

        risk = abs(fill_price - stop_price)
        price_diff = (exit_price - fill_price) if sig.side == Side.LONG else (fill_price - exit_price)
        r_multiple = price_diff / risk if risk else 0.0
        pnl_usd = (price_diff / tick_size) * tick_value * contracts - costs.commission_per_roundturn_usd

        trades.append(dict(
            entry_time=bars.index[fill_idx],
            exit_time=bars.index[exit_idx],
            side=sig.side.value,
            tag=sig.tag,
            entry_price=fill_price,
            stop_price=stop_price,
            tp_price=tp_price,
            exit_price=exit_price,
            exit_reason=reason,
            R=r_multiple,
            pnl_usd=pnl_usd,
        ))

        idx = exit_idx + 1  # stay flat until this trade closes

    return pd.DataFrame(trades)
