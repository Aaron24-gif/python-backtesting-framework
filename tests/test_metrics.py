import numpy as np
import pandas as pd

from src.metrics import compute_metrics, streaks


def make_trades():
    return pd.DataFrame([
        {"exit_time": "2025-01-01", "side": "LONG", "R": 2.0, "pnl_usd": 200.0},
        {"exit_time": "2025-01-02", "side": "LONG", "R": -1.0, "pnl_usd": -100.0},
        {"exit_time": "2025-01-03", "side": "SHORT", "R": 1.5, "pnl_usd": 150.0},
        {"exit_time": "2025-01-04", "side": "SHORT", "R": -1.0, "pnl_usd": -100.0},
        {"exit_time": "2025-01-05", "side": "LONG", "R": -1.0, "pnl_usd": -100.0},
    ])


def test_win_rate_and_profit_factor():
    m = compute_metrics(make_trades(), starting_equity=10000.0)
    assert m["n_trades"] == 5
    assert np.isclose(m["win_rate"], 2 / 5)
    assert np.isclose(m["profit_factor"], (200 + 150) / (100 + 100 + 100))


def test_expectancy_is_mean_r():
    m = compute_metrics(make_trades(), starting_equity=10000.0)
    assert np.isclose(m["expectancy_R"], np.mean([2.0, -1.0, 1.5, -1.0, -1.0]))


def test_streaks_count_consecutive_runs_by_exit_order():
    max_win, max_loss = streaks(make_trades())
    assert max_win == 1   # win, loss, win, loss, loss -- no two wins in a row
    assert max_loss == 2  # the last two trades are consecutive losses


def test_max_drawdown_is_non_positive():
    m = compute_metrics(make_trades(), starting_equity=10000.0)
    assert m["max_drawdown_pct"] <= 0


def test_empty_trades_reports_zero_trades():
    m = compute_metrics(pd.DataFrame(), starting_equity=10000.0)
    assert m == {"n_trades": 0}
