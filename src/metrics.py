"""Performance analytics computed from a closed-trades DataFrame."""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_pnl(trades: pd.DataFrame, freq: str = "D") -> pd.Series:
    if trades.empty:
        return pd.Series(dtype=float)
    t = trades.copy()
    t["exit_time"] = pd.to_datetime(t["exit_time"])
    return t.set_index("exit_time")["pnl_usd"].resample(freq).sum()


def equity_curve_from_daily(daily: pd.Series, starting_equity: float) -> pd.Series:
    return starting_equity + daily.cumsum()


def max_drawdown_pct(equity: pd.Series) -> float:
    if equity.empty:
        return 0.0
    peak = equity.cummax()
    dd = (equity - peak) / peak
    return float(dd.min() * 100)


def streaks(trades: pd.DataFrame) -> tuple[int, int]:
    """Max consecutive winning trades, max consecutive losing trades (by exit order)."""
    if trades.empty:
        return 0, 0
    ordered = trades.sort_values("exit_time")
    is_win = (ordered["pnl_usd"] > 0).to_numpy()

    def max_run(mask: np.ndarray) -> int:
        best = cur = 0
        for v in mask:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        return best

    return max_run(is_win), max_run(~is_win)


def sharpe_ratio(daily: pd.Series, starting_equity: float, periods_per_year: int = 252) -> float:
    if daily.empty:
        return 0.0
    r = daily / starting_equity
    sd = r.std(ddof=0)
    return float(r.mean() / sd * np.sqrt(periods_per_year)) if sd else 0.0


def sortino_ratio(daily: pd.Series, starting_equity: float, periods_per_year: int = 252) -> float:
    if daily.empty:
        return 0.0
    r = daily / starting_equity
    downside = r[r < 0]
    sd = downside.std(ddof=0)
    return float(r.mean() / sd * np.sqrt(periods_per_year)) if sd else 0.0


def calmar_ratio(daily: pd.Series, starting_equity: float) -> float:
    if daily.empty:
        return 0.0
    equity = equity_curve_from_daily(daily, starting_equity)
    total_days = max((daily.index[-1] - daily.index[0]).days, 1)
    total_return = equity.iloc[-1] / starting_equity - 1
    years = max(total_days / 365.25, 1 / 365.25)
    cagr = (1 + total_return) ** (1 / years) - 1
    mdd = abs(max_drawdown_pct(equity)) / 100
    return float(cagr / mdd) if mdd else 0.0


def r_multiple_histogram(R: np.ndarray, bins: int = 20) -> pd.DataFrame:
    counts, edges = np.histogram(R, bins=bins)
    return pd.DataFrame({"bin_left": edges[:-1], "bin_right": edges[1:], "count": counts})


def compute_metrics(trades: pd.DataFrame, starting_equity: float) -> dict:
    if trades.empty:
        return {"n_trades": 0}

    R = trades["R"].to_numpy()
    wins, losses = R[R > 0], R[R <= 0]
    gross_profit, gross_loss = float(wins.sum()), float(-losses.sum())
    profit_factor = gross_profit / gross_loss if gross_loss else float("inf")

    daily = daily_pnl(trades)
    equity = equity_curve_from_daily(daily, starting_equity)
    max_win_streak, max_loss_streak = streaks(trades)
    monthly_pnl = daily_pnl(trades, freq="ME")

    long_short = trades.groupby("side").agg(
        n=("R", "size"),
        win_rate=("R", lambda x: float((x > 0).mean())),
        avg_R=("R", "mean"),
        total_pnl=("pnl_usd", "sum"),
    )

    return {
        "n_trades": int(len(trades)),
        "win_rate": float((R > 0).mean()),
        "profit_factor": profit_factor,
        "expectancy_R": float(R.mean()),
        "total_R": float(R.sum()),
        "max_drawdown_pct": max_drawdown_pct(equity),
        "sharpe": sharpe_ratio(daily, starting_equity),
        "sortino": sortino_ratio(daily, starting_equity),
        "calmar": calmar_ratio(daily, starting_equity),
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "final_equity": float(equity.iloc[-1]) if len(equity) else starting_equity,
        "equity_curve": equity,
        "monthly_pnl": monthly_pnl,
        "long_vs_short": long_short,
        "r_multiples": R,
    }
