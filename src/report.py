"""Tear sheet, CSV, and equity-curve report generation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import metrics as metrics_mod
from src.bootstrap import bca_bootstrap_ci, expectancy_stat, profit_factor_stat, win_rate_stat


def _bootstrap_block(R: np.ndarray, n_boot: int, seed) -> dict:
    if len(R) < 2:
        return {}
    return {
        "profit_factor": bca_bootstrap_ci(R, profit_factor_stat, n_boot=n_boot, seed=seed),
        "expectancy_R": bca_bootstrap_ci(R, expectancy_stat, n_boot=n_boot, seed=seed),
        "win_rate": bca_bootstrap_ci(R, win_rate_stat, n_boot=n_boot, seed=seed),
    }


def _format_tear_sheet(label: str, m: dict, boot: dict, run_meta: dict | None = None) -> str:
    lines = ["=" * 70, f"  {label}", "=" * 70]
    if m.get("n_trades", 0) == 0:
        lines.append("  No trades.")
        return "\n".join(lines)

    lines += [
        f"  Trades           {m['n_trades']}",
        f"  Win rate         {m['win_rate'] * 100:.1f}%",
        f"  Profit factor    {m['profit_factor']:.2f}",
        f"  Expectancy       {m['expectancy_R']:+.3f} R",
        f"  Total R          {m['total_R']:+.1f}",
        f"  Max drawdown     {m['max_drawdown_pct']:.1f}%",
        f"  Sharpe (daily)   {m['sharpe']:.2f}",
        f"  Sortino (daily)  {m['sortino']:.2f}",
        f"  Calmar           {m['calmar']:.2f}",
        f"  Max win streak   {m['max_win_streak']}",
        f"  Max loss streak  {m['max_loss_streak']}",
        f"  Final equity     ${m['final_equity']:,.2f}",
    ]

    if boot:
        lines.append("")
        lines.append(f"  Bootstrap 95% CIs (BCa, n_boot={boot['profit_factor']['n_boot']})")
        for name, key in [("Profit factor", "profit_factor"), ("Expectancy (R)", "expectancy_R"),
                          ("Win rate", "win_rate")]:
            b = boot[key]
            lines.append(f"    {name:<16} {b['point']:.3f}   [{b['lo']:.3f}, {b['hi']:.3f}]")

    if run_meta:
        lines.append("")
        lines.append("  Run metadata")
        for k, v in run_meta.items():
            lines.append(f"    {k}: {v}")

    return "\n".join(lines)


def _plot_equity_curve(equity: pd.Series, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True,
                                    gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(equity.index, equity.values, color="#2E75B6")
    ax1.set_title("Equity Curve")
    ax1.set_ylabel("Equity ($)")

    peak = equity.cummax()
    dd = (equity - peak) / peak * 100
    ax2.fill_between(dd.index, dd.values, 0, color="#C0392B", alpha=0.6)
    ax2.set_title("Drawdown (%)")
    ax2.set_ylabel("%")

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def write_report(trades: pd.DataFrame, cfg: dict, out_dir, run_meta: dict,
                  is_period=None, oos_period=None) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    starting_equity = float(cfg["position"]["starting_equity_usd"])
    n_boot = int(cfg["reporting"].get("bootstrap_iterations", 10000))
    seed = cfg["reporting"].get("bootstrap_seed")

    trades = trades.copy()
    if not trades.empty:
        trades["entry_time"] = pd.to_datetime(trades["entry_time"])
        trades["exit_time"] = pd.to_datetime(trades["exit_time"])
    trades.to_csv(out_dir / "trade_log.csv", index=False)

    m_full = metrics_mod.compute_metrics(trades, starting_equity)
    boot_full = _bootstrap_block(m_full.get("r_multiples", np.array([])), n_boot, seed) \
        if m_full.get("n_trades") else {}
    sections = [_format_tear_sheet("FULL PERIOD", m_full, boot_full, run_meta)]

    def _split_section(label: str, period):
        if period is None or trades.empty:
            return None
        start, end = period
        sub = trades[(trades["exit_time"] >= start) & (trades["exit_time"] <= end)]
        m = metrics_mod.compute_metrics(sub, starting_equity)
        boot = _bootstrap_block(m.get("r_multiples", np.array([])), n_boot, seed) if m.get("n_trades") else {}
        return _format_tear_sheet(label, m, boot)

    for label, period in (("IN-SAMPLE", is_period), ("OUT-OF-SAMPLE", oos_period)):
        section = _split_section(label, period)
        if section:
            sections.append(section)

    (out_dir / "report.txt").write_text("\n\n".join(sections), encoding="utf-8")

    summary = {k: v for k, v in m_full.items()
               if k not in ("equity_curve", "monthly_pnl", "long_vs_short", "r_multiples")}
    summary["run_meta"] = run_meta
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    if m_full.get("n_trades", 0):
        m_full["long_vs_short"].to_csv(out_dir / "long_vs_short.csv")
        m_full["monthly_pnl"].rename("pnl_usd").to_csv(out_dir / "monthly_returns.csv")
        metrics_mod.r_multiple_histogram(m_full["r_multiples"]).to_csv(
            out_dir / "r_multiple_histogram.csv", index=False)
        _plot_equity_curve(m_full["equity_curve"], out_dir / "equity_curve.png")

    extra = ", equity_curve.png, long_vs_short.csv, monthly_returns.csv, r_multiple_histogram.csv" \
        if m_full.get("n_trades") else ""
    print(f"  Wrote: report.txt, summary.json, trade_log.csv{extra}")
