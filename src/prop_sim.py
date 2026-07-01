"""Generic funded-account (prop firm) challenge simulator.

Models the shape shared by most two-step evaluation programs -- a profit
target, a max daily loss, a max overall loss, and a minimum number of trading
days -- NOT any specific firm's real terms. Edit the constants below to match
whatever program you're actually evaluating against.

Method: moving-block bootstrap over the strategy's realized daily P&L series
(block size > 1 preserves short-range autocorrelation/streaks better than an
i.i.d. resample), replayed day-by-day with early stop on pass/blow.

Known limitation: daily P&L here is realized end-of-day, but most firms check
intraday equity including floating P&L. A realized-P&L simulation therefore
UNDER-counts daily-loss breaches -- treat pass rates as optimistic and blow
rates as a lower bound.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics import daily_pnl

TARGET_PCT = 10.0
STEP2_TARGET_PCT = 5.0
DAILY_LOSS_PCT = 5.0
OVERALL_LOSS_PCT = 10.0
MIN_TRADING_DAYS = 4


def _simulate(daily_returns_pct: np.ndarray, target_pct: float, n_sims: int,
              horizon_days: int, block_size: int, rng: np.random.Generator):
    n = len(daily_returns_pct)
    if n < block_size * 2:
        return None

    n_blocks = int(np.ceil(horizon_days / block_size))
    n_pass = n_blow = n_timeout = 0
    days_to_pass = []

    for _ in range(n_sims):
        starts = rng.integers(0, n - block_size, size=n_blocks)
        path = np.concatenate([daily_returns_pct[s:s + block_size] for s in starts])[:horizon_days]

        equity_pct, day, done = 0.0, 0, False
        for d in path:
            day += 1
            if d <= -DAILY_LOSS_PCT:
                n_blow += 1
                done = True
                break
            equity_pct += d
            if equity_pct <= -OVERALL_LOSS_PCT:
                n_blow += 1
                done = True
                break
            if equity_pct >= target_pct and day >= MIN_TRADING_DAYS:
                n_pass += 1
                days_to_pass.append(day)
                done = True
                break
        if not done:
            n_timeout += 1

    return {
        "pass_pct": n_pass / n_sims * 100,
        "blow_pct": n_blow / n_sims * 100,
        "timeout_pct": n_timeout / n_sims * 100,
        "median_days_to_pass": float(np.median(days_to_pass)) if days_to_pass else None,
        "n_sims": n_sims,
    }


def run_prop_sim(closed: pd.DataFrame, starting_balance: float, n_sims: int = 5000,
                  horizon_days: int = 250, block_size: int = 5, seed: int = 7) -> dict:
    """Monte-Carlo a two-step funded-account challenge from a closed-trades DataFrame."""
    print("\n[prop-sim] Funded-account challenge simulation (illustrative terms -- edit "
          "TARGET_PCT / DAILY_LOSS_PCT / OVERALL_LOSS_PCT in src/prop_sim.py to match a real program)")

    if closed.empty:
        print("  No closed trades -- nothing to simulate.")
        return {"step1": None, "step2": None, "two_step_pass_pct": None}

    daily = daily_pnl(closed)
    daily_pct = (daily / starting_balance * 100).to_numpy()

    rng = np.random.default_rng(seed)
    step1 = _simulate(daily_pct, TARGET_PCT, n_sims, horizon_days, block_size, rng)
    step2 = _simulate(daily_pct, STEP2_TARGET_PCT, n_sims, horizon_days, block_size, rng)

    if step1 is None or step2 is None:
        print(f"  Not enough daily P&L observations ({len(daily_pct)}) for a block-bootstrap "
              f"of block_size={block_size} -- need at least {block_size * 2}.")
        return {"step1": step1, "step2": step2, "two_step_pass_pct": None}

    two_step_pass = step1["pass_pct"] / 100 * step2["pass_pct"] / 100 * 100

    print(f"  Step 1 (target {TARGET_PCT:.0f}%):  pass={step1['pass_pct']:.1f}%  "
          f"blow={step1['blow_pct']:.1f}%  timeout={step1['timeout_pct']:.1f}%  "
          f"median_days={step1['median_days_to_pass']}")
    print(f"  Step 2 (target {STEP2_TARGET_PCT:.0f}%): pass={step2['pass_pct']:.1f}%  "
          f"blow={step2['blow_pct']:.1f}%  timeout={step2['timeout_pct']:.1f}%")
    print(f"  Approx combined two-step pass rate: {two_step_pass:.1f}%  "
          f"(independence assumption: P(step1) x P(step2 from fresh))")

    return {"step1": step1, "step2": step2, "two_step_pass_pct": two_step_pass}
