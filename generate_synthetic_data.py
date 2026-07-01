"""Generate synthetic 1-min OHLCV data for smoke testing.

Produces a seeded random-walk dataset that exercises the full pipeline
(data load -> engine -> metrics -> report) without requiring real market data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path


def generate(start="2025-01-02", days=120, seed=42, start_price=20000.0,
             tick_size=0.25, vol_per_min=2.0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=days, tz="America/New_York")
    rows = []
    price = start_price
    for d in dates:
        session_start = d.replace(hour=9, minute=30)
        for m in range(390):
            ts = session_start + pd.Timedelta(minutes=m)
            shock = rng.normal(0, vol_per_min)
            price = price + shock
            o = price
            intrabar = rng.normal(0, vol_per_min / 2, size=20)
            walk = np.cumsum(intrabar) + o
            h = max(o, walk.max())
            l = min(o, walk.min())
            c = float(walk[-1])
            price = c
            o = round(o / tick_size) * tick_size
            h = round(h / tick_size) * tick_size
            l = round(l / tick_size) * tick_size
            c = round(c / tick_size) * tick_size
            if h < o: h = o
            if h < c: h = c
            if l > o: l = o
            if l > c: l = c
            v = int(abs(rng.normal(1000, 300)))
            rows.append((ts, o, h, l, c, v))
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = df["timestamp"].dt.tz_localize(None)
    return df


if __name__ == "__main__":
    df = generate()
    out = Path("data/synthetic_nq_1min.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} bars -> {out}")
