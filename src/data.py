"""Bar loading, timezone normalization, holiday filtering, and session tagging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


def load_bars(csv_path: str, col_map: dict, tz_source: str, tz_target: str,
              tick_size: float) -> pd.DataFrame:
    """Load OHLCV bars from CSV, normalize columns/timezone, and snap prices to the tick grid."""
    df = pd.read_csv(csv_path)
    rename = {src: std for std, src in col_map.items()}
    df = df.rename(columns=rename)

    ts = pd.to_datetime(df["timestamp"])
    ts = ts.dt.tz_localize(tz_source) if ts.dt.tz is None else ts.dt.tz_convert(tz_source)
    df["timestamp"] = ts.dt.tz_convert(tz_target)
    df = df.set_index("timestamp").sort_index()

    for col in ("open", "high", "low", "close"):
        df[col] = (df[col] / tick_size).round() * tick_size

    return df[["open", "high", "low", "close", "volume"]]


def load_holiday_calendar(path: Optional[str]) -> set:
    """Load a set of holiday dates from a single-column CSV. Returns empty set if path is None."""
    if not path:
        return set()
    col = pd.read_csv(path, header=None)[0]
    return set(pd.to_datetime(col).dt.date)


def apply_non_trading_filter(bars: pd.DataFrame, holidays: set) -> pd.DataFrame:
    """Drop bars falling on a holiday date. No-op if holidays is empty."""
    if not holidays:
        return bars
    keep = ~bars.index.to_series().dt.date.isin(holidays)
    return bars[keep.values]


@dataclass
class SessionConfig:
    am_start: str
    am_end: str
    pm_start: Optional[str] = None
    pm_end: Optional[str] = None

    @classmethod
    def from_dict(cls, d: dict) -> "SessionConfig":
        return cls(
            am_start=d["am_start"],
            am_end=d["am_end"],
            pm_start=d.get("pm_start"),
            pm_end=d.get("pm_end"),
        )


def tag_sessions(bars: pd.DataFrame, sess_cfg: SessionConfig) -> pd.DataFrame:
    """Add an `in_session` boolean column marking bars inside the configured trading windows.

    Strategies gate entries on this flag so signals can only fire during hours the
    strategy was actually designed/tested for, rather than silently trading 24h data.
    """
    bars = bars.copy()
    t = bars.index.strftime("%H:%M")
    in_session = (t >= sess_cfg.am_start) & (t < sess_cfg.am_end)
    if sess_cfg.pm_start and sess_cfg.pm_end:
        in_session = in_session | ((t >= sess_cfg.pm_start) & (t < sess_cfg.pm_end))
    bars["in_session"] = in_session
    return bars
