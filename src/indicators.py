"""Technical indicators used by strategies and the execution model.

All functions are causal: the value at index i depends only on bars <= i.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    prev_close = np.r_[np.nan, close[:-1]]
    return np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))


def atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int) -> np.ndarray:
    """Simple-moving-average True Range. atr[i] uses bars up to and including i only."""
    tr = true_range(high, low, close)
    return pd.Series(tr).rolling(period).mean().to_numpy()


def sma(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).rolling(period).mean().to_numpy()


def ema(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).ewm(span=period, adjust=False).mean().to_numpy()


def moving_average(values: np.ndarray, period: int, ma_type: str = "sma") -> np.ndarray:
    if ma_type == "ema":
        return ema(values, period)
    if ma_type == "sma":
        return sma(values, period)
    raise ValueError(f"Unknown ma_type: {ma_type!r}")
