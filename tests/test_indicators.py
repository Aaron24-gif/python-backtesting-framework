import numpy as np

from src.indicators import atr, ema, sma, true_range


def test_sma_basic():
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    out = sma(values, 2)
    assert np.isnan(out[0])
    assert out[1] == 1.5
    assert out[4] == 4.5


def test_ema_converges_to_constant():
    values = np.full(50, 10.0)
    out = ema(values, 5)
    assert np.isclose(out[-1], 10.0)


def test_true_range_first_bar_is_nan_with_no_prior_close():
    high = np.array([10.0, 12.0])
    low = np.array([8.0, 9.0])
    close = np.array([9.0, 11.0])
    tr = true_range(high, low, close)
    assert np.isnan(tr[0])  # no previous close available yet -- not knowable
    assert tr[1] == 3.0     # max(12-9, |12-9|, |9-9|) = 3


def test_atr_is_rolling_mean_of_true_range():
    high = np.array([10.0, 11.0, 12.0, 13.0])
    low = np.array([9.0, 10.0, 11.0, 12.0])
    close = np.array([9.5, 10.5, 11.5, 12.5])
    out = atr(high, low, close, period=2)
    tr = true_range(high, low, close)
    assert np.isclose(out[2], (tr[1] + tr[2]) / 2)
