import numpy as np

from madp_engine.bars import Bars

T0 = 1_700_000_040 - (1_700_000_040 % 60)


def mk(rows, sp=0.0, t0=T0, step=60, zero_spread="genuine", times=None):
    """rows: list of (o, h, l, c) bid prices."""
    a = np.array(rows, float)
    n = len(a)
    t = np.array(times, np.int64) if times is not None else t0 + step * np.arange(n, dtype=np.int64)
    s = np.full(n, sp, float) if np.isscalar(sp) else np.asarray(sp, float)
    return Bars(t, a[:, 0], a[:, 1], a[:, 2], a[:, 3], s, zero_spread=zero_spread)


def mirror(rows, pivot=200.0):
    """Reflect bid OHLC around `pivot` (high<->low) for mirrored short fixtures."""
    return [(pivot - o, pivot - l, pivot - h, pivot - c) for o, h, l, c in rows]
