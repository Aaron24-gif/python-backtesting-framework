from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from madp_engine.tz import epoch_of, naive

from legacy.conventions import L1_group_sums_tile, L6_shannon_equalfreq, L7_fill_spread_fullsample
from madp_engine.economics import CostModel, breakeven_slip, causal_spread_fill, count_rollovers, ledger
from madp_engine.entropy import perm_entropy, shannon_fixed_edges
from madp_engine.inference import (cluster_t, family_t, group_stats_packed, group_stats_scalar,
                                   max_stat_null, nw_t, week_block_bootstrap)
from madp_engine.orders import MARKET, Order, simulate
from madp_engine.portfolio import ExposureLimit, Position, drawdown, mtm_equity
from madp_engine.timing import assert_causal, barrier_label

from .helpers import mk


def ep(s):
    return epoch_of(datetime.fromisoformat(s))


# ------------------------------------------------------------------ economics
def test_cost_identity_and_swap_sign():
    b = mk([(100, 100.3, 99.8, 100.1), (100.1, 102.5, 100.0, 102.2)], sp=0.2)
    o = Order(1, MARKET, 0, stop=99, target=102, slip=0.05)
    r = simulate(b, o)
    cm = CostModel(commission_rt=0.03, swap_long=-0.01, swap_short=0.004)
    L = ledger(r, b.sp[r.fill_idx], b.sp[r.exit_idx], 0.05, cm,
               ep("2024-01-17 16:00"), ep("2024-01-18 18:00"))
    assert L.identity_error() < 1e-12
    assert L.rollovers == 2 and L.financing == pytest.approx(-0.04)   # Wed triple + Thu
    cm_credit = CostModel(commission_rt=0.03, swap_long=+0.01)
    L2 = ledger(r, b.sp[r.fill_idx], b.sp[r.exit_idx], 0.05, cm_credit,
                ep("2024-01-17 16:00"), ep("2024-01-18 18:00"))
    assert L2.net > L.net                                             # a credit raises net
    assert L.R["net"] == pytest.approx(L.net / r.risk)


def test_rollover_calendar():
    cm = CostModel()
    assert count_rollovers(ep("2024-01-19 16:00"), ep("2024-01-22 18:00"), cm) == (2, 2)   # Fri + Mon
    assert count_rollovers(ep("2024-01-16 17:30"), ep("2024-01-17 16:59"), cm) == (0, 0)


def test_missing_vs_zero_spread_and_causal_fill():
    sp = np.array([np.nan, 0.2, np.nan, np.nan, np.nan, 0.4])
    known = np.isfinite(sp)
    f, age = causal_spread_fill(sp, known, max_age=2)
    assert np.isnan(f[0]) and f[2] == 0.2 and f[3] == 0.2 and np.isnan(f[4]) and f[5] == 0.4
    leaky = L7_fill_spread_fullsample(sp)
    assert leaky[0] == pytest.approx(0.3)                             # uses future spreads: rejected convention


def test_breakeven_slip():
    net = np.array([0.3, -0.1, 0.4, 0.0])
    slipped = np.array([0, 1, 0, 1])
    s = breakeven_slip(net, slipped)
    assert np.mean(net - s * (1 + slipped)) == pytest.approx(0.0)


# ------------------------------------------------------------------ grouped stats parity
def _synthetic_codes(n=500, seed=3):
    rng = np.random.default_rng(seed)
    K = [3, 5, 2]
    codes = np.stack([rng.integers(0, k, n) for k in K], 1)
    codes[rng.random(n) < 0.05, 1] = -1                               # missing states in family 2
    y = rng.standard_t(4, n) + 0.3 * (codes[:, 0] == 2)               # asymmetric example
    return codes, y, K


@pytest.mark.parametrize("perm", ["identity", "shift", "permute"])
def test_packed_matches_scalar(perm):
    codes, y, K = _synthetic_codes()
    rng = np.random.default_rng(11)
    if perm == "shift":
        codes = np.roll(codes, 37, axis=0)
    elif perm == "permute":
        codes = codes[rng.permutation(len(codes))]
    a = group_stats_scalar(codes, y, K)
    b = group_stats_packed(codes, y, K)
    for x, z in zip(a, b):
        np.testing.assert_allclose(x, z, rtol=0, atol=1e-9)
    # complements: per family the state sums add to the non-missing total
    for f, z in enumerate(b):
        m = codes[:, f] >= 0
        assert z[:, 0].sum() == m.sum() and z[:, 1].sum() == pytest.approx(y[m].sum())


def test_legacy_tile_breaks_parity():
    codes, y, K = _synthetic_codes()
    codes = np.where(codes < 0, 0, codes)
    ref = group_stats_scalar(codes, y, K)
    bad = L1_group_sums_tile(codes, y, K)
    assert any(not np.allclose(r[:, 1], z[:, 1]) for r, z in zip(ref, bad))


def test_max_stat_packed_equals_scalar_on_every_permutation():
    codes, y, K = _synthetic_codes(n=240, seed=5)
    Y = np.stack([y, np.abs(y)], 1)
    a = max_stat_null(codes, Y, K, 10, 15, "shift", 7, packed=True)
    b = max_stat_null(codes, Y, K, 10, 15, "shift", 7, packed=False)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-9)
    t = family_t(codes, Y, K, 10)
    assert t.shape == (sum(K), 2)


# ------------------------------------------------------------------ dependence
def test_serially_dependent_null_widens_interval():
    rng = np.random.default_rng(1)
    n = 2000
    e = rng.normal(size=n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = 0.8 * x[i - 1] + e[i]
    week = np.arange(n) // 20
    bm = week_block_bootstrap(x, week, 999, 2)
    assert len(bm) == 999
    iid_se = x.std(ddof=1) / np.sqrt(n)
    assert bm.std() > 2 * iid_se
    assert abs(nw_t(x)) < abs(x.mean() / iid_se) + 1e-9 or np.sign(nw_t(x)) == np.sign(x.mean())


def test_correlated_index_days_cluster():
    rng = np.random.default_rng(4)
    days = 300
    common = rng.normal(0.05, 1, days)
    x = np.concatenate([common + 0.1 * rng.normal(size=days) for _ in range(3)])   # 3 indices
    day = np.tile(np.arange(days), 3)
    naive = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    assert abs(cluster_t(x, day)) < 0.7 * abs(naive)


def test_bootstrap_repetition_count_is_exact():
    x = np.arange(100.0)
    assert len(week_block_bootstrap(x, np.arange(100) // 5, 4000, 0)) == 4000


# ------------------------------------------------------------------ entropy
def test_constant_and_tied_entropy_windows():
    x = np.arange(100.0)
    assert L6_shannon_equalfreq(x) == pytest.approx(1.0)              # degenerate by construction
    assert shannon_fixed_edges(x, np.array([10, 20, 30, 40.0])) == pytest.approx(0.7627, abs=1e-4)   # 10,10,10,10,60 counts
    pe, ties = perm_entropy(np.ones(20))
    assert pe == 0.0 and ties == 1.0
    pe, ties = perm_entropy(np.array([1, 2, 2, 3, 1, 2, 2, 3.0]))
    assert 0 < ties < 1


# ------------------------------------------------------------------ labels and causality
def test_label_censoring():
    b = mk([(100, 100.2, 99.8, 100)] * 5)
    assert barrier_label(b, 0, 101, 99, 3) == "timeout"
    assert barrier_label(b, 3, 101, 99, 5) == "unavailable"


def test_future_perturbation_leaves_earlier_decisions():
    rng = np.random.default_rng(9)
    c = 100 + np.cumsum(rng.normal(0, 0.1, 300))
    rows = [(c[i - 1] if i else c[0], max(c[i], c[i - 1] if i else c[0]) + 0.05,
             min(c[i], c[i - 1] if i else c[0]) - 0.05, c[i]) for i in range(300)]
    b = mk(rows, sp=0.02)

    def causal(bars):   # decision at i uses bars <= i
        ma = np.convolve(bars.c, np.ones(10) / 10, "full")[: bars.n]
        return {i: bool(bars.c[i] > ma[i]) for i in range(10, bars.n)}

    def leaky(bars):    # uses the next close
        return {i: bool(bars.c[i + 1] > bars.c[i]) for i in range(bars.n - 1)}

    assert_causal(causal, b, 150)
    with pytest.raises(AssertionError):
        assert_causal(leaky, b, 150)


# ------------------------------------------------------------------ book
def test_simultaneous_vs_nonoverlapping_drawdown_and_gross_identity():
    n = 10
    mark = np.array([100, 99, 98, 97, 98, 100, 101, 100, 99, 100.0])
    p1 = Position(1, 1, 0, 5, 100, 100)
    p2 = Position(1, 1, 0, 5, 100, 100)
    p3 = Position(1, 1, 5, 9, 100, 99)
    sim = drawdown(mtm_equity(n, [p1, p2], mark, mark))
    seq = drawdown(mtm_equity(n, [p1, p3], mark, mark))
    assert sim["max_dd"] == pytest.approx(6.0)     # both lose 3 at the same minute
    assert seq["max_dd"] == pytest.approx(3.0)     # p3 loss happens after p1 recovered
    eq = mtm_equity(n, [p1, p3], mark, mark)
    assert eq[-1] == pytest.approx(sum(p.side * p.size * (p.exit_px - p.entry_px) for p in (p1, p3)))


def test_leverage_rejected_before_fill():
    lim = ExposureLimit(5.0)
    assert lim.try_open(0, 10, 300_000, 100_000)
    assert not lim.try_open(1, 10, 250_000, 100_000)    # would be 5.5x
    assert lim.try_open(11, 20, 250_000, 100_000)       # first position closed
