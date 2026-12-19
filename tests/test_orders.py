"""Hand-computed fill and exit fixtures (Stage 2 required acceptance tests)."""
import numpy as np
import pytest

from madp_engine.economics import exec_gross_R
from madp_engine.orders import LIMIT, MARKET, STOP, Order, simulate

from .helpers import mk, mirror


def R(res):
    return exec_gross_R(res)


# ---------------------------------------------------------------- long, market entries
def test_long_exact_target():
    b = mk([(100, 100.5, 99.8, 100.2), (100.2, 102.0, 100.1, 101.9)])
    r = simulate(b, Order(1, MARKET, 0, stop=99, target=102))
    assert r.fill_px == 100 and r.reason == "TP" and r.exit_px == 102 and R(r) == pytest.approx(2.0)


def test_long_exact_stop():
    b = mk([(100, 100.5, 99.5, 99.6), (99.6, 99.7, 99.0, 99.1)])
    r = simulate(b, Order(1, MARKET, 0, stop=99, target=102))
    assert r.reason == "SL" and R(r) == pytest.approx(-1.0)


def test_long_both_touched_defaults_to_minus_one():
    # fill at the open of bar 0 (100); bar 1 touches 99 and 102 with no finer order
    b = mk([(100, 100.4, 99.6, 100.0), (100.0, 102.5, 98.9, 100.0)])
    r = simulate(b, Order(1, MARKET, 0, stop=99, target=102))
    assert r.reason == "SL" and R(r) == pytest.approx(-1.0)
    assert "both_touched_adverse_first" in r.flags and r.alt_exit_px == 102


def test_long_adverse_gap_beyond_minus_one():
    # long fill 100, stop 99, target 102; next bid open 98.6 -> -1.4R gross
    b = mk([(100, 100.3, 99.5, 99.7), (98.6, 98.9, 98.2, 98.5)])
    r = simulate(b, Order(1, MARKET, 0, stop=99, target=102))
    assert r.reason == "GAP_SL" and r.exit_px == 98.6 and R(r) == pytest.approx(-1.4)


def test_target_gap_is_capped_at_limit():
    b = mk([(100, 100.3, 99.5, 100.2), (103.0, 103.5, 102.8, 103.1)])
    r = simulate(b, Order(1, MARKET, 0, stop=99, target=102))
    assert r.reason == "TP" and r.exit_px == 102 and "target_gap_capped" in r.flags


# ---------------------------------------------------------------- mirrored shorts (ask side)
def test_short_mirror_target_and_gap():
    sp = 0.2
    # short at bid 100, stop 101 (ask), target 98 (ask)
    rows = [(100, 100.3, 99.7, 99.9), (99.9, 100.0, 97.7, 97.8)]
    r = simulate(mk(rows, sp=sp), Order(-1, MARKET, 0, stop=101, target=98))
    assert r.fill_px == 100 and r.reason == "TP" and r.exit_px == 98  # ask low 97.9 <= 98
    # adverse gap: ask open 101.4 > stop 101 -> -1.4R
    rows = [(100, 100.3, 99.7, 99.9), (101.2, 101.5, 101.0, 101.3)]
    r = simulate(mk(rows, sp=sp), Order(-1, MARKET, 0, stop=101, target=98))
    assert r.reason == "GAP_SL" and r.exit_px == pytest.approx(101.4) and R(r) == pytest.approx(-1.4)


def test_short_both_touched_adverse_first():
    rows = mirror([(100, 100.4, 99.6, 100.0), (100.0, 102.5, 98.9, 100.0)])
    r = simulate(mk(rows), Order(-1, MARKET, 0, stop=101, target=98))
    assert r.reason == "SL" and R(r) == pytest.approx(-1.0)


# ---------------------------------------------------------------- resting stop entries
def test_stop_entry_then_stop_in_same_minute_is_taken():
    # buy stop 100.5 triggers in bar 1 whose low 99.0 is at the protective stop 99.2
    b = mk([(100, 100.2, 99.8, 100.0), (100.0, 100.8, 99.0, 99.5)])
    r = simulate(b, Order(1, STOP, 0, level=100.5, stop=99.2, target=104))
    assert r.fill_idx == 1 and r.fill_px == 100.5 and r.reason == "SL"
    assert "fill_bar_stop_unordered" in r.flags and r.alt_reason == "NOT_STOPPED_IN_FILL_BAR"


def test_no_favourable_prefill_extreme():
    # bar 1 high 103 would reach the target but the fill time inside the bar is unknown
    b = mk([(100, 100.2, 99.8, 100.0), (100.0, 103.0, 99.9, 100.6), (100.6, 100.9, 100.4, 100.7)])
    r = simulate(b, Order(1, STOP, 0, level=100.5, stop=99.5, target=102.5, exit_at=2))
    assert r.reason == "TIME" and "fill_bar_target_not_credited" in r.flags and r.alt_exit_px == 102.5


def test_stop_entry_gap_fills_at_open():
    b = mk([(100, 100.2, 99.8, 100.0), (101.0, 101.2, 100.9, 101.1), (101.1, 101.2, 101.0, 101.1)])
    r = simulate(b, Order(1, STOP, 0, level=100.5, stop=99.5, target=104, exit_at=2))
    assert r.fill_px == 101.0 and "entry_gap" in r.flags


def test_delay_changes_a_qualifying_fill():
    b = mk([(100, 100.2, 99.8, 100.0), (100.0, 100.8, 99.9, 100.7), (100.9, 101.0, 100.8, 100.9),
            (100.9, 101.0, 100.8, 100.9)])
    r0 = simulate(b, Order(1, STOP, 0, level=100.5, stop=99.5, target=104, exit_at=3))
    r1 = simulate(b, Order(1, STOP, 0, level=100.5, stop=99.5, target=104, exit_at=3, delay=1))
    assert (r0.fill_idx, r0.fill_px) == (1, 100.5)
    assert (r1.fill_idx, r1.fill_px) == (2, 100.9)


def test_no_fill_and_expired():
    b = mk([(100, 100.2, 99.8, 100.0)] * 4)
    assert simulate(b, Order(1, STOP, 0, level=101, stop=99, expire=2)).status == "expired"
    assert simulate(b, Order(1, STOP, 0, level=101, stop=99)).status == "no_fill"
    assert simulate(b, Order(1, LIMIT, 0, level=99, stop=98, expire=3)).status == "expired"


def test_time_exit_and_unresolved():
    b = mk([(100, 100.2, 99.8, 100.0), (100.1, 100.3, 99.9, 100.2), (100.3, 100.4, 100.1, 100.2)])
    r = simulate(b, Order(1, MARKET, 0, stop=99, target=102, exit_at=2))
    assert r.reason == "TIME" and r.exit_px == 100.3
    r = simulate(b, Order(1, MARKET, 0, stop=99, target=102))
    assert r.reason == "UNRESOLVED" and not r.resolved


def test_inverted_and_zero_risk_rejected():
    b = mk([(100, 100.2, 99.8, 100.0)] * 3)
    assert simulate(b, Order(1, MARKET, 0, stop=100, target=102)).status == "invalid_bracket"
    assert simulate(b, Order(1, MARKET, 0, stop=101, target=102)).status == "invalid_bracket"
    assert simulate(b, Order(-1, MARKET, 0, stop=99, target=98)).status == "invalid_bracket"


def test_missing_minute_flagged_and_next_open_used():
    t0 = 1_700_000_040 - (1_700_000_040 % 60)
    b = mk([(100, 100.2, 99.8, 100.0), (98.0, 98.2, 97.9, 98.1)], times=[t0, t0 + 600])
    r = simulate(b, Order(1, MARKET, 0, stop=99, target=102))
    assert r.reason == "GAP_SL" and "data_gap" in r.flags and r.exit_px == 98.0


def test_unknown_spread_blocks_pricing():
    b = mk([(100, 100.2, 99.8, 100.0)] * 3, sp=[0.0, 0.1, 0.1], zero_spread="unknown")
    assert simulate(b, Order(1, MARKET, 0, stop=99, target=102)).status == "spread_unknown"
    b = mk([(100, 100.2, 99.8, 100.0)] * 3, sp=[0.0, 0.1, 0.1], zero_spread="genuine")
    assert simulate(b, Order(1, MARKET, 0, stop=99, target=102, exit_at=2)).status == "filled"
