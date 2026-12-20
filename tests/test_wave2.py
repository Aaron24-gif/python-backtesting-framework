"""Wave-2 additions: EU-rule stamp repair, fill-bar target-credit legacy convention, ledger bound."""
from datetime import datetime

import numpy as np
import pytest

from legacy.conventions import L2_eu_rule_server_to_utc
from madp_engine.bounds import ledger_bound
from madp_engine.clock import eu_rule_utc_to_true_utc, mismatch_week, tg_server_to_utc
from madp_engine.economics import exec_gross_R
from madp_engine.orders import LIMIT, Order, simulate
from madp_engine.tz import epoch_of

from .helpers import mirror, mk


def ep(s):
    return epoch_of(datetime.fromisoformat(s))


# ---------------------------------------------------------------- clock repair
def test_eu_rule_stamps_repaired_to_true_utc():
    srv = np.array([ep(f"{d} {h}") for d in ("2024-01-16", "2024-03-12", "2024-03-20", "2024-04-10",
                                              "2024-10-29", "2024-11-05", "2024-07-16") for h in ("01:00", "16:30", "23:59")])
    eu = L2_eu_rule_server_to_utc(srv)
    assert np.array_equal(eu_rule_utc_to_true_utc(eu), tg_server_to_utc(srv))


def test_repair_shift_is_exactly_one_hour_in_mismatch_weeks_only():
    srv = np.arange(ep("2024-01-01 01:00"), ep("2024-12-31 01:00"), 3600 * 7, dtype=np.int64)
    srv = srv[(srv % 86400) // 3600 != 3]          # avoid the EU spring-forward hour (absent from real server feeds)
    eu = L2_eu_rule_server_to_utc(srv)
    ok = eu > -(2 ** 62)
    tru = eu_rule_utc_to_true_utc(eu[ok])
    d = eu[ok] - tru
    assert set(np.unique(d)) <= {0, 3600}
    assert np.array_equal(d == 3600, mismatch_week(tru))


def test_repair_is_monotone_on_weekday_minutes():
    srv = np.arange(ep("2024-03-01 00:00"), ep("2024-04-15 00:00"), 60, dtype=np.int64)
    srv = srv[((srv // 86400) + 3) % 7 < 5]          # Mon-Fri server days (DST changes fall on Sundays)
    eu = L2_eu_rule_server_to_utc(srv)
    eu = eu[eu > -(2 ** 62)]
    t = eu_rule_utc_to_true_utc(eu)
    assert (np.diff(t) > 0).all()


# ---------------------------------------------------------------- fill-bar legacy convention
def _limit_fill_bar_both():
    # limit long at 100 fills inside bar 1; bar 1 also touches stop 99 and target 102
    return mk([(101, 101.2, 100.6, 101.0), (100.8, 102.3, 98.8, 101.5), (101.5, 101.6, 101.4, 101.5)])


def test_default_fill_bar_is_adverse_and_flags_alternative():
    r = simulate(_limit_fill_bar_both(), Order(1, LIMIT, 1, level=100, stop=99, target=102))
    assert r.reason == "SL" and "fill_bar_stop_unordered" in r.flags and r.alt_reason == "NOT_STOPPED_IN_FILL_BAR"


def test_L9_stop_first_then_target_credit_in_fill_bar():
    b = mk([(101, 101.2, 100.6, 101.0), (100.8, 102.3, 99.5, 101.5), (101.5, 101.6, 101.4, 101.5)])
    r = simulate(b, Order(1, LIMIT, 1, level=100, stop=99, target=102), legacy=("L9_fill_bar_stop_then_target",))
    assert r.reason == "TP" and exec_gross_R(r) == pytest.approx(2.0)
    r0 = simulate(b, Order(1, LIMIT, 1, level=100, stop=99, target=102))
    assert r0.reason != "TP" or r0.exit_idx != 1          # the default never credits the fill-bar target


def test_L9_mirrored_short():
    b = mk(mirror([(101, 101.2, 100.6, 101.0), (100.8, 102.3, 99.5, 101.5), (101.5, 101.6, 101.4, 101.5)]))
    r = simulate(b, Order(-1, LIMIT, 1, level=100, stop=101, target=98), legacy=("L9_fill_bar_stop_then_target",))
    assert r.reason == "TP" and exec_gross_R(r) == pytest.approx(2.0)


def test_L9_stop_still_first_when_both_touched():
    r = simulate(_limit_fill_bar_both(), Order(1, LIMIT, 1, level=100, stop=99, target=102),
                 legacy=("L9_fill_bar_stop_then_target",))
    assert r.reason == "SL"


# ---------------------------------------------------------------- ledger bound
def test_ledger_bound_most_favourable():
    R = np.array([-1.0, -1.0, 2.0, -1.0, 0.5])
    aff = np.array([True, False, False, True, False])
    b = ledger_bound(R, aff)
    assert b["affected"] == 2 and b["n_bound"] == 7
    assert b["mean_bound"] == pytest.approx((2 + -1 + 2 + 2 + 0.5 + 2 + 2) / 7)


def test_ledger_bound_least_favourable_mirror():
    R = np.array([-1.0, -1.0, 2.0, -1.0, 0.5])
    aff = np.array([False, False, True, False, True])
    b = ledger_bound(R, aff, favourable=False)
    # affected -> min; remove k=2 best unaffected trades (none left above min except -1s): drop the two largest remaining
    assert b["n_bound"] == 3 and b["mean_bound"] == pytest.approx(-1.0)


def test_ledger_bound_rejects_bad_input():
    with pytest.raises(ValueError):
        ledger_bound(np.array([1.0, np.nan]), np.array([True, False]))
    with pytest.raises(ValueError):
        ledger_bound(np.array([1.0]), np.array([True, False]))
