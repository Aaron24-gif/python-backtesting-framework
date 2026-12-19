"""Inject each known historical defect and show the acceptance tests detect it."""
import functools

import numpy as np
import pytest

import madp_engine.clock as clock
import madp_engine.inference as inference
import madp_engine.orders as orders
from legacy.conventions import L1_group_sums_tile, L2_eu_rule_server_to_utc

from . import test_data_clock as tdc
from . import test_economics_inference as tei
from . import test_orders as tor


def _with_legacy(monkeypatch, conv):
    real = orders.simulate

    @functools.wraps(real)
    def patched(b, o, legacy=()):
        return real(b, o, legacy=tuple(legacy) + (conv,))
    monkeypatch.setattr(tor, "simulate", patched)


@pytest.mark.parametrize("conv,test", [
    ("L3_inert_delay", tor.test_delay_changes_a_qualifying_fill),
    ("L4_skip_fill_bar", tor.test_stop_entry_then_stop_in_same_minute_is_taken),
    ("L5_gap_at_level", tor.test_long_adverse_gap_beyond_minus_one),
    ("L8_target_gap_at_open", tor.test_target_gap_is_capped_at_limit),
])
def test_order_defects_are_caught(monkeypatch, conv, test):
    test()                                  # passes with the audit conventions
    _with_legacy(monkeypatch, conv)
    with pytest.raises(AssertionError):
        test()                              # fails with the historical convention


def test_geometry_tile_defect_is_caught(monkeypatch):
    def tiled(codes, y, K):
        return L1_group_sums_tile(np.where(codes < 0, 0, codes), y, K)
    monkeypatch.setattr(tei, "group_stats_packed", tiled)
    with pytest.raises(AssertionError):
        tei.test_packed_matches_scalar("shift")


def test_eu_clock_defect_is_caught(monkeypatch):
    monkeypatch.setattr(tdc, "tg_server_to_utc", L2_eu_rule_server_to_utc)
    with pytest.raises(AssertionError):
        tdc.test_tg_clock_is_ny_plus_7_all_year()


def test_unknown_legacy_name_rejected():
    from .helpers import mk
    b = mk([(100, 100.2, 99.8, 100.0)] * 3)
    with pytest.raises(orders.OrderError):
        orders.simulate(b, orders.Order(1, orders.MARKET, 0, stop=99), legacy=("nope",))
