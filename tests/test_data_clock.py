from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from madp_engine.tz import epoch_of, naive

from legacy.conventions import L2_eu_rule_server_to_utc
from madp_engine.bars import Bars, DataError, validate
from madp_engine.clock import (apply_tg_clock, in_window, mismatch_week, tg_server_to_utc,
                               utc_to_ny_wall, verify_corrected)
from madp_engine.manifest import AccessLog, Cache, Manifest, bounded_check, cache_key
from madp_engine.timing import first_exec_after, htf_bars, latest_closed

from .helpers import mk


def ep(s):
    return epoch_of(datetime.fromisoformat(s))


def test_tg_clock_is_ny_plus_7_all_year():
    # 09:30 NY cash open: server 16:30 both in winter and summer
    for day, utc_h in (("2024-01-16", 14), ("2024-07-16", 13), ("2024-03-12", 13), ("2024-10-29", 13)):
        u = tg_server_to_utc(np.array([ep(f"{day} 16:30")]))[0]
        assert naive(u).hour == utc_h and naive(u).minute == 30


def test_mismatch_weeks_eu_rule_is_60_minutes_late():
    srv = np.array([ep("2024-03-12 16:30"), ep("2024-03-20 16:30"), ep("2024-04-10 16:30"),
                    ep("2024-10-29 16:30"), ep("2024-11-05 16:30")])
    good, old = tg_server_to_utc(srv), L2_eu_rule_server_to_utc(srv)
    diff = (old - good) // 60
    assert list(diff) == [60, 60, 0, 60, 0]
    assert list(mismatch_week(good)) == [True, True, False, True, False]


def test_no_double_correction():
    b = mk([(1, 1, 1, 1)] * 3, t0=ep("2024-03-12 16:30"))
    b1 = apply_tg_clock(b)
    with pytest.raises(DataError):
        apply_tg_clock(b1)
    srv = b.t
    assert verify_corrected(b1.t, srv)
    assert not verify_corrected(tg_server_to_utc(b1.t), srv)   # re-correcting is detected


def test_0800_boundary_half_open():
    t = np.array([ep("2024-01-16 07:59"), ep("2024-01-16 08:00"), ep("2024-01-16 08:59"), ep("2024-01-16 09:00")])
    assert list(in_window(t, (8, 0), (9, 0))) == [False, True, True, False]
    ny = utc_to_ny_wall(np.array([ep("2024-01-16 13:00")]))
    assert naive(ny[0]).hour == 8


def test_missing_bar_versus_flat_bar_and_weekend_stub():
    t0 = ep("2024-01-19 16:50")
    times = [t0 + 60 * k for k in range(5)] + [ep("2024-01-21 18:00") + 60 * k for k in range(3)]
    rows = [(100, 100.1, 99.9, 100)] * 4 + [(100, 100, 100, 100)] + [(100.5, 100.6, 100.4, 100.5)] * 3
    rep = validate(mk(rows, sp=0.1, times=times))
    assert rep["flat_bars"] == 1 and rep["missing_minute_gaps"] == 1 and rep["missing_minutes"] > 2000


def test_duplicate_and_dislocated_and_unit_fault():
    with pytest.raises(DataError):
        validate(mk([(1, 1, 1, 1)] * 2, times=[ep("2024-01-02"), ep("2024-01-02")]))
    with pytest.raises(DataError):
        validate(mk([(100, 99, 98, 100)]))                       # high below open
    rows = [(2000, 2000.5, 1999.5, 2000)] * 50
    validate(mk(rows, sp=0.3), spread_rel_bounds=(1e-5, 1e-3))
    with pytest.raises(DataError):                               # 10x point-unit fault in spread
        validate(mk(rows, sp=3.0), spread_rel_bounds=(1e-5, 1e-3))
    with pytest.raises(DataError):                               # 10x unit fault in price
        validate(mk([(2000, 2000.5, 1999.5, 2000), (200, 200.1, 199.9, 200)], sp=0.3))


def test_cutoff_blocked_dates_and_logging():
    cut = ep("2026-05-21 23:59")
    m = Manifest("TG", "unknown", "XAUUSD", "bid", 2, "UTC", cut, blocked=((ep("2025-03-03"), ep("2025-03-04")),))
    log = AccessLog()
    ok = mk([(1, 1, 1, 1)] * 3, t0=ep("2026-05-21 23:57"))
    bounded_check(ok, m, log, "unit test")
    with pytest.raises(DataError):
        bounded_check(mk([(1, 1, 1, 1)] * 3, t0=ep("2026-05-21 23:58")), m, log, "unit test")
    with pytest.raises(DataError):
        bounded_check(mk([(1, 1, 1, 1)] * 3, t0=ep("2025-03-03 10:00")), m, log, "unit test")
    assert [r["decision"] for r in log.rows] == ["ACCEPTED", "REFUSED", "REFUSED"]


def test_warm_and_cold_cache_cutoff():
    m_late = Manifest("TG", "u", "XAUUSD", "bid", 2, "UTC", ep("2026-08-24"))
    m_cut = Manifest("TG", "u", "XAUUSD", "bid", 2, "UTC", ep("2026-05-21 23:59"))
    c = Cache()
    k_late = cache_key(m_late, "abc", {"tf": 5}, "dev")
    c.put(k_late, m_late.cutoff_epoch, {"t": np.array([ep("2026-08-01")])})
    k_cut = cache_key(m_cut, "abc", {"tf": 5}, "dev")
    assert k_cut != k_late and c.get(k_cut, m_cut.cutoff_epoch) is None     # cold: miss, not reuse
    with pytest.raises(DataError):                                          # warm but stale cutoff
        c.get(k_late, m_cut.cutoff_epoch)
    c.mem[k_cut] = dict(t=np.array([ep("2026-08-01")]), __key__=np.array(k_cut),
                        __cutoff__=np.array(m_cut.cutoff_epoch))
    with pytest.raises(DataError):                                          # forged entry past cutoff
        c.get(k_cut, m_cut.cutoff_epoch)


def test_incomplete_htf_and_last_executable_signal():
    t0 = ep("2024-01-16 10:00")
    times = [t0 + 60 * k for k in range(60)] + [t0 + 3600 + 60 * k for k in range(20)]
    b = mk([(100, 100.1, 99.9, 100)] * 80, times=times)
    H = htf_bars(b, 60)
    assert list(H["complete"]) == [True, False]
    assert latest_closed(H["close_time"], H["complete"], t0 + 3600 + 30 * 60) == 0
    assert latest_closed(H["close_time"], H["complete"], t0 + 7200) == 0     # 2nd bar incomplete
    sess_end = t0 + 3600 + 20 * 60
    assert first_exec_after(b, sess_end, session_end=sess_end) == -1           # signal at the last bar close
    assert first_exec_after(b, t0 + 61) == 2
