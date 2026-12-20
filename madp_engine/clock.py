"""Clock conversion with an explicit transform version (contract 1).

Verified convention for the Telegram (TG) broker M1 exports: New York wall time equals
server wall time minus seven hours, all year (the server follows US DST). Trial10 MT5
data is already UTC. The older "devstore" builder used an EU EET/EEST rule, which is 60
minutes late in the US/EU DST-mismatch weeks. That rule lives in `legacy/` for forensic
reproduction only.

A transform is recorded in `Bars.meta["clock"]`. Applying a transform to data that already
carries one raises: corrections are never applied twice.
"""
from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np

from .bars import Bars, DataError
from .tz import is_dst, utc_offset, wall_to_utc

NY = ZoneInfo("America/New_York")
TG_SERVER_MINUS_NY = 7 * 3600
TRANSFORM_TG = "tg_server_minus7h_to_utc/v1"


def tg_server_to_utc(server_wall_epoch: np.ndarray) -> np.ndarray:
    """Server wall clock (naive epoch seconds) -> true UTC epoch seconds."""
    ny_wall = np.asarray(server_wall_epoch, dtype=np.int64) - TG_SERVER_MINUS_NY
    utc, bad, _, _ = wall_to_utc(ny_wall, NY)
    if bad.any():
        raise DataError(f"{int(bad.sum())} stamps fall in a NY DST gap/overlap; cannot convert unambiguously")
    return utc


def eu_rule_utc_to_true_utc(eu_rule_utc_epoch: np.ndarray) -> np.ndarray:
    """Repair stamps produced by the legacy EU-rule builder (contract 1, wave 2).

    The builder read TG server wall time as Europe/Athens and stored the resulting UTC. Rebuild the server wall clock
    (UTC + Athens offset at that instant), then apply the verified NY + 7 h rule. Never apply to stamps that were not
    produced by that builder; the result differs from the input by 0 or exactly 3600 s.
    """
    u = np.asarray(eu_rule_utc_epoch, dtype=np.int64)
    return tg_server_to_utc(u + utc_offset(u, ZoneInfo("Europe/Athens")))


def utc_to_ny_wall(utc_epoch: np.ndarray) -> np.ndarray:
    """True UTC epoch seconds -> NY wall clock expressed as naive epoch seconds."""
    u = np.asarray(utc_epoch, dtype=np.int64)
    return u + utc_offset(u, NY)


def apply_tg_clock(b: Bars) -> Bars:
    """Convert a TG server-stamped bar set to UTC exactly once."""
    if b.meta.get("clock"):
        raise DataError(f"clock already transformed ({b.meta['clock']}); refusing double correction")
    out = Bars(tg_server_to_utc(b.t), b.o, b.h, b.l, b.c, b.sp, b.zero_spread, "UTC", dict(b.meta))
    out.meta["clock"] = TRANSFORM_TG
    return out


def verify_corrected(t_fix_utc: np.ndarray, server_wall_epoch: np.ndarray) -> bool:
    """Verify a stored corrected stamp array against its own server stamps (never re-correct)."""
    if len(t_fix_utc) != len(server_wall_epoch):
        raise DataError("corrected stamp array length differs from its price arrays")
    return bool(np.array_equal(np.asarray(t_fix_utc, np.int64), tg_server_to_utc(server_wall_epoch)))


def in_window(ny_wall_epoch: np.ndarray, start_hm: tuple[int, int], end_hm: tuple[int, int]) -> np.ndarray:
    """Half-open wall-clock window [start, end) on minute-START stamps.

    A bar stamped 07:59 belongs before an 08:00 window; the bar stamped 08:00 is inside.
    """
    sec = np.asarray(ny_wall_epoch, np.int64) % 86400
    a = start_hm[0] * 3600 + start_hm[1] * 60
    e = end_hm[0] * 3600 + end_hm[1] * 60
    return (sec >= a) & (sec < e)


def mismatch_week(utc_epoch: np.ndarray) -> np.ndarray:
    """True where the US and EU DST states differ (the weeks the EU-rule builder is late)."""
    u = np.asarray(utc_epoch, np.int64)
    return is_dst(u, NY) != is_dst(u, ZoneInfo("Europe/Athens"))
