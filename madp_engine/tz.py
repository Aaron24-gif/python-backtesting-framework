"""Epoch-second time-zone arithmetic with the standard library only.

Works on int64 epoch seconds and never touches pandas datetime resolution, so results do not
depend on the pandas version (pandas 3 changed default datetime units). Offsets are resolved
once per distinct hour; every zone used here (America/New_York, Europe/Athens) changes offset
only on whole-hour boundaries.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

_EPOCH = datetime(1970, 1, 1)
NAT_SECONDS = np.iinfo(np.int64).min // 10**9      # what pandas NaT became after `asi8 // 1e9`


def _hours(x):
    x = np.asarray(x, dtype=np.int64)
    uh, inv = np.unique(x // 3600, return_inverse=True)
    return x, uh, inv.reshape(x.shape)


def wall_to_utc(wall_epoch, tz: ZoneInfo):
    """Naive wall-clock epoch seconds in `tz` -> (utc, bad, offset_after, gap).

    bad: the wall hour is a DST gap or overlap; gap: it is a spring-forward gap (fold=0 offset is the
    smaller one); offset_after: offset in force one hour later, used to shift gap stamps forward.
    """
    x, uh, inv = _hours(wall_epoch)
    off, after = np.empty(len(uh), np.int64), np.empty(len(uh), np.int64)
    bad, gap = np.zeros(len(uh), bool), np.zeros(len(uh), bool)
    for i, h in enumerate(uh):
        d = _EPOCH + timedelta(seconds=int(h) * 3600)
        o0 = d.replace(tzinfo=tz, fold=0).utcoffset()
        o1 = d.replace(tzinfo=tz, fold=1).utcoffset()
        off[i], bad[i], gap[i] = int(o0.total_seconds()), o0 != o1, o0 < o1
        after[i] = int((d + timedelta(hours=1)).replace(tzinfo=tz).utcoffset().total_seconds())
    return x - off[inv], bad[inv], after[inv], gap[inv]


def utc_offset(utc_epoch, tz: ZoneInfo) -> np.ndarray:
    """Offset (seconds) of `tz` at each UTC instant."""
    x, uh, inv = _hours(utc_epoch)
    off = np.array([int(datetime.fromtimestamp(int(h) * 3600, tz=tz).utcoffset().total_seconds()) for h in uh],
                   np.int64)
    return off[inv]


def is_dst(utc_epoch, tz: ZoneInfo) -> np.ndarray:
    x, uh, inv = _hours(utc_epoch)
    d = np.array([bool(datetime.fromtimestamp(int(h) * 3600, tz=tz).dst()) for h in uh], bool)
    return d[inv]


def naive(epoch: int) -> datetime:
    """Epoch seconds -> naive datetime (wall-clock reading, no zone)."""
    return _EPOCH + timedelta(seconds=int(epoch))


def epoch_of(dt: datetime) -> int:
    """Naive datetime (read as UTC / wall clock) -> epoch seconds."""
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return int((dt - _EPOCH) // timedelta(seconds=1))
