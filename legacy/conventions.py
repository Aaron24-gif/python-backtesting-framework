"""Historical engine conventions, reimplemented for FORENSIC REPRODUCTION ONLY.

Each function mirrors one behaviour of a historical engine closely enough to reproduce its
decisions, so a replay can toggle exactly one defect at a time. None of these is a valid
research convention. Source references are to the read-only historical tree (P).

| id  | historical location                         | behaviour reproduced                                   |
|-----|---------------------------------------------|--------------------------------------------------------|
| L1  | geometry/analyse.py:118-151 perm_max_t      | outcome weights np.tile instead of np.repeat           |
| L2  | qr/devstore.py (EU EET/EEST rule)           | server stamp -> UTC with EU DST (60 min late in mismatch weeks) |
| L3  | cfd_batch20_v1/engine.py:213-226            | stop fill ignores STRESS["delay"] (delay is inert)     |
| L4  | framework.py:206-209                        | resting (limit/stop) fills skip the fill bar entirely  |
| L5  | gauntlet/core.py:124-136                    | stop exit at the stop LEVEL even when the bar gaps through it |
| L6  | sleeve4/entropy.py:37-53                    | quintile edges estimated on the scored window          |
| L7  | cfd_batch20_v1/engine.py:~95                | unknown spread filled with a full-sample median        |
"""
from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


def L1_group_sums_tile(codes: np.ndarray, y: np.ndarray, K: list[int]):
    n, F = codes.shape
    offs = np.concatenate([[0], np.cumsum(K)[:-1]])
    flat = (codes + offs[None, :]).ravel()
    w = np.tile(y, F)                                   # the defect
    NS = int(np.sum(K))
    cnt = np.bincount(flat, minlength=NS).astype(float)
    tot = np.bincount(flat, weights=w, minlength=NS)
    tot2 = np.bincount(flat, weights=w * w, minlength=NS)
    return [np.stack([cnt[o:o + k], tot[o:o + k], tot2[o:o + k]], 1) for o, k in zip(offs, K)]


def L2_eu_rule_server_to_utc(server_wall_epoch: np.ndarray) -> np.ndarray:
    """Server wall interpreted as Europe/Athens-style EET/EEST (UTC+2 / UTC+3 on EU DST)."""
    from madp_engine.tz import NAT_SECONDS, wall_to_utc
    w = np.asarray(server_wall_epoch, np.int64)
    utc, bad, after, gap = wall_to_utc(w, ZoneInfo("Europe/Athens"))
    # pandas semantics reproduced: nonexistent -> shift_forward (first instant after the gap), ambiguous -> NaT
    shifted = (w // 3600 + 1) * 3600 - after
    utc = np.where(bad & gap, shifted, utc)
    return np.where(bad & ~gap, NAT_SECONDS, utc).astype(np.int64)


def L3_stop_fill_inert_delay(h_ask, l_bid, o_ask, o_bid, side, a, b, level, delay=0):
    """Mirror of entry_stop_fill: `delay` is accepted and ignored."""
    hit = (h_ask[a:b] >= level) if side > 0 else (l_bid[a:b] <= level)
    if not hit.any():
        return None
    i = a + int(np.argmax(hit))
    px = max(level, o_ask[i]) if side > 0 else min(level, o_bid[i])
    return i, float(px)


def L4_first_exit_bar(entry_type: str, j_in: int) -> int:
    return j_in if entry_type in ("market", "at_price") else j_in + 1


def L5_stop_exit_px(stop: float, bar_open: float, side: int) -> float:
    return stop                                         # ignores the gap


def L6_shannon_equalfreq(x: np.ndarray, bins: int = 5) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    edges = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1])
    cnt = np.bincount(np.searchsorted(edges, x, side="right"), minlength=bins).astype(float)
    p = cnt[cnt > 0] / cnt.sum()
    return float(-(p * np.log(p)).sum() / np.log(bins))


def L7_fill_spread_fullsample(sp: np.ndarray) -> np.ndarray:
    bad = ~np.isfinite(sp) | (sp <= 0)
    out = sp.copy()
    out[bad] = np.median(sp[~bad])                      # uses FUTURE spreads
    return out
