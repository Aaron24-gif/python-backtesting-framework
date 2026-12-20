"""MADP-A01 wave 1, family GEOM: geometry Stage 3 family-wise null.

A  reproduce: historical analyse.py (imported read-only by path, unmodified) -> dev grid t (vs stage3_grid.csv)
   and both permutation bars in the original call order and seed (vs stage3_out.txt, 2 dp).
B  single correction: identical code, identical RNG stream (same shifts/permutations), outcome weights
   np.repeat instead of np.tile. Nothing else changes.
C  all verified corrections: = B (D2 clock does not enter this family: entries are a fixed bar grid with no
   session conditioning; see IMPACT.md).

Later windows (2023-24, 2025-26) are spent: they are NOT recomputed here; only released summaries are cited.

usage: python -I replay_geometry.py <P_root> <out_dir> [--synthetic]
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SYNTH = "--synthetic" in sys.argv
OUT.mkdir(parents=True, exist_ok=True)
CUTOFF_NY = np.datetime64("2026-05-21T23:59:59").astype("datetime64[s]").astype(np.int64)
ENGINE = Path(__file__).resolve().parents[1]   # repository root (madp_engine)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def perm_max_t_fixed(A, states, Y, K, kind):
    """Copy of analyse.perm_max_t with ONE change: np.repeat(y, F) instead of np.tile(y, F)."""
    keys = [(y, H) for y in A.YS for H in A.HS]
    Ymat = np.stack([Y[k] for k in keys], 1)
    Y2 = Ymat ** 2
    n, ncol = Ymat.shape
    packed, NS, _, _ = A.combined_codes(states, K)
    tot, tot2 = Ymat.sum(0), Y2.sum(0)
    F = len(A.FAMS)
    mx = np.empty(A.NPERM)
    for b in range(A.NPERM):
        if kind == "shift":
            off = int(A.RNG.integers(1, n - 1))
            cc = np.roll(packed, off, axis=0).ravel()
        else:
            cc = packed[A.RNG.permutation(n)].ravel()
        na = np.bincount(cc, minlength=NS).astype(float)
        sa = np.stack([np.bincount(cc, weights=np.repeat(Ymat[:, j], F), minlength=NS) for j in range(ncol)], 1)
        sa2 = np.stack([np.bincount(cc, weights=np.repeat(Y2[:, j], F), minlength=NS) for j in range(ncol)], 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            nb = n - na
            ma = sa / na[:, None]
            mb = (tot - sa) / nb[:, None]
            va = (sa2 - na[:, None] * ma ** 2) / (na[:, None] - 1)
            vb = ((tot2 - sa2) - nb[:, None] * mb ** 2) / (nb[:, None] - 1)
            tt = np.abs((ma - mb) / np.sqrt(va / na[:, None] + vb / nb[:, None]))
        tt[(na < A.MIN_N) | (nb < A.MIN_N), :] = np.nan
        mx[b] = np.nanmax(tt)
    return mx


def scalar_check(A, states, Y, K, off, sys_engine):
    """Independent scalar reference (madp_engine) vs the fixed packed path at one fixed shift."""
    sys.path.insert(0, str(sys_engine))
    from madp_engine.inference import group_stats_packed, group_stats_scalar
    codes = np.stack([states[f][0] for f in A.FAMS], 1)
    codes = np.roll(codes, off, axis=0)
    y = Y[("y2", 3)]
    ref = group_stats_scalar(codes, y, [K[f] for f in A.FAMS])
    fast = group_stats_packed(codes, y, [K[f] for f in A.FAMS])
    return max(float(np.max(np.abs(r - z))) for r, z in zip(ref, fast))


def published_bars():
    txt = (P / "geometry" / "stage3_out.txt").read_text(encoding="utf-8", errors="replace")
    sh = [float(x) for x in re.findall(r"circular shift\s+([\d.]+)", txt)]
    pm = [float(x) for x in re.findall(r"label shuffle\s+([\d.]+)", txt)]
    return dict(zip(["XAUUSD", "USTEC", "US30", "US500"], zip(sh, pm)))


def main():
    t0 = time.time()
    A = load_module("geom_analyse_hist", P / "geometry" / "analyse.py")
    if SYNTH:
        rng = np.random.default_rng(20261220)
        A.NPERM = 40
    pub = published_bars()
    grid_pub = pd.read_csv(P / "geometry" / "stage3_grid.csv")
    K = {"F1": 6, "F2": 18, "F3": 6, "F4": 6, "F5": 6, "F6": 6, "F7": 6, "F8": 6}
    A.RNG = np.random.default_rng(20260910)          # fresh stream exactly as at import time
    import copy
    rows, cells, log = [], [], []
    rng_fixed = None
    for sym in A.SYMS:
        if SYNTH:
            n = 6000
            d = {"ts": np.arange(n) * 4500 + 1_514_851_200}
            for f in ("f_mag", "f_atr_lvl", "f_dir_eff", "f_range_exp", "f_close_loc", "f_wick_imb", "f_mom_con", "f_vol_acc"):
                d[f] = rng.random(n) * 2
            d["f_dir"] = (rng.random(n) < 0.5).astype(int)
            for y in A.YS:
                for H in A.HS:
                    d[f"{y}_{H}"] = rng.standard_t(4, n) if y == "y1" else np.abs(rng.standard_t(4, n))
        else:
            d = A.load(sym)
            assert int(d["ts"].max()) <= CUTOFF_NY, "feature cache passes the cutoff"
            log.append(dict(sym=sym, rows=int(len(d["ts"])), max_ts=int(d["ts"].max()), decision="ACCEPTED"))
        dev = A.slice_d(d, d["ts"] < A.DEV_END) if not SYNTH else d
        edges = {nm: list(np.quantile(dev["f_" + nm], [1 / 3, 2 / 3]))
                 for nm in ("dir_eff", "range_exp", "close_loc", "wick_imb", "mom_con", "vol_acc")}
        edges["atr"] = list(np.quantile(dev["f_atr_lvl"], [1 / 3, 2 / 3]))
        st = A.make_states(dev, edges)
        Y = A.yset(dev)
        tdev, info = A.grid_t(st, Y, K)
        # ---- A: grid reproduction
        if not SYNTH:
            g = grid_pub[grid_pub.sym == sym].reset_index(drop=True)
            same_n = bool((g.n.to_numpy() == np.array([i[4] for i in info])).all())
            dt = np.nanmax(np.abs(g.t.to_numpy() - tdev))
            both_nan = bool((np.isnan(g.t.to_numpy()) == np.isnan(tdev)).all())
        else:
            same_n, dt, both_nan = True, 0.0, True
        # ---- A and B share the RNG stream: snapshot the generator state before each null
        state0 = copy.deepcopy(A.RNG.bit_generator.state)
        old_s = A.perm_max_t(st, Y, K, "shift")
        old_p = A.perm_max_t(st, Y, K, "perm")
        state_after = copy.deepcopy(A.RNG.bit_generator.state)
        A.RNG.bit_generator.state = state0
        new_s = perm_max_t_fixed(A, st, Y, K, "shift")
        new_p = perm_max_t_fixed(A, st, Y, K, "perm")
        assert A.RNG.bit_generator.state == state_after, "fixed path consumed a different random stream"
        par = scalar_check(A, st, Y, K, 1234, ENGINE)
        b_old_s, b_old_p = np.percentile(old_s, 95), np.percentile(old_p, 95)
        b_new_s, b_new_p = np.percentile(new_s, 95), np.percentile(new_p, 95)
        a = np.abs(tdev)
        ys = np.array([i[2] for i in info])
        Hs = np.array([i[3] for i in info])
        testable = np.isfinite(tdev)
        dup = (ys == "y3") & (Hs == 1)
        rec = dict(sym=sym, testable=int(testable.sum()), dup_y3_H1=int((dup & testable).sum()),
                   grid_n_exact=same_n, grid_t_maxdiff=float(dt), grid_nan_pattern=both_nan,
                   pub_shift=pub.get(sym, (np.nan,))[0], pub_perm=pub.get(sym, (np.nan, np.nan))[1],
                   rep_shift=round(float(b_old_s), 4), rep_perm=round(float(b_old_p), 4),
                   new_shift=round(float(b_new_s), 4), new_perm=round(float(b_new_p), 4),
                   scalar_parity_maxdiff=par)
        for y in A.YS:
            m = (ys == y) & testable
            rec[f"old_cross_{y}"] = int((a[m] > b_old_s).sum())
            rec[f"new_cross_{y}"] = int((a[m] > b_new_s).sum())
            rec[f"maxabs_{y}"] = round(float(np.nanmax(a[m])), 3)
        rec["new_cross_scale_distinct"] = int(((a > b_new_s) & testable & ~dup & (ys != "y1")).sum())
        rows.append(rec)
        for k, (fam, lab, y, H, nn) in enumerate(info):
            if testable[k] and ((a[k] > b_old_s) != (a[k] > b_new_s)):
                cells.append(dict(sym=sym, fam=fam, state=lab, y=y, H=H, n=nn, t_dev=round(float(tdev[k]), 3),
                                  old_bar=round(float(b_old_s), 3), new_bar=round(float(b_new_s), 3),
                                  change="added" if a[k] > b_new_s else "removed"))
        print(json.dumps(rec), flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "geometry_bars_and_counts.csv", index=False)
    pd.DataFrame(cells).to_csv(OUT / "geometry_changed_cells.csv", index=False)
    (OUT / "access_log.json").write_text(json.dumps(log, indent=1))
    (OUT / "resources.json").write_text(json.dumps(dict(seconds=round(time.time() - t0, 1)), indent=1))


if __name__ == "__main__":
    main()
