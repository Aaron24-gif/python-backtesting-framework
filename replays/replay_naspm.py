"""MADP-A01 wave 1, family NASPM: nas_pm_breakout_v1 F1 (Telegram/devstore USTEC), dev 2018-22 and internal
2023..2026-05-21. F2 (fresh 2026-05-22..11-13) stays CLOSED and is not touched.

A  reproduce: historical run.py/pmb.py imported read-only and unmodified; run_scoring on the published loader
   -> signals and ledgers must equal out/signals_*.csv.gz and out/ledger_*.csv (discrete fields exact,
   prices/R within 1e-9).
B  single correction (D2): identical pipeline; the loader's index is replaced by the TRUE New York wall clock
   (devstore UTC -> recover server stamp -> server - 7 h), via substack_leads_v1.common.devstore_true_utc
   (the existing, already reviewed correction). Nothing else changes.
C  = B (pmb's own fill engine scans the fill bar, takes gap stops at the open and caps targets; no other
   verified defect on this path).

usage: python -I replay_naspm.py <P_root> <out_dir> [--synthetic]
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SYNTH = "--synthetic" in sys.argv
OUT.mkdir(parents=True, exist_ok=True)
HIST = P / "nas_pm_breakout_v1"
ARMS = [("PM04", "4R"), ("PM04", "8R"), ("PM08", "4R"), ("PM08", "8R")]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def corrected_loader(RN, true_utc):
    def load_f1_true():
        z = np.load(RN.STORE)
        assert int(z["t"][-1]) <= RN.CUT_ET.value, "devstore passes the cutoff"
        t_true = true_utc(z["utc"].astype(np.int64))
        et = pd.DatetimeIndex(t_true.astype("datetime64[ns]")).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
        df = pd.DataFrame(dict(o=z["o"], h=z["h"], l=z["l"], c=z["c"], sp=z["sp"].astype(float)), index=et)
        dup = int(df.index.duplicated(keep="first").sum())
        df = df[~df.index.duplicated(keep="first")].sort_index()
        df = df[df.index <= RN.CUT_ET]
        moved = int((pd.DatetimeIndex(z["t"].astype("datetime64[ns]")) != et).sum())
        load_f1_true.audit = dict(rows=int(len(z["t"])), stamps_moved=moved, duplicates_after_shift=dup)
        return df
    return load_f1_true


def synthetic_store(path: Path):
    """Two DST-mismatch weeks and two normal weeks of synthetic USTEC minutes in devstore format (EU-rule stamps)."""
    rng = np.random.default_rng(20261220)
    days = pd.bdate_range("2021-03-08", "2021-04-02")
    srv = []
    for d in days:  # server wall 11:00..23:00 = NY 04:00..16:00
        srv += list(pd.date_range(d + pd.Timedelta(hours=11), d + pd.Timedelta(hours=23), freq="1min", inclusive="left"))
    srv = pd.DatetimeIndex(srv)
    # builder (EU rule): utc = server - 2h, or -3h from the last Sunday of March
    eu = np.where(srv >= pd.Timestamp("2021-03-28 03:00"), 3, 2)
    utc = srv.asi8 - eu * 3600 * 10**9
    et = pd.DatetimeIndex(utc).tz_localize("UTC").tz_convert("America/New_York").tz_localize(None)
    n = len(srv)
    c = 13000 + np.cumsum(rng.standard_t(4, n) * 2)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.exponential(1.0, n)
    l = np.minimum(o, c) - rng.exponential(1.0, n)
    np.savez(path, t=et.asi8, utc=utc, o=o, h=h, l=l, c=c, vol=np.ones(n), sp=np.full(n, 1.0), bar_min=np.ones(n),
             price=np.array("bid"), cost_real=np.array(False), tick=np.array(0.01))


def metrics(S: pd.DataFrame, RN, key: str, seed: int) -> dict:
    if not len(S):
        return dict(n=0)
    y = RN.costs(S, key, "F1")["primary"]
    wk = S["week"].to_numpy()
    wb = RN.week_boot(y, wk, seed)
    g = S[f"{key}_pts"].to_numpy(float) / S.R.to_numpy(float)
    win = y[y != 0]
    yrs = pd.Series(y, index=pd.to_datetime(S.date).dt.year).groupby(level=0).mean().round(3).to_dict()
    pf = win[win > 0].sum() / -win[win < 0].sum() if (win < 0).any() else np.inf
    return dict(n=int(len(y)), mean_net_R=round(float(np.mean(y)), 4), mean_gross_R=round(float(np.mean(g)), 4),
                lo95=round(wb.get("lo95", np.nan), 4), hi95=round(wb.get("hi95", np.nan), 4),
                win_rate=round(float((y > 0).mean()), 3), zero=int((y == 0).sum()),
                avg_win=round(float(win[win > 0].mean()), 3) if (win > 0).any() else np.nan,
                avg_loss=round(float(win[win < 0].mean()), 3) if (win < 0).any() else np.nan,
                pf=round(float(pf), 3), p_fav_first=round(float((S.race1R.astype(str) == 'fav').mean()), 3), by_year=yrs)


def main():
    t0 = time.time()
    RN = load_module("naspm_run_hist", HIST / "run.py")
    SB = load_module("substack_common_hist", P / "substack_leads_v1" / "common.py")
    if SYNTH:
        store = OUT / "synthetic_devstore_USTEC.npz"
        synthetic_store(store)
        RN.STORE = store
        RN.PERIODS = {"dev": ("F1", "2021-03-08", "2021-04-02")}
        names = ["dev"]
    else:
        names = ["dev", "internal"]
    orig_loader = RN.load_f1
    true_utc = SB.devstore_true_utc
    res = {}
    for tag, loader in (("A", orig_loader), ("B", corrected_loader(RN, true_utc))):
        RN.load_f1 = loader
        d = OUT / tag
        res[tag] = RN.run_scoring(names, ["PM04", "PM08"], d)
        if tag == "B":
            (OUT / "clock_audit.json").write_text(json.dumps(loader.audit, indent=1))
    rows, diffs = [], []
    for n in names:
        for pm in ("PM04", "PM08"):
            SA = res["A"][(n, pm)][1].reset_index(drop=True)
            SBt = res["B"][(n, pm)][1].reset_index(drop=True)
            if not SYNTH:   # A vs published
                pub = pd.read_csv(HIST / "out" / f"signals_{n}_{pm}.csv.gz")
                same_len = len(pub) == len(SA)
                disc = ["date", "side", "entry_min", "4R_reason", "8R_reason"]
                exact = same_len and all((pub[c].astype(str).to_numpy() == SA[c].astype(str).to_numpy()).all() for c in disc)
                num = max(float(np.nanmax(np.abs(pub[c].to_numpy(float) - SA[c].to_numpy(float)))) for c in
                          ("entry", "R", "stop", "4R_pts", "8R_pts")) if same_len else np.inf
            else:
                exact, num = True, 0.0
            m = SA.merge(SBt, on="date", how="outer", suffixes=("_a", "_b"), indicator=True)
            for _, r in m.iterrows():
                if r["_merge"] == "left_only":
                    ch = "removed"
                elif r["_merge"] == "right_only":
                    ch = "added"
                else:
                    keys = ("side", "entry_min", "entry", "stop", "4R_pts", "8R_pts")
                    ch = "same" if all((r[f"{k}_a"] == r[f"{k}_b"]) or (pd.isna(r[f"{k}_a"]) and pd.isna(r[f"{k}_b"]))
                                       for k in keys) else "altered"
                if ch != "same":
                    diffs.append(dict(period=n, pm=pm, date=r["date"], change=ch,
                                      side_a=r.get("side_a"), side_b=r.get("side_b"),
                                      entry_min_a=r.get("entry_min_a"), entry_min_b=r.get("entry_min_b"),
                                      R4_pts_a=r.get("4R_pts_a"), R4_pts_b=r.get("4R_pts_b")))
            for key in ("4R", "8R"):
                for tag, S in (("A", SA), ("B", SBt)):
                    rows.append(dict(period=n, arm=f"{pm}/{key}", run=tag, reproduces_published=bool(exact),
                                     max_num_diff=num, **metrics(S, RN, key, 20261203)))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "naspm_metrics.csv", index=False)
    D = pd.DataFrame(diffs)
    D.to_csv(OUT / "naspm_event_diffs.csv", index=False)
    summ = D.groupby(["period", "pm", "change"]).size().to_dict() if len(D) else {}
    (OUT / "summary.json").write_text(json.dumps(dict(diff_counts={str(k): v for k, v in summ.items()},
                                                      seconds=round(time.time() - t0, 1)), indent=1))
    print(R[["period", "arm", "run", "reproduces_published", "n", "mean_net_R", "lo95", "hi95"]].to_string(index=False))
    print(summ)


if __name__ == "__main__":
    main()
