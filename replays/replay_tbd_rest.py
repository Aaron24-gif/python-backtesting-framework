"""MADP-A01 wave 1, family TBD-REST: the 18 resting-stop rules of tiktok_tradebydata_v1 inside the frozen
72-rule family (BH across all 72 val p-values). Original gates 1-6 from SPEC.md; post-freeze beta addendum
reported separately exactly as published.

A   reproduce: historical tbd.py / run.py / cfd_batch20 engine imported read-only, unmodified -> base ledgers
    must equal ledgers/<name>.pkl; result columns must equal tables/results.csv.
B5  D5 only: stop-entry fill honours STRESS["delay"] (fill at the open of trigger + k). Changes S2 only.
B6  D6 only: in the fill minute of an INTRABAR stop-entry fill the target is not credited (stop still checked,
    adverse-first) and a target reached through an open is filled AT the target (limit cap) everywhere.
C   D5 + D6.
The other 54 rules keep their published values (their paths do not call entry_stop_fill; D6's target cap is
monotone for them and is queued, not replayed).

usage: python -I replay_tbd_rest.py <P_root> <out_dir> [--synthetic]
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from math import erf
from pathlib import Path

import numpy as np
import pandas as pd

P = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SYNTH = "--synthetic" in sys.argv
OUT.mkdir(parents=True, exist_ok=True)
HIST = P / "tiktok_tradebydata_v1"
REST = ["678806", "988054", "352790", "957654", "916630", "170390", "049750", "510294", "831830", "661078",
        "337878", "768258", "634435", "489366", "162518", "584598", "126870", "656982"]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RN = load_module("tbd_run_hist", HIST / "run.py")
T, E = RN.T, RN.E
import book as BK  # noqa: E402  (resolved from the historical folder RN put on sys.path)

ORIG_FILL, ORIG_SCAN = E.entry_stop_fill, E.scan
CFG = dict(d5=False, d6=False)
STATE = dict(last_intrabar_fill=None, n_fill=0, n_fillmin_tp_denied=0, n_tp_capped=0, n_delay_moved=0)


def fill_patched(m, side, a, b, level):
    r = ORIG_FILL(m, side, a, b, level)
    if r is None:
        STATE["last_intrabar_fill"] = None
        return None
    i, px = r
    STATE["n_fill"] += 1
    k = E.STRESS["delay"]
    if CFG["d5"] and k > 0:
        j = min(i + k, m.n - 1)
        STATE["n_delay_moved"] += 1
        STATE["last_intrabar_fill"] = None          # fill at an open: the whole bar is after the fill
        return j, float(m.o[j] + (m.sp[j] if side > 0 else 0.0))
    gapped = (m.o[i] + m.sp[i] >= level) if side > 0 else (m.o[i] <= level)
    STATE["last_intrabar_fill"] = None if gapped else i
    return i, px


def scan_patched(m, side, a, b, stop=None, tp=None):
    if not CFG["d6"]:
        return ORIG_SCAN(m, side, a, b, stop, tp)
    intrabar = STATE["last_intrabar_fill"] is not None and a == STATE["last_intrabar_fill"]
    STATE["last_intrabar_fill"] = None
    if b <= a:
        return None
    if intrabar:
        hs = stop is not None and ((m.l[a] <= stop) if side > 0 else (m.h[a] + m.sp[a] >= stop))
        ht = tp is not None and ((m.h[a] >= tp) if side > 0 else (m.l[a] + m.sp[a] <= tp))
        if hs:
            return a, float(stop), "SL"
        if ht:
            STATE["n_fillmin_tp_denied"] += 1
        a = a + 1
        if b <= a:
            return None
    r = ORIG_SCAN(m, side, a, b, stop, tp)
    if r is not None and r[2] == "TP" and tp is not None and r[1] != tp:
        STATE["n_tp_capped"] += 1
        return r[0], float(tp), "TP"
    return r


E.entry_stop_fill = fill_patched
E.scan = scan_patched


def score_rule(S, modes):
    key = S["key"]
    d0, d1, v0, v1 = (pd.Timestamp(x) for x in RN.SPLIT[RN.split(key)])
    if key == "TG:US500":
        d0 = pd.Timestamp("2019-01-01")
    res = {"vid": S["vid"], "name": S["name"], "key": key, "tpl": S["tpl"]}
    base = RN.run_one(S, "base")
    msp = float(np.median(T.m1(key).sp0))
    base["net_S3"] = base.net - RN.stopfills(base, S) * msp / base.mid_in
    sA = RN.daily(base, key)
    for nm, col in (("A", "net"), ("S3", "net_S3"), ("G", "gross")):
        s = sA if col == "net" else RN.daily(base, key, col)
        for sp, (a, b) in (("dev", (d0, d1)), ("val", (v0, v1))):
            for k, v in RN.stats(s, a, b).items():
                res[f"{sp}_{nm}_{k}"] = v
    tin = pd.DatetimeIndex(base.t_in)
    res["val_trades"] = int(((tin >= v0) & (tin <= v1 + pd.Timedelta(days=1))).sum())
    vb = base[tin >= v0]
    res["val_reasons"] = json.dumps(vb.reason.value_counts().to_dict())
    for mode in modes:
        df = RN.run_one(S, mode)
        s = RN.daily(df, key, "gross" if mode == "placebo" else "net")
        for sp, (a, b) in (("dev", (d0, d1)), ("val", (v0, v1))):
            st = RN.stats(s, a, b)
            res[f"{sp}_{mode}_mean"] = st["mean"]
            res[f"{sp}_{mode}_t"] = st["t"]
    return res, base


def gates(R):
    p = R["val_A_t"].apply(lambda t: 0.5 * (1 - erf(t / math.sqrt(2))) if pd.notna(t) else 1.0).to_numpy()
    o = np.argsort(p)
    q = np.empty_like(p)
    k, run_min = len(p), 1.0
    for rank in range(k, 0, -1):
        i = o[rank - 1]
        run_min = min(run_min, p[i] * k / rank)
        q[i] = run_min
    R = R.copy()
    R["val_q_BH"] = q
    g = pd.DataFrame({
        "g1_dev_pos": R.dev_A_mean > 0,
        "g2_val_t_q": (R.val_A_t >= 2.0) & (R.val_q_BH <= 0.10),
        "g3_val_sr": R.val_A_sr >= 0.5,
        "g4_stress": (R.val_cost2_mean > 0) & (R.val_delay1_mean > 0) & (R.val_S3_mean > 0),
        "g5_trades": R.val_trades >= 100,
        "g6_placebo": R.get("val_placebo_t", pd.Series(np.nan, index=R.index)).abs().fillna(0) < 2,
    })
    core = g.g1_dev_pos & g.g2_val_t_q & g.g3_val_sr & g.g4_stress & g.g6_placebo
    R = pd.concat([R, g], axis=1)
    R["verdict"] = np.where(core & g.g5_trades, "CANDIDATE", np.where(core, "LEAD", "FAIL"))
    return R


def main():
    t0 = time.time()
    pub = pd.read_csv(HIST / "tables" / "results.csv", dtype={"vid": str})
    fin = pd.read_csv(HIST / "tables" / "results_final.csv", dtype={"vid": str})
    specs = {S["vid"]: S for S in BK.B}
    rest = [specs[v] for v in REST] if not SYNTH else [specs["352790"], specs["162518"]]
    if SYNTH:
        sp_ = importlib.util.spec_from_file_location("tbd_selftest_hist", HIST / "selftest.py")
        ST = importlib.util.module_from_spec(sp_)
        sp_.loader.exec_module(ST)
        E.SYNTH = ST.synth
        RN.SPLIT = {g: ("2018-01-01", "2019-12-31", "2020-01-01", "2020-09-30") for g in ("TG", "FX")}
    rest.sort(key=lambda s: s["key"])
    configs = {"A": dict(d5=False, d6=False), "B5": dict(d5=True, d6=False),
               "B6": dict(d5=False, d6=True), "C": dict(d5=True, d6=True)}
    rows, repro, counters, trades = [], [], [], []
    last_key = None
    for S in rest:
        if S["key"] != last_key:
            T.reset_cache()
            last_key = S["key"]
        modes = ("cost2", "delay1") + (("placebo",) if S["tpl"] in ("clock", "levels") else ())
        for cfg, flags in configs.items():
            CFG.update(flags)
            for k in ("n_fill", "n_fillmin_tp_denied", "n_tp_capped", "n_delay_moved"):
                STATE[k] = 0
            m = modes if cfg != "B5" else ("delay1",)
            res, base = score_rule(S, m)
            if cfg == "B5":   # base/cost2/placebo are identical to A under D5 alone
                a = next(r for r in rows if r["vid"] == S["vid"] and r["config"] == "A")
                for c in a:
                    if c not in res and c not in ("config",):
                        res[c] = a[c]
            res["config"] = cfg
            rows.append(res)
            counters.append(dict(vid=S["vid"], config=cfg, **{k: STATE[k] for k in STATE if k.startswith("n_")}))
            base = base.assign(vid=S["vid"], config=cfg)
            trades.append(base)
            if cfg == "A" and not SYNTH:
                old = pd.read_pickle(HIST / "ledgers" / f"{S['name']}.pkl")
                same = len(old) == len(base) and np.allclose(old.net.to_numpy(), base.net.to_numpy(), atol=1e-12, rtol=0) \
                    and (old.reason.astype(str).to_numpy() == base.reason.astype(str).to_numpy()).all()
                pr = pub[pub.vid == S["vid"]].iloc[0]
                cols = ["dev_A_mean", "val_A_mean", "val_A_t", "val_cost2_mean", "val_delay1_mean", "val_S3_mean"]
                dmax = max(abs(float(pr[c]) - float(res[c])) for c in cols)
                repro.append(dict(vid=S["vid"], ledger_identical=bool(same), n_old=len(old), n_new=len(base),
                                  results_maxdiff=dmax))
        print(S["vid"], S["key"], round(time.time() - t0), "s", flush=True)
    E.entry_stop_fill, E.scan = ORIG_FILL, ORIG_SCAN
    X = pd.DataFrame(rows)
    X.to_csv(OUT / "tbd_rest_results_by_config.csv", index=False)
    pd.DataFrame(counters).to_csv(OUT / "tbd_rest_engine_counters.csv", index=False)
    pd.DataFrame(repro).to_csv(OUT / "tbd_rest_reproduction.csv", index=False)
    pd.concat(trades).to_pickle(OUT / "tbd_rest_trades.pkl")
    if SYNTH:
        print(X[["vid", "config", "val_A_mean", "val_delay1_mean"]].to_string(index=False))
        return
    # gates per configuration, BH over the full 72 (54 published + 18 replayed)
    gcols = ["vid", "name", "dev_A_mean", "val_A_t", "val_A_sr", "val_cost2_mean", "val_delay1_mean", "val_S3_mean",
             "val_trades", "val_placebo_t"]
    out = []
    for cfg in configs:
        R = pub[gcols].copy()
        sub = X[X.config == cfg].set_index("vid")
        for v in sub.index:
            for c in gcols[2:]:
                if c in sub.columns:
                    R.loc[R.vid == v, c] = sub.loc[v, c]
        G = gates(R)
        G["config"] = cfg
        out.append(G[G.vid.isin(REST)])
    Gall = pd.concat(out)
    Gall = Gall.merge(fin[["vid", "verdict_final" if "verdict_final" in fin.columns else "verdict"]].rename(
        columns={"verdict_final": "published_final", "verdict": "published_final"}), on="vid", how="left")
    Gall.to_csv(OUT / "tbd_rest_gates_by_config.csv", index=False)
    piv = Gall.pivot(index="vid", columns="config", values="verdict")
    piv["published_final"] = Gall.drop_duplicates("vid").set_index("vid").published_final
    piv.to_csv(OUT / "tbd_rest_verdicts.csv")
    print(piv.to_string())
    (OUT / "resources.json").write_text(json.dumps(dict(seconds=round(time.time() - t0, 1)), indent=1))


if __name__ == "__main__":
    main()
