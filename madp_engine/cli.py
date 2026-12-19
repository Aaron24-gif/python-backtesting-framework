"""Deterministic offline command line: validate, reproduce, compare, report.

    python -m madp_engine.cli validate-synthetic
    python -m madp_engine.cli validate   --npz BARS.npz --manifest MANIFEST.json
    python -m madp_engine.cli reproduce  --adapter PATH/TO/adapter.py --spec SPEC.json --out DIR
    python -m madp_engine.cli compare    --a A.csv --b B.csv --key event_id --fields f1,f2 --out DIFF.csv
    python -m madp_engine.cli report     --decisions DECISIONS.csv

Private replays read local, physically cut inputs given on the command line; nothing here
downloads data or talks to a broker.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from . import schema
from .bars import Bars, validate
from .economics import CostModel, exec_gross_R, ledger
from .inference import group_stats_packed, group_stats_scalar
from .manifest import Manifest, bounded_check
from .orders import MARKET, STOP, Order, simulate

SEED = 20261220


def synthetic_bars(n: int, seed: int, sp: float = 0.05) -> Bars:
    rng = np.random.default_rng(seed)
    c = 100 + np.cumsum(rng.standard_t(5, n) * 0.05)
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) + rng.exponential(0.03, n)
    l = np.minimum(o, c) - rng.exponential(0.03, n)
    t = 1_700_000_000 - 1_700_000_000 % 60 + 60 * np.arange(n)
    return Bars(t, o, h, l, c, np.full(n, sp), zero_spread="genuine")


def cmd_validate_synthetic(_a) -> int:
    b = synthetic_bars(20_000, SEED)
    rep = validate(b)
    rng = np.random.default_rng(SEED + 1)
    worst_id, n_tr, gross = 0.0, 0, []
    for i in rng.integers(0, b.n - 400, 500):
        side = int(rng.choice([-1, 1]))
        kind = MARKET if rng.random() < 0.5 else STOP
        lvl = b.c[i] + side * 0.1 if kind == STOP else None
        ref = lvl if kind == STOP else b.o[i] + (b.sp[i] if side > 0 else 0)
        o = Order(side, kind, int(i), level=lvl, expire=int(i) + 30, stop=ref - side * 0.3,
                  target=ref + side * 0.6, exit_at=int(i) + 240, slip=0.01)
        r = simulate(b, o)
        if not r.resolved:
            continue
        L = ledger(r, b.sp[r.fill_idx], b.sp[r.exit_idx], 0.01, CostModel())
        worst_id = max(worst_id, L.identity_error())
        gross.append(exec_gross_R(r))
        n_tr += 1
    codes = rng.integers(0, 4, size=(3000, 3))
    y = rng.normal(size=3000)
    par = max(float(np.max(np.abs(x - z))) for x, z in
              zip(group_stats_scalar(codes, y, [4, 4, 4]), group_stats_packed(codes, y, [4, 4, 4])))
    out = dict(bars=rep, trades=n_tr, max_cost_identity_error=worst_id, packed_scalar_max_diff=par,
               mean_exec_gross_R=float(np.mean(gross)))
    print(json.dumps(out, indent=1))
    ok = worst_id < 1e-9 and par < 1e-9 and n_tr > 100
    return 0 if ok else 1


def cmd_validate(a) -> int:
    z = np.load(a.npz)
    m = Manifest(**{k: (tuple(map(tuple, v)) if k == "blocked" else tuple(v) if isinstance(v, list) else v)
                    for k, v in json.loads(Path(a.manifest).read_text()).items()})
    b = Bars(z["t"], z["o"], z["h"], z["l"], z["c"], z["sp"], zero_spread=m.zero_spread, tz=m.tz)
    bounded_check(b, m)
    print(json.dumps(validate(b, spread_rel_bounds=m.spread_rel_bounds), indent=1))
    return 0


def cmd_reproduce(a) -> int:
    spec = importlib.util.spec_from_file_location("adapter", a.adapter)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return int(mod.main(json.loads(Path(a.spec).read_text()), Path(a.out)) or 0)


def cmd_compare(a) -> int:
    import pandas as pd
    A, B = pd.read_csv(a.a), pd.read_csv(a.b)
    key = a.key.split(",")
    fields = a.fields.split(",")
    m = A.merge(B, on=key, how="outer", suffixes=("_a", "_b"), indicator=True)
    m["change"] = m["_merge"].map({"left_only": "removed", "right_only": "added", "both": "same"})
    both = m["_merge"] == "both"
    for f in fields:
        x, y = m[f + "_a"], m[f + "_b"]
        num = pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y)
        diff = (~np.isclose(x, y, atol=a.tol, equal_nan=True)) if num else (x.astype(str) != y.astype(str))
        m.loc[both & diff, "change"] = "altered"
    m.drop(columns="_merge").to_csv(a.out, index=False)
    print(m["change"].value_counts().to_dict())
    return 0


def cmd_report(a) -> int:
    import pandas as pd
    D = pd.read_csv(a.decisions, dtype=str).fillna("")
    sch = schema.load("decision_row")
    bad = {r["variant_id"]: e for r in D.to_dict("records") if (e := schema.errors(r, sch))}
    print(json.dumps(dict(rows=len(D), schema_errors=len(bad),
                          original_rejection=D["original_rejection"].value_counts().to_dict(),
                          next_action=D["next_action"].value_counts().to_dict()), indent=1))
    for k, e in list(bad.items())[:20]:
        print(k, e)
    return 1 if bad else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="madp_engine")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate-synthetic")
    v = sub.add_parser("validate"); v.add_argument("--npz", required=True); v.add_argument("--manifest", required=True)
    r = sub.add_parser("reproduce"); r.add_argument("--adapter", required=True); r.add_argument("--spec", required=True)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare"); c.add_argument("--a", required=True); c.add_argument("--b", required=True)
    c.add_argument("--key", required=True); c.add_argument("--fields", required=True); c.add_argument("--out", required=True)
    c.add_argument("--tol", type=float, default=1e-9)
    rp = sub.add_parser("report"); rp.add_argument("--decisions", required=True)
    a = p.parse_args(argv)
    return {"validate-synthetic": cmd_validate_synthetic, "validate": cmd_validate, "reproduce": cmd_reproduce,
            "compare": cmd_compare, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
