"""Targeted synthetic check of the D6 patch (fill-minute TP denied, stop kept, target cap). No market data."""
import sys
from types import SimpleNamespace as NS
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1], "synthetic_out", "--synthetic"]
import importlib.util
sp = importlib.util.spec_from_file_location("rp", "replay_tbd_rest.py"); rp = importlib.util.module_from_spec(sp); sp.loader.exec_module(rp)
def mk(o, h, l, s=0.0):
    o, h, l = map(np.array, (o, h, l)); return NS(o=o, h=h, l=l, c=o, sp=np.full(len(o), s), n=len(o))
out = {}
# buy stop at 100.5 triggers intrabar in bar 1 whose high reaches TP 102; bar 2 opens at 103 (gap through TP)
m = mk([100, 100.0, 103.0], [100.2, 102.2, 103.5], [99.8, 99.9, 102.9])
for d6 in (False, True):
    rp.CFG.update(d5=False, d6=d6); rp.STATE["last_intrabar_fill"] = None
    f = rp.fill_patched(m, 1, 0, 3, 100.5); r = rp.scan_patched(m, 1, f[0], 3, 99.5, 102.0)
    out[f"tp_case_d6={d6}"] = (f, r)
# stop touched in the fill minute is still taken
m2 = mk([100, 100.0, 100.0], [100.2, 100.8, 100.3], [99.8, 99.0, 99.9])
rp.CFG.update(d5=False, d6=True); rp.STATE["last_intrabar_fill"] = None
f = rp.fill_patched(m2, 1, 0, 3, 100.5); out["stop_case"] = (f, rp.scan_patched(m2, 1, f[0], 3, 99.2, 104.0))
# delay moves the fill to the next open
rp.CFG.update(d5=True, d6=False); rp.E.STRESS["delay"] = 1
out["delay_case"] = rp.fill_patched(m, 1, 0, 3, 100.5); rp.E.STRESS["delay"] = 0
# no protective stop (stop=None): must not crash; fill-minute TP still denied
rp.CFG.update(d5=False, d6=True); rp.STATE["last_intrabar_fill"] = None
f = rp.fill_patched(m, 1, 0, 3, 100.5); out["nostop_case"] = rp.scan_patched(m, 1, f[0], 3, None, 102.0)
rp.STATE["last_intrabar_fill"] = None
f = rp.fill_patched(m, -1, 0, 3, 99.85); out["nostop_short"] = rp.scan_patched(m, -1, f[0], 3, None, None)
for k, v in out.items(): print(k, v)
assert out["tp_case_d6=False"][1] == (1, 102.0, "TP")          # historical: TP credited in fill minute
assert out["tp_case_d6=True"][1] == (2, 102.0, "TP")           # repaired: next bar, capped at the target
assert out["stop_case"][1] == (1, 99.2, "SL")
assert out["delay_case"] == (2, 103.0)
assert out["nostop_case"] == (2, 102.0, "TP")
print("D6/D5 patch checks OK")
