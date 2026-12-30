# -*- coding: utf-8 -*-
"""Resumable per-(case,seed) runner for the remaining Table XIV rows."""
import os, sys, json, time
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path: sys.path.insert(0, _p)
import r420_scope as R
import run_infer_scope_final as F
from run_scope_zj_r274 import perturbed, cc_of

case, sd = sys.argv[1], int(sys.argv[2])
OUT = os.path.join(_ROOT, "results", "scope_r420_%s_s%d.json" % (case, sd))
if os.path.exists(OUT):
    print("exists", OUT, flush=True); sys.exit(0)
kind, eps, nl = dict((t, (k, e, n)) for t, k, e, n in R.CASES)[case]
t0 = time.time()
X, W = R.make_record(kind, eps, nl, sd)
rec = {"case": case, "seed": sd, "vps": {}, "med": {}, "lam": {}}
cols = {"scng": cc_of(W), "acng": F.all_cc(W)}
cols["z"] = cc_of(perturbed(W, "z", R.DRAW_BASE + sd))
cols["j"] = cc_of(perturbed(W, "j", R.DRAW_BASE + sd))
for col, cc in cols.items():
    r = R.fit_col(X, kind, 3, 2000, cc)
    rec["vps"][col] = r["vps"]
    rec["med"][col] = r.get("med")
    rec["lam"][col] = r["lam"]
    print("  %s %s s%d %s vps=%.2f med=%.2f (%.0fs)" % (case, col, sd, col, r["vps"], r.get("med", 0), time.time() - t0), flush=True)
rec["secs"] = round(time.time() - t0, 1)
json.dump(rec, open(OUT, "w"), indent=1)
print("wrote", OUT, flush=True)
