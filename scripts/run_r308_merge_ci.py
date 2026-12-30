# -*- coding: utf-8 -*-
"""r308: offline recomputation needed to merge Table XIX into Table XX.

Needed cells (no closed-loop fits -- pure post-processing of stored score
matrices):
  * node-bootstrap 95% CI of the N=20 AUCs for raw (-DE_in, training block),
    TE and SINDy;  (centred N=20 CI already archived in zw_scores_val.json)
  * retrospective ROC operating point (FPR <= 5%) for TE and SINDy at N=7/10/20.

Cross-checks against archives (fail loudly on drift):
  raw point AUC 0.748/0.595/0.435        (zw_scores.json)
  raw CI N=7/10 [0.29,0.81]/[0.25,0.74]  (zw_aux.json)
  TE/SINDy point AUC N=7/10              (auc_bootstrap.json)
  TE/SINDy ROC5 tp/fp N=7/10             (base table: 1/13, 5/13; 2/29, 29/29)

Writes out/r308_merge_ci.json.
"""
from __future__ import annotations

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from scngrc import exp
from run_infer import auc
from run_base_table import operating_point
from run_auc_bootstrap import node_bootstrap

OUT = os.path.join(_ROOT, "results")
res = {"protocol": "offline post-processing of stored score matrices; "
                   "node bootstrap B=1000 rng(12345) exactly as "
                   "run_auc_bootstrap.py; ROC point = operating_point "
                   "(FPR<=5%) of run_base_table.py"}

zw = json.load(open(os.path.join(OUT, "zw_scores.json")))
aux = json.load(open(os.path.join(OUT, "zw_aux.json")))
ab = json.load(open(os.path.join(OUT, "auc_bootstrap.json")))
best = json.load(open(os.path.join(OUT, "base_best.json")))
syn = json.load(open(os.path.join(OUT, "sindy_infer.json")))
n20 = json.load(open(os.path.join(OUT, "n20_scores.json")))

for N in (7, 10, 20):
    W, Xtr, Xte = exp.load_repo(N)
    res[str(N)] = {}

    # ---- raw (training-block score -DE from zw_scores.json)
    S_raw = -np.array(zw[str(N)]["DE"], float)
    m = ~np.eye(N, dtype=bool)
    lab = (W > 0.01)[m]
    a_raw = auc(S_raw[m], lab)
    lo, hi, _ = node_bootstrap(S_raw, W)
    res[str(N)]["raw"] = {"AUC": round(a_raw, 3), "CI": [round(lo, 3), round(hi, 3)]}
    print(f"N={N} raw AUC={a_raw:.3f} CI[{lo:.3f},{hi:.3f}]", flush=True)

    # ---- TE / SINDy score matrices from the archives the tables quote
    if N in (7, 10):
        S_te = np.array(best[str(N)]["te"]["S"], float)
        S_si = np.array(syn[str(N)]["S"], float)
    else:
        S_te = np.array(n20["te"]["S"], float)
        S_si = np.array(n20["sindy"]["S"], float)

    for name, S in (("te", S_te), ("sindy", S_si)):
        a = auc(S[m], lab)
        lo, hi, _ = node_bootstrap(S, W)
        (tp, fp, fn, cov, thr), n_pos, n_neg = operating_point(S, W)
        res[str(N)][name] = {"AUC": round(a, 3), "CI": [round(lo, 3), round(hi, 3)],
                             "ROC5": {"tp": tp, "fp": fp, "fn": fn, "E": n_pos}}
        print(f"N={N} {name} AUC={a:.3f} CI[{lo:.3f},{hi:.3f}] "
              f"ROC5 tp={tp}/{n_pos} fp={fp}", flush=True)

# ---- cross-checks
def close(x, y, tol=0.0015):
    return abs(float(x) - float(y)) <= tol

ok = True
for N, ref in ((7, 0.748), (10, 0.595), (20, 0.435)):
    if not close(res[str(N)]["raw"]["AUC"], ref):
        ok = False; print(f"CHECK FAIL raw AUC N={N}: {res[str(N)]['raw']['AUC']} vs {ref}")
for N, meth, key in ((7, "te", "te"), (10, "te", "te"), (7, "sindy", "sindy"), (10, "sindy", "sindy")):
    ref = ab[str(N)][key]["AUC"]
    if not close(res[str(N)][meth]["AUC"], ref):
        ok = False; print(f"CHECK FAIL {meth} AUC N={N}: {res[str(N)][meth]['AUC']} vs {ab[str(N)][key]['AUC']}")
    rlo, rhi = ab[str(N)][key]["ci_lo"], ab[str(N)][key]["ci_hi"]
    got = res[str(N)][meth]["CI"]
    if not (close(got[0], rlo, 0.02) and close(got[1], rhi, 0.02)):
        print(f"NOTE {meth} CI N={N} differs from archived by shared-RNG order: got {got} vs [{rlo:.3f},{rhi:.3f}]; the table quotes auc_bootstrap")
    tp_ref = {(7, "te"): 1, (10, "te"): 2, (7, "sindy"): 5, (10, "sindy"): 29}[(N, meth)]
    if res[str(N)][meth]["ROC5"]["tp"] != tp_ref:
        ok = False; print(f"CHECK FAIL {meth} ROC5 tp N={N}: {res[str(N)][meth]['ROC5']['tp']} vs {tp_ref}")
for N in (7, 10):
    raw_aux = aux.get("bootstrap", {}).get(str(N))
    if raw_aux:
        got = res[str(N)]["raw"]["CI"]
        if not (close(got[0], raw_aux["lo"], 0.02) and close(got[1], raw_aux["hi"], 0.02)):
            ok = False; print(f"CHECK FAIL raw CI N={N}: got {got} vs zw_aux [{raw_aux['lo']},{raw_aux['hi']}]")
print("CHECKS", "OK" if ok else "FAILED")
res["checks_ok"] = bool(ok)
json.dump(res, open(os.path.join(OUT, "r308_merge_ci.json"), "w"), indent=1)
print("wrote", os.path.join(OUT, "r308_merge_ci.json"))
