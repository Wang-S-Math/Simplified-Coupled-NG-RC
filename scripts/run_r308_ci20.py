# -*- coding: utf-8 -*-
"""r308b: N=20 bootstrap CIs for the merged Table (raw / TE / SINDy).

run_auc_bootstrap.py consumes a single module-level RNG in a fixed order, so a
CI depends on how many bootstraps ran before it.  For the new N=20 cells we
therefore use a FRESH generator per score matrix (seed 12345, B=1000), which is
independent of call order and reproducible on its own.  The CIs already printed
for N=7/10 are left as published (they come from run_auc_bootstrap.py and
run_zw_aux.py).  Re-deriving N=7/10 here with the per-matrix seed is reported
only to confirm the published values are within bootstrap noise.

Writes out/r308_ci20.json.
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

OUT = os.path.join(_ROOT, "results")
SEED, B = 12345, 1000


def ci(S, W, seed=SEED, B=B):
    """Percentile CI of the AUC under node resampling, fresh RNG per matrix."""
    rng = np.random.default_rng(seed)
    n = S.shape[0]
    lab = (W > 0.01)
    aucs = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        Sb, Wb = S[np.ix_(idx, idx)], lab[np.ix_(idx, idx)]
        m = idx[:, None] != idx[None, :]
        a = auc(Sb[m], Wb[m])
        if np.isfinite(a):
            aucs.append(a)
    a = np.array(aucs)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


zw = json.load(open(os.path.join(OUT, "zw_scores.json")))
zvv = json.load(open(os.path.join(OUT, "zw_scores_val.json")))
n20 = json.load(open(os.path.join(OUT, "n20_scores.json")))
ab = json.load(open(os.path.join(OUT, "auc_bootstrap.json")))
syn = json.load(open(os.path.join(OUT, "sindy_infer.json")))

res = {"protocol": "node bootstrap B=1000, fresh default_rng(12345) per score "
                   "matrix (order-independent); percentile 2.5/97.5"}

# ---------- new cells: N=20 ----------
W20, _, _ = exp.load_repo(20)
mats20 = {
    "raw": -np.array(zw["20"]["DE"], float),
    "centred": np.array(zvv["20"]["de_raw_rc"]["S"], float) if "S" in zvv["20"]["de_raw_rc"] else None,
    "te": np.array(n20["te"]["S"], float),
    "sindy": np.array(n20["sindy"]["S"], float),
}
# centred score matrix is not stored in zw_scores_val; rebuild from DE_val
if mats20["centred"] is None:
    DE_val = np.array(zvv["20"]["DE_val"], float)
    mask = ~np.eye(20, dtype=bool)
    L = np.where(mask, np.log(DE_val), np.nan)
    rowmean = np.nanmean(L, axis=1, keepdims=True)
    mats20["centred"] = np.where(mask, (rowmean - L), 0.0)   # row_centre sign: -(L - rowmean)

res["N20"] = {}
for name, S in mats20.items():
    m = ~np.eye(20, dtype=bool)
    a = auc(S[m], (W20 > 0.01)[m])
    lo, hi = ci(S, W20)
    res["N20"][name] = {"AUC": round(a, 3), "CI": [round(lo, 3), round(hi, 3)]}
    print(f"N=20 {name:8s} AUC={a:.3f} CI[{lo:.3f},{hi:.3f}]", flush=True)

# ---------- confirmation only: N=7/10 with the per-matrix seed ----------
for N in (7, 10):
    W, _, _ = exp.load_repo(N)
    best = json.load(open(os.path.join(OUT, "base_best.json")))
    mm = {"raw": -np.array(zw[str(N)]["DE"], float),
          "centred": None,
          "te": np.array(best[str(N)]["te"]["S"], float),
          "sindy": np.array(syn[str(N)]["S"], float)}
    DE_val = np.array(zvv[str(N)]["DE_val"], float)
    mk = ~np.eye(N, dtype=bool)
    L = np.where(mk, np.log(DE_val), np.nan)
    rm = np.nanmean(L, axis=1, keepdims=True)
    mm["centred"] = np.where(mk, (rm - L), 0.0)   # row_centre sign: -(L - rowmean)
    res[f"N{N}_confirm"] = {}
    for name, S in mm.items():
        mk = ~np.eye(N, dtype=bool)
        a = auc(S[mk], (W > 0.01)[mk])
        lo, hi = ci(S, W)
        ref = ab[str(N)].get("te" if name == "te" else ("sindy" if name == "sindy" else name))
        res[f"N{N}_confirm"][name] = {"AUC": round(a, 3), "CI": [round(lo, 3), round(hi, 3)],
                                      "published": None if ref is None else [round(ref["AUC"], 3), round(ref["ci_lo"], 3), round(ref["ci_hi"], 3)]}
        print(f"N={N} {name:8s} AUC={a:.3f} CI[{lo:.3f},{hi:.3f}]  published={res[f'N{N}_confirm'][name]['published']}", flush=True)

json.dump(res, open(os.path.join(OUT, "r308_ci20.json"), "w"), indent=1)
print("wrote", os.path.join(OUT, "r308_ci20.json"))
