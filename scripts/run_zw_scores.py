# -*- coding: utf-8 -*-
"""r303: Z&W-2025 score matrices for the manuscript rewrite.

Stores, for N = 7, 10, 20, 50:
  * DE      : raw in-sample training errors of the T2 (self + one candidate)
              predictor, fit on the 10k training block, lambda = 1e-4
              (identical screening block used for TE/SINDy in base_best);
  * t       : single-threaded screening time, N(N-1) fits (same bookkeeping
              as the criterion/te/sindy rows of Tables XVIII-XX);
  * AUC(-DE): training-block ranking AUC over all ordered pairs;
  * M1      : row-mean operating point  (keep DeltaE_ij < row mean)
              -> TP/FP/FN/F1, edges, closed-loop VPS [q1,q3] under the
              authoritative Dec-8 estimator;
  * ROC5    : retrospective ROC point on -DE with FPR <= 5%
              (labels used for the threshold only, same convention as the
              other tables).
Score for ranking/ROC is s_ij = -DE_ij (lower error = stronger evidence).
Usage: python run_zw_scores.py [N ...]   (default 7 10 20 50)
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
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from scngrc import exp
import run_zj_table_r274 as Z
from run_infer import auc
from run_base_table import operating_point
import run_zw2025_repro as ZW

OUT = os.path.join(_ROOT, "results", "zw_scores.json")


def scores_for(N):
    W, Xtr, Xte = exp.load_repo(N)
    tr = Xtr[:Z.N_TR]
    n = N
    t0 = time.perf_counter()
    DE = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if j != i:
                DE[i, j] = ZW.train_mse(tr, i, j)
    t = time.perf_counter() - t0
    return W, Xtr, Xte, DE, t


def run(N):
    W, Xtr, Xte, DE, t = scores_for(N)
    mask = ~np.eye(N, dtype=bool)
    lab = (W > 0.01)
    S = -DE
    res = {"DE": DE.tolist(), "t_screen": round(t, 1),
           "AUC": round(auc(S[mask], lab[mask]), 3)}
    print(f"N={N}: screening {t:.1f}s  AUC(-DE)={res['AUC']}", flush=True)

    # M1 row-mean operating point
    keep = ZW.rowmask(DE, "M1")
    Wk = keep.astype(float)
    tp = int((keep & lab & mask).sum())
    fp = int((keep & ~lab & mask).sum())
    fn = int((~keep & lab & mask).sum())
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    r = Z.evaluate_dec8(Wk, Xtr, Xte, N)
    res["M1"] = dict(tp=tp, fp=fp, fn=fn, f1=round(f1, 3),
                     edges=tp + fp, zero_indegree=r["zero_indegree"],
                     vps=round(r["vps"], 1), q1=round(r["q1"], 1),
                     q3=round(r["q3"], 1))
    print(f"  M1 : TP={tp}/{tp+fn} FP={fp} VPS={res['M1']['vps']}", flush=True)

    # retrospective ROC, FPR <= 5%
    (tp_, fp_, fn_, cov, thr), n_pos, n_neg = operating_point(S, W)
    Wk5 = ((S >= thr) & mask).astype(float)
    r5 = Z.evaluate_dec8(Wk5, Xtr, Xte, N)
    res["ROC5"] = dict(tp=tp_, fp=fp_, fn=fn_, cov=round(cov, 3),
                       thr=float(thr),
                       vps=round(r5["vps"], 1), q1=round(r5["q1"], 1),
                       q3=round(r5["q3"], 1),
                       zero_indegree=r5["zero_indegree"])
    print(f"  ROC5: TP={tp_}/{n_pos} FP={fp_} thr={thr:.6g} "
          f"VPS={res['ROC5']['vps']}", flush=True)

    truth = Z.evaluate_dec8(W, Xtr, Xte, N)
    res["truth"] = dict(vps=round(truth["vps"], 1),
                        q1=round(truth["q1"], 1), q3=round(truth["q3"], 1))
    return res


if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[1:]] or [7, 10, 20, 50]
    out = {"protocol": "Z&W 2025 DeltaE: in-sample training error of T2 scng "
                       "predictor (self + candidate j), fit 10k block, "
                       "lambda 1e-4; score s=-DE; M1 = keep DE < row mean; "
                       "closed-loop VPS via evaluate_dec8; ROC5 retrospective"
                       " at FPR<=5%",
           "screen_fits": "N(N-1) ridge fits, single BLAS thread"}
    if os.path.exists(OUT):
        out.update(json.load(open(OUT)))
    for N in Ns:
        out[str(N)] = run(N)
        json.dump(out, open(OUT, "w"), indent=1)
        print(f"wrote {OUT}", flush=True)
    print("ALL DONE", flush=True)
