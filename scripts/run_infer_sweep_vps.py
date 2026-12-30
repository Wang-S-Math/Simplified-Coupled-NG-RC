# -*- coding: utf-8 -*-
"""r297: prediction performance across inference thresholds.

Question: the asymmetry (missing edges hurt, redundant ones cost little)
suggests a prediction-oriented way to pick a candidate topology: lower the
inference threshold towards a permissive candidate set, and choose the
threshold by validation forecasting performance rather than by recovery.

Experiment (proposal 2026-12-21, section 4.6):
  * three scores: the Granger-inspired predictive-dependency criterion
    (out-of-sample G_out, infer.json), transfer entropy (base_best.json te)
    and SINDy STLSQ (sindy_infer.json), at N = 7 and N = 10;
  * for each score, sweep the absolute threshold through the sorted scores,
    i.e. retain the top-K ordered pairs, K = 1 .. N(N-1); each K defines a
    candidate adjacency W_hat and an SCNG-RC forecast (T2 library on the
    candidate in-neighbours);
  * evaluation follows the authoritative Dec-8 estimator of
    run_zj_table_r274.evaluate_dec8 (fitting-block S normalisation): fit 10 000 /
    validation 4 000, lambda 1e-1..1e-10 half-decades by validation rollout,
    test VPS median over 20 test starts, 600-step cap;
  * for every K we record validation VPS `val` (mean over validation starts
    at the lambda selected by validation) and test VPS `vps` [q1,q3], plus
    the recovery counts FP/FN/F1 against the true adjacency.
Threshold selection by validation VPS is done in the analysis step:
K* = argmax_K val, then the test VPS at K* is reported (ground truth is
used only for the post-hoc FP/FN/F1 columns and the coverage marker).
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

OUT = os.path.join(_ROOT, "results")


def scores_for(N):
    inf = json.load(open(os.path.join(OUT, "infer.json")))
    bb = json.load(open(os.path.join(OUT, "base_best.json")))
    sd = json.load(open(os.path.join(OUT, "sindy_infer.json")))
    return {
        "criterion": np.array(inf[str(N)]["G_out"], float),
        "te": np.array(bb[str(N)]["te"]["S"], float),
        "sindy": np.array(sd[str(N)]["S"], float),
    }


def sweep_one(N, method, S, W, Xtr, Xte):
    n = N
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    vals = np.array([S[i, j] for i, j in pairs])
    order = np.argsort(-vals, kind="stable")
    n_true = int((W > 0.01).sum())
    rows = []
    for K in range(1, n * (n - 1) + 1):
        Wk = np.zeros((n, n))
        for t in order[:K]:
            i, j = pairs[t]
            Wk[i, j] = 1.0
        t0 = time.perf_counter()
        r = Z.evaluate_dec8(Wk, Xtr, Xte, n)
        tp = int(sum(1 for (i, j) in pairs if Wk[i, j] > 0 and W[i, j] > 0.01))
        fp = K - tp
        fn = n_true - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        rows.append(dict(
            K=K, thr=float(vals[order[K - 1]]),
            tp=tp, fp=fp, fn=fn, f1=round(f1, 4),
            lam=float(r["lam"]), val=round(float(r["val"]), 3),
            vps=round(float(r["vps"]), 3), q1=round(float(r["q1"]), 3),
            q3=round(float(r["q3"]), 3), vps_mean=round(float(r["vps_mean"]), 3),
            nfeat=round(float(r["nfeat"]), 2),
            zero_indegree=int(r["zero_indegree"]),
            t=round(time.perf_counter() - t0, 2)))
        if K % 10 == 0 or K == n * (n - 1):
            print(f"  N={N} {method:9s} K={K:3d}/{n*(n-1)} val={r['val']:6.1f} "
                  f"vps={r['vps']:6.1f} fn={fn:3d} fp={fp:3d} "
                  f"({time.perf_counter() - t0:4.1f}s)", flush=True)
    return rows


if __name__ == "__main__":
    outpath = os.path.join(OUT, "infer_sweep_vps.json")
    res = {"protocol": dict(
        est="run_zj_table_r274.evaluate_dec8 (fitting-block S normalisation)",
        n_fit=Z.N_TR, n_roll=Z.N_ROLL, n_starts=Z.N_ST,
        lam_grid=[float(x) for x in Z.LAMS],
        scores="criterion: infer.json G_out; te: base_best.json te.S; sindy: sindy_infer.json S",
        sweep="top-K ordered pairs by score, K=1..N(N-1); thr = K-th score",
    )}
    for N in (7, 10):
        W, Xtr, Xte = exp.load_repo(N)
        truth = Z.evaluate_dec8(W, Xtr, Xte, N)
        res[str(N)] = {"truth": dict(
            edges=int((W > 0.01).sum()),
            val=round(float(truth["val"]), 3),
            vps=round(float(truth["vps"]), 3),
            q1=round(float(truth["q1"]), 3), q3=round(float(truth["q3"]), 3),
            lam=float(truth["lam"]))}
        assert abs(truth["vps"] - (384.0 if N == 7 else 342.5)) < 0.06, truth
        for method, S in scores_for(N).items():
            print(f"=== N={N} {method}", flush=True)
            res[str(N)][method] = sweep_one(N, method, S, W, Xtr, Xte)
            json.dump(res, open(outpath, "w"), indent=1)
            print(f"wrote {outpath} (N={N}, {method})", flush=True)
    print("ALL DONE", flush=True)
