# -*- coding: utf-8 -*-
"""r299 Exp3: prediction-oriented threshold sweep at N=20 for three scores.

Grid K = 10, 20, ..., 380 (38 candidate graphs per method), top-K ordered pairs
by score; every graph evaluated with the Dec-8 estimator
(run_zj_table_r274.evaluate_dec8: fit 10 000 / val 4 000, lambda 1e-1..1e-10
by validation rollout with fitting-block S, 20 test starts, 600-step cap).

Usage:  python run_infer_sweep_n20.py [criterion,te,sindy,kcov,all]
  kcov evaluates the exact first-coverage graphs (K_cov) off the grid
Writes results/infer_sweep_n20.json (merges into an existing file).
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
N = 20
GRID = list(range(10, 381, 10))
OUTPATH = os.path.join(OUT, "infer_sweep_n20.json")


def load_scores():
    sc = {}
    d = json.load(open(os.path.join(OUT, "infer_extra.json")))
    sc["criterion"] = (np.array(d["20"]["G_out"], float), float(d["20"]["cost"]))
    p = os.path.join(OUT, "n20_scores.json")
    if os.path.exists(p):
        d2 = json.load(open(p))
        if "te" in d2:
            sc["te"] = (np.array(d2["te"]["S"], float), float(d2["te"]["t"]))
        if "sindy" in d2:
            sc["sindy"] = (np.array(d2["sindy"]["S"], float), float(d2["sindy"]["t"]))
    return sc


def sweep_one(method, S, W, Xtr, Xte):
    pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
    vals = np.array([S[i, j] for i, j in pairs])
    order = np.argsort(-vals, kind="stable")
    n_true = int((W > 0.01).sum())
    rows = []
    for K in GRID:
        Wk = np.zeros((N, N))
        for t in order[:K]:
            i, j = pairs[t]
            Wk[i, j] = 1.0
        t0 = time.perf_counter()
        r = Z.evaluate_dec8(Wk, Xtr, Xte, N)
        dt = time.perf_counter() - t0
        tp = int(sum(1 for (i, j) in pairs if Wk[i, j] > 0 and W[i, j] > 0.01))
        fp = K - tp
        fn = n_true - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        rows.append(dict(K=K, thr=float(vals[order[K - 1]]), tp=tp, fp=fp,
                         fn=fn, f1=round(f1, 4), lam=float(r["lam"]),
                         val=round(float(r["val"]), 3),
                         vps=round(float(r["vps"]), 3),
                         q1=round(float(r["q1"]), 3),
                         q3=round(float(r["q3"]), 3),
                         nfeat=round(float(r["nfeat"]), 2),
                         zero_indegree=int(r["zero_indegree"]),
                         t=round(dt, 2)))
        print("  N=20 %-9s K=%3d val=%6.1f vps=%6.1f [%.0f,%.0f] fn=%2d fp=%2d (%.1fs)"
              % (method, K, r["val"], r["vps"], r["q1"], r["q3"], fn, fp, dt),
              flush=True)
    return rows


if __name__ == "__main__":
    want = (sys.argv[1].split(",") if len(sys.argv) > 1 else
            ["criterion", "te", "sindy"])
    W, Xtr, Xte = exp.load_repo(N)
    res = {}
    if os.path.exists(OUTPATH):
        res = json.load(open(OUTPATH))
    # r472: always refresh the truth row (the old guard kept a pre-alignment value)
    t0 = time.perf_counter()
    r = Z.evaluate_dec8(W, Xtr, Xte, N)
    res["truth"] = dict(edges=int((W > 0.01).sum()), val=round(r["val"], 3),
                        vps=round(r["vps"], 3), q1=round(r["q1"], 3),
                        q3=round(r["q3"], 3), lam=float(r["lam"]),
                        nfeat=round(r["nfeat"], 2),
                        t=round(time.perf_counter() - t0, 2))
    json.dump(res, open(OUTPATH, "w"), indent=1)
    print("truth N=20", res["truth"], flush=True)
    sc = load_scores()
    res["grid"] = GRID
    for m in want:
        if m not in sc:
            print("score not ready:", m, flush=True)
            continue
        S, tscore = sc[m]
        print("=== N=20", m, "scoring time %.1fs" % tscore, flush=True)
        t0 = time.perf_counter()
        rows = sweep_one(m, S, W, Xtr, Xte)
        res.setdefault("t_score", {})[m] = round(tscore, 2)
        res.setdefault("t_sweep", {})[m] = round(time.perf_counter() - t0, 1)
        res[m] = rows
        json.dump(res, open(OUTPATH, "w"), indent=1)
        print("wrote", OUTPATH, m, flush=True)
    # r472: exact first-coverage rank (not necessarily on the K grid of 10s)
    if "kcov" in want or "all" in want:
        for m in ("criterion", "te", "sindy"):
            if m not in sc:
                continue
            S, _ = sc[m]
            pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
            vals = np.array([S[i, j] for i, j in pairs])
            order = np.argsort(-vals, kind="stable")
            ranks = {tuple(pairs[t]): r + 1 for r, t in enumerate(order)}
            k_cov = max(ranks[(i, j)] for (i, j) in pairs if W[i, j] > 0.01)
            if k_cov in GRID:
                row = next(r for r in res[m] if r["K"] == k_cov)
            else:
                Wk = np.zeros((N, N))
                for t in order[:k_cov]:
                    i, j = pairs[t]
                    Wk[i, j] = 1.0
                t0 = time.perf_counter()
                r = Z.evaluate_dec8(Wk, Xtr, Xte, N)
                dt = time.perf_counter() - t0
                n_true = int((W > 0.01).sum())
                tp = int(sum(1 for (i, j) in pairs
                             if Wk[i, j] > 0 and W[i, j] > 0.01))
                fp = k_cov - tp
                fn = n_true - tp
                f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
                row = dict(K=k_cov, thr=float(vals[order[k_cov - 1]]), tp=tp,
                           fp=fp, fn=fn, f1=round(f1, 4), lam=float(r["lam"]),
                           val=round(float(r["val"]), 3),
                           vps=round(float(r["vps"]), 3),
                           q1=round(float(r["q1"]), 3),
                           q3=round(float(r["q3"]), 3),
                           nfeat=round(float(r["nfeat"]), 2),
                           zero_indegree=int(r["zero_indegree"]),
                           t=round(dt, 2))
            res.setdefault("kcov_exact", {})[m] = row
            json.dump(res, open(OUTPATH, "w"), indent=1)
            print(f"kcov_exact {m}: K={k_cov} val={row['val']} vps={row['vps']} "
                  f"[{row['q1']},{row['q3']}] ({row.get('t')}s)", flush=True)
    print("ALL DONE", flush=True)
