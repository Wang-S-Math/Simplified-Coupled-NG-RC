# -*- coding: utf-8 -*-
"""r305: closed-loop top-K sweeps for the improved Granger-inspired scores.

Two rankings, each swept with the SAME machine as run_sweep_zw.py
(every K for N<20, grid 10..380 for N=20, evaluate_dec8, retrospective
K_cov when off-grid):

  de_raw_rc : validation-block error, row-centred (recommended variant)
  de_raw    : validation-block error, raw (shows row scale still hurts
              the global ranking even out of sample)

Writes out/infer_sweep_zw_improved.json.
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
GRID20 = list(range(10, 381, 10))


def order_of(S, N):
    pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
    vals = np.array([S[i, j] for i, j in pairs])
    order = np.argsort(-vals, kind="stable")
    return pairs, vals, order


def graph_at(order, pairs, K, N):
    Wk = np.zeros((N, N))
    for t in order[:K]:
        i, j = pairs[t]
        Wk[i, j] = 1.0
    return Wk


def one_eval(Wk, W, Xtr, Xte, N, K):
    pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
    n_true = int((W > 0.01).sum())
    t0 = time.perf_counter()
    r = Z.evaluate_dec8(Wk, Xtr, Xte, N)
    tp = int(sum(1 for (i, j) in pairs if Wk[i, j] > 0 and W[i, j] > 0.01))
    fp = int((Wk > 0).sum()) - tp
    fn = n_true - tp
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(K=K, tp=tp, fp=fp, fn=fn, f1=round(f1, 4),
                lam=float(r["lam"]), val=round(float(r["val"]), 3),
                vps=round(float(r["vps"]), 3), q1=round(float(r["q1"]), 3),
                q3=round(float(r["q3"]), 3),
                zero_indegree=int(r["zero_indegree"]),
                t=round(time.perf_counter() - t0, 2))


def sweep(N, S, tag):
    W, Xtr, Xte = exp.load_repo(N)
    pairs, vals, order = order_of(S, N)
    n_true = int((W > 0.01).sum())
    ranks = {tuple(pairs[t]): r + 1 for r, t in enumerate(order)}
    k_cov = max(ranks[(i, j)] for (i, j) in pairs if W[i, j] > 0.01)
    grid = list(range(1, N * (N - 1) + 1)) if N < 20 else GRID20
    rows = []
    for K in grid:
        Wk = graph_at(order, pairs, K, N)
        row = one_eval(Wk, W, Xtr, Xte, N, K)
        row["thr"] = float(vals[order[K - 1]])
        rows.append(row)
        if K % 10 == 0 or K == grid[-1]:
            print(f"  N={N} {tag} K={K:3d} val={row['val']:6.1f} "
                  f"vps={row['vps']:6.1f} fn={row['fn']:3d} "
                  f"fp={row['fp']:3d} ({row['t']}s)", flush=True)
    kc = None
    if k_cov not in grid:
        Wk = graph_at(order, pairs, k_cov, N)
        kc = one_eval(Wk, W, Xtr, Xte, N, k_cov)
        print(f"  N={N} {tag} Kcov={k_cov} val={kc['val']:6.1f} "
              f"vps={kc['vps']:6.1f} ({kc['t']}s)", flush=True)
    return {"rows": rows, "k_cov": k_cov, "kcov_eval": kc,
            "grid": grid, "n_true": n_true}


if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[1:]] or [7, 10, 20]
    zv = json.load(open(os.path.join(OUT, "zw_scores_val.json")))
    p = os.path.join(OUT, "infer_sweep_zw_improved.json")
    out = json.load(open(p)) if os.path.exists(p) else {}
    for N in Ns:
        key = str(N)
        DE_val = np.array(zv[key]["DE_val"], float)
        mask = ~np.eye(N, dtype=bool)
        n = N
        L = np.zeros_like(DE_val)
        L[mask] = np.log(DE_val[mask])
        rc = np.zeros_like(DE_val)
        for i in range(n):
            rc[i] = -(L[i] - np.mean(L[i][mask[i]]))
        np.fill_diagonal(rc, 0.0)
        for tag, S in (("de_raw_rc", rc), ("de_raw", -DE_val)):
            print(f"=== N={N} {tag} sweep", flush=True)
            out.setdefault(key, {})[tag] = sweep(N, S, tag)
            json.dump(out, open(p, "w"), indent=1)
            print(f"wrote {p}", flush=True)
    print("ALL DONE", flush=True)
