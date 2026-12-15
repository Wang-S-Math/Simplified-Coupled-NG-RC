# -*- coding: utf-8 -*-
"""Recompute the data behind every data figure of the manuscript.

Eight methods, four network sizes, the manuscript's lambda grid, the same
training/test split, and 8 test starts per point so that a median and an
interquartile range can be quoted instead of a single trajectory.

Everything is written to results/redraw_<kind>_<N>.json so that the plotting
scripts do not have to recompute.

Usage
-----
    python redraw_all.py 7            # one size
    python redraw_all.py 7 10 20 50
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

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp

D, K, Q0 = 3, 3, 100
LAMS = 10 ** np.arange(-1, -9.5, -0.5)
OUT = os.path.join(_ROOT, "results")
N_START = 8          # test starts per lambda
N_DRAW = 3           # random draws for the perturbed-graph variants
CAP = {7: 600, 10: 500, 20: 400, 50: 350}

ORDER8 = ["NG-RC", "ING-RC", "SCNG-RC", "ACNG-RC", "ZCNG-RC", "JCNG-RC",
          "RCNG-RC", "CNG-RC"]
ORDER6 = ["ING-RC", "SCNG-RC", "ZCNG-RC", "JCNG-RC", "RCNG-RC", "CNG-RC"]
# at N=20 the all-neighbour library IS the global library (every node enters),
# so ACNG-RC is not a distinct model there and is not evaluated
ORDER20 = ["NG-RC", "ING-RC", "SCNG-RC", "ZCNG-RC", "JCNG-RC", "RCNG-RC", "CNG-RC"]


def variants(N, draw=0):
    """Neighbour lists and feature kind of every method (one random draw)."""
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    rng = np.random.default_rng(42 + draw)
    edges = [(i, j) for i in range(N) for j in cc[i]]
    free = [(i, j) for i in range(N) for j in range(N) if j != i and j not in cc[i]]
    out = {"NG-RC": dict(kind="global", cc=None),
           "ING-RC": dict(kind="ing", cc=cc),
           "SCNG-RC": dict(kind="scng", cc=cc)}
    out["ACNG-RC"] = dict(kind="scng",
                          cc=[[j for j in range(N) if j != i] for i in range(N)])
    c = [list(x) for x in cc]
    for k in rng.choice(len(free), min(2, len(free)), replace=False):
        c[free[k][0]].append(free[k][1])
    out["ZCNG-RC"] = dict(kind="scng", cc=c)
    c = [list(x) for x in cc]
    for k in rng.choice(len(edges), min(2, len(edges)), replace=False):
        c[edges[k][0]].remove(edges[k][1])
    out["JCNG-RC"] = dict(kind="scng", cc=c)
    c = [[] for _ in range(N)]
    for k in rng.choice(len(free), min(len(edges), len(free)), replace=False):
        c[free[k][0]].append(free[k][1])
    out["RCNG-RC"] = dict(kind="scng", cc=c)
    out["CNG-RC"] = dict(kind="full", cc=cc)      # complete local quadratic
    return W, Xtr, Xte, out


def one_method(N, Xtr, Xte, spec, n_roll):
    """VPS(lambda) over N_START starts, plus the three timing stages."""
    kind, cc = spec["kind"], spec["cc"]
    # every start lives inside the test block, so that history and truth are
    # read from the same trajectory (the training block only provides the fit)
    starts = np.linspace(2 * K + 2, len(Xte) - n_roll - 2, N_START).astype(int)
    res = dict(kind=kind, nfeat=0.0, vps=[], q1=[], q3=[], vps_one=[],
               t_build=0.0, t_gram=0.0, t_solve=[])
    t0 = time.perf_counter()
    if kind == "global":
        Lg = np.concatenate([np.roll(Xtr, s, axis=0) for s in range(K)], axis=1)
        ii, jj = np.triu_indices(Lg.shape[1], 0)
        F = np.hstack([Lg, Lg[:, ii] * Lg[:, jj], np.ones((len(Lg), 1))])
        res["nfeat"] = float(F.shape[1])
        res["t_build"] = time.perf_counter() - t0
        A = F[Q0:-1]
        Y = Xtr[Q0 + 1:, :]
        t1 = time.perf_counter()
        G, B = A.T @ A, A.T @ Y
        res["t_gram"] = time.perf_counter() - t1
        for lam in LAMS:
            t1 = time.perf_counter()
            w = core.solve_from_gram(G, B, lam)
            res["t_solve"].append(time.perf_counter() - t1)
            pred = exp.rollout_global_multi(w, starts, Xte, n_roll, D, K)
            truth = np.stack([Xte[s + 1:s + 1 + n_roll] for s in starts], axis=1)
            v = exp.vps_multi(pred, truth, 0.5, scale=np.std(Xtr, axis=0))
            res["vps"].append(float(np.median(v)))
            res["q1"].append(float(np.percentile(v, 25)))
            res["q3"].append(float(np.percentile(v, 75)))
            res["vps_one"].append(int(v[0]))
        return res

    t0 = time.perf_counter()
    ds = exp.build_node_design(Xtr, cc, kind, D, K)
    res["t_build"] = time.perf_counter() - t0
    res["nfeat"] = float(np.mean([ds[i][0].shape[1] for i in range(N)]))
    iil = [ds[i][1] for i in range(N)]
    jjl = [ds[i][2] for i in range(N)]
    t1 = time.perf_counter()
    Gs, Bs = [], []
    for i in range(N):
        Fi = ds[i][0]
        Gs.append(Fi[Q0:-1].T @ Fi[Q0:-1])
        Bs.append(Fi[Q0:-1].T @ Xtr[Q0 + 1:, i * D:(i + 1) * D])
    res["t_gram"] = time.perf_counter() - t1
    for lam in LAMS:
        t1 = time.perf_counter()
        wouts = [core.solve_from_gram(Gs[i], Bs[i], lam) for i in range(N)]
        res["t_solve"].append(time.perf_counter() - t1)
        pred = exp.rollout_multi(wouts, starts, Xte, n_roll, cc, iil, jjl,
                                 D, K, masks=[kind] * N)
        truth = np.stack([Xte[s + 1:s + 1 + n_roll] for s in starts], axis=1)
        v = exp.vps_multi(pred, truth, 0.5, scale=np.std(Xtr, axis=0))
        res["vps"].append(float(np.median(v)))
        res["q1"].append(float(np.percentile(v, 25)))
        res["q3"].append(float(np.percentile(v, 75)))
        res["vps_one"].append(int(v[0]))
    return res


def run(N, cap=None):
    n_roll = cap or CAP.get(N, 400)
    methods = ORDER8 if N <= 10 else (ORDER20 if N == 20 else ORDER6)
    W, Xtr, Xte, _ = variants(N)
    store = {}
    for m in methods:
        draws = N_DRAW if m in ("ZCNG-RC", "JCNG-RC", "RCNG-RC") else 1
        runs = []
        for d in range(draws):
            _, Xtr_d, Xte_d, spec_all = variants(N, draw=d)
            t = time.perf_counter()
            r = one_method(N, Xtr_d, Xte_d, spec_all[m], n_roll)
            runs.append(r)
            print(f"  {N:3d} {m:8s} draw {d + 1}/{draws} "
                  f"F={r['nfeat']:7.0f} peak={max(r['vps']):5.0f} "
                  f"({time.perf_counter() - t:5.1f} s)", flush=True)
        acc = {k: (list(v) if isinstance(v, list) else v)
               for k, v in runs[0].items()}
        if len(runs) > 1:
            # equal-weight average over the perturbation draws; the earlier
            # incremental np.mean([acc, new]) weighted three draws (1/4,1/4,1/2)
            for k in ("vps", "q1", "q3", "vps_one", "t_solve"):
                acc[k] = list(np.mean([np.asarray(r[k], float) for r in runs],
                                      axis=0))
        store[m] = acc
        json.dump(store, open(f"{OUT}/redraw_vps_{N}.json", "w"), indent=1)
    json.dump(store, open(f"{OUT}/redraw_vps_{N}.json", "w"), indent=1)
    return store


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [7]
    for N in sizes:
        t = time.perf_counter()
        run(N)
        print(f"== N={N} finished in {time.perf_counter() - t:.0f} s", flush=True)
