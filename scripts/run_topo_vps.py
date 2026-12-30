# -*- coding: utf-8 -*-
"""Fill the VPS column of Table IX (tab:topo) for N = 50 and N = 100.

run_topo.py timed the fit for every row but only ran the closed-loop rollout
when N <= 20 (``roll=500 if N <= 20 else None``), so four rows of the table
were left blank.  Nothing was capped -- the evaluation was simply skipped.

This script replays exactly the same data (same seeds, same nsteps, same
normalisation, same fit) and adds the missing test rollouts.  Node designs are
built one at a time so that the dense N = 100 case (4465 features per node)
does not need 43 GB of resident memory.

Output: results/topo_vps.json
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
from scngrc import core, exp, pipe
from run_topo import ba_graph, dense_graph

D, K, Q0 = 3, 3, 100
LAMS = pipe.LAMS
CAP = 500
N_STARTS = 6
OUT = os.path.join(_ROOT, "results")

PLAN = [(50, "er", 26000), (50, "ba", 26000), (100, "er", 24000), (100, "dense", 24000)]


def make_W(N, topo):
    if topo == "er":
        return core.random_digraph(N, 2, seed=17)
    if topo == "ba":
        return ba_graph(N, 1, seed=3)
    if topo == "dense":
        return dense_graph(N, 0.5, seed=3)
    raise ValueError(topo)


def evaluate_streaming(X, cc, n_roll=CAP, n_starts=N_STARTS):
    """pipe.evaluate with the design built node by node."""
    d, k, q0 = D, K, Q0
    n_tr = min(12000, int(0.6 * len(X)))
    n_va = min(3000, len(X) - n_tr - 1)
    tr, va, te = X[:n_tr], X[n_tr:n_tr + n_va], X[n_tr + n_va:]
    N = len(cc)

    wouts, iil, jjl = [], [], []
    F_mean = []
    for i in range(N):
        ds = exp.build_node_design(tr, cc, "scng", d, k, node=i)
        F, ii, jj = ds[i]
        G, B = exp.gram_bank(F[q0:-1], tr[q0 + 1:, i * d:(i + 1) * d])
        wouts.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii)
        jjl.append(jj)
        F_mean.append(F.shape[1])
        del F, G, B
        if i % 20 == 0:
            print(f"    node {i:3d}/{N} F={F_mean[-1]:5d}", flush=True)

    # lambda on the validation block, as in pipe.evaluate
    nv = min(300, max(20, len(va) - 2 * k - 5))
    vv = np.arange(2 * k + 2, len(va) - nv - 2, max(1, (len(va) - nv) // 8))
    tv = np.stack([va[s:s + nv] for s in vv], axis=1)
    best, bestv = None, -1.0
    for lam in LAMS:
        wo = [w[lam] for w in wouts]
        pv = exp.rollout_multi(wo, (vv - 1), va, nv, cc, iil, jjl, d, k)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        print(f"    lam={lam:.1e} valVPS={v:7.1f}", flush=True)
        if v > bestv:
            bestv, best = v, lam

    wo = [w[best] for w in wouts]
    ts = np.linspace(2 * k + 2, len(te) - n_roll - 2, n_starts).astype(int)
    pt = exp.rollout_multi(wo, (ts - 1), te, n_roll, cc, iil, jjl, d, k)
    truth = np.stack([te[s:s + n_roll] for s in ts], axis=1)
    vps = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
    return dict(lam=best, val=bestv, vps=float(np.mean(vps)),
                vps_med=float(np.median(vps)),
                q1=float(np.percentile(vps, 25)), q3=float(np.percentile(vps, 75)),
                vals=[float(x) for x in vps], F_mean=float(np.mean(F_mean)),
                n_tr=n_tr, n_va=n_va, n_te=len(te))


if __name__ == "__main__":
    res = {}
    if os.path.exists(f"{OUT}/topo_vps.json"):
        res = json.load(open(f"{OUT}/topo_vps.json"))
    for N, topo, nsteps in PLAN:
        key = f"{N}_{topo}"
        if key in res:
            print(f"skip {key}", flush=True)
            continue
        t0 = time.perf_counter()
        W = make_W(N, topo)
        cc = exp.cc_of(W)
        X = core.integrate(W, eps=0.3, dt=0.01, nsteps=nsteps, dt_int=0.005,
                           transient=40.0)
        if np.isnan(X).any():
            X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
        X = X[:len(X) // 10 * 10]
        X = X / np.ceil(X.max() + 1)
        print(f"[{key}] data {X.shape} in {time.perf_counter() - t0:.1f} s", flush=True)
        r = evaluate_streaming(X, cc)
        r.update(N=N, topo=topo, nsteps=nsteps)
        res[key] = r
        json.dump(res, open(f"{OUT}/topo_vps.json", "w"), indent=1)
        print(f"[{key}] lam={r['lam']:.1e} VPS={r['vps']:.1f} "
              f"[{r['q1']:.0f},{r['q3']:.0f}] med={r['vps_med']:.1f} "
              f"total {time.perf_counter() - t0:.0f} s", flush=True)
        del X
    print("done")
