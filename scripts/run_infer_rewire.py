# -*- coding: utf-8 -*-
"""Is the AUC of the inference criterion a property of N, or of the graph?

The manuscript reports out-of-sample AUC = 1.00 / 0.90 / 0.88 / 0.84 at
N = 7 / 10 / 20 / 50 (one graph per size, the four deposited networks) and
reads that as a slow decline with size.  A first replicate check
(run_infer_sweepN.py) drew fresh graphs from a Binomial(7, 3/7) in-degree law
and landed at 0.87 (N = 7), 0.95 (N = 10), 0.90 (N = 20) and 0.90-0.93
(N = 50) -- no clean decline, and the N = 7 replicate is *below* the N = 50
deposited value.  That test, however, changed the density along the way: the
deposited networks have mean in-degree 1.86 / 2.90 / 2.80 / 3.02 while the
Binomial law gives ~3 everywhere, so it could not separate "size" from "how
many edges the graph has".

This script removes that confound.  For each N it keeps the deposited network's
in-degree *sequence* exactly (same number of edges, same per-node in-degree
multiset) and redraws only which nodes the in-edges come from.  N and the edge
count are therefore fixed by construction, and the only thing that varies
between seeds is the identity of the edges.  If the AUC still spreads over the
range the manuscript attributes to size, the sentence has to be about graphs,
not about N.

Scoring is run_infer.infer() untouched, through a load_repo stub that applies
the same [::2] decimation and the same train/test split as the real loader.

Usage:  python run_infer_rewire.py <N> <seed> [<seed> ...]
Writes: results/rewireN<N>_seed<seed>.json   (one file per seed, safe in parallel)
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
from scipy.signal import hilbert

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp
import run_infer as R

OUT = R.OUT


def order_param(X, d=3):
    x = X[:, 0::d]
    ph = np.angle(hilbert(x - x.mean(0), axis=0))
    return float(np.abs(np.exp(1j * ph).mean(axis=1)).mean())


def rewire(W0, seed):
    """Keep every node's in-degree, redraw the sources uniformly."""
    rng = np.random.default_rng(seed)
    n = W0.shape[0]
    W = np.zeros((n, n))
    for i in range(n):
        k = int((W0[i] > 0.01).sum())
        if k:
            W[i, rng.choice([j for j in range(n) if j != i],
                            size=k, replace=False)] = 1.0
    return W


def main(N, seeds):
    W0 = np.load(f"{_ROOT}/data/llzc{N}.npz")["arr_0"]
    for seed in seeds:
        t0 = time.perf_counter()
        W = rewire(W0, seed)
        assert int((W > 0.01).sum()) == int((W0 > 0.01).sum()), "edge count moved"
        X = core.integrate(W, eps=0.30, dt=0.01, nsteps=42000, dt_int=0.0025,
                           transient=40.0, seed=7)
        if np.isnan(X).any():
            raise SystemExit(f"N={N} seed {seed}: divergence")
        X = X[::2]                       # same decimation as load_repo
        r = order_param(X)
        tr, te = X[1000:15000], X[15000:20000]
        suo = np.ceil(tr.max() + 1)
        payload = (W, tr / suo, te / suo)
        exp.load_repo = lambda *_a, **_k: payload
        out = R.infer(N)
        lab = (W > 0.01)
        rc = out["rowmax_rho0.1"]
        tp, fp, fn = rc["tp"], rc["fp"], rc["fn"]
        G = np.array(out["G_out"])
        invisible = int(sum(1 for i in range(N)
                            for j in np.nonzero(lab[i])[0] if G[i, j] <= 0))
        res = dict(N=N, seed=seed, r=r, edges=int(lab.sum()),
                   AUC_out=out["AUC_out"], AUC_in=out["AUC_in"],
                   tp=tp, fp=fp, fn=fn, f1=2 * tp / max(1, 2 * tp + fp + fn),
                   invisible=invisible,
                   invisible_pct=100 * invisible / int(lab.sum()),
                   wall=time.perf_counter() - t0)
        path = f"{OUT}/rewireN{N}_seed{seed}.json"
        json.dump(res, open(path, "w"), indent=1)
        print(f"N={N} seed {seed}: r={r:.3f} AUC={out['AUC_out']:.3f} "
              f"F1={res['f1']:.3f} invisible={invisible}/{int(lab.sum())} "
              f"({res['wall']:.0f}s)", flush=True)


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(a[0], a[1:])
