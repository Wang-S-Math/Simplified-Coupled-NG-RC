# -*- coding: utf-8 -*-
"""Is the AUC decline with N real, or is it a synchrony artefact?

Adding N = 100 broke the monotone story: the out-of-sample AUC of the same
criterion is 1.00 / 0.90 / 0.88 / 0.84 at N = 7 / 10 / 20 / 50 but 0.91 at
N = 100.  The five deposited networks differ in one measurable way that the
manuscript itself says matters --- the Kuramoto-type order parameter r falls
0.41, 0.38, 0.28, 0.22 along the size sequence, and Sec. IV.F states that a
network close to the synchronisation manifold is an *easier* regime.  A
neighbour that is synchronised with its target carries no information the
target's own history does not already have, so g_ij is near zero on a genuine
edge and the edge becomes unrecoverable at any threshold.

This script tests that explanation rather than asserting it: independent random
graphs at N = 100 (same bounded-degree law, same eps, same integrator, same
protocol), each scored by run_infer.infer() unchanged.  If AUC tracks r across
realisations rather than being a function of N, the sentence in the manuscript
has to talk about redundancy, not about size.

Usage:  python run_infer_n100_sweep.py <seed> [<seed> ...]
Writes: results/n100_sweep.json (merged; one entry per seed)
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
N = 100


def order_param(X, d=3):
    x = X[:, 0::d]
    ph = np.angle(hilbert(x - x.mean(0), axis=0))
    return float(np.abs(np.exp(1j * ph).mean(axis=1)).mean())


def make(N, seed):
    """Same degree law as make_n100.py: Binomial(7, 3/7) in-degree per node."""
    rng = np.random.default_rng(seed)
    W = np.zeros((N, N))
    for i in range(N):
        k = int(rng.binomial(7, 3.0 / 7.0))
        cand = [j for j in range(N) if j != i]
        if k:
            W[i, rng.choice(cand, size=k, replace=False)] = 1.0
    X = core.integrate(W, eps=0.30, dt=0.01, nsteps=42000, dt_int=0.0025,
                       transient=40.0, seed=7)
    if np.isnan(X).any():
        raise SystemExit(f"seed {seed}: divergence")
    return W, X


def main(seeds):
    """One process per seed is safe: each seed writes its own file, so the
    realisations can run in parallel without racing on a shared json."""
    for seed in seeds:
        t0 = time.perf_counter()
        W, X = make(N, seed)
        # load_repo decimates the stored series by 2 (dt 0.01 -> 0.02) and only
        # then splits it, so a stub that bypasses it must do both in that order;
        # splitting the raw series instead changes the sampling interval to
        # 0.01 and scores an easier task (this made the first four seeds read
        # 0.99 instead of the 0.91 of the protocol-correct run).
        X = X[::2]
        r = order_param(X)
        din = W.sum(1).astype(int)
        # score with run_infer.infer() on this dataset, protocol untouched
        tr, te = X[1000:15000], X[15000:20000]
        suo = np.ceil(tr.max() + 1)
        payload = (W, tr / suo, te / suo)
        exp.load_repo = lambda *_a, **_k: payload   # infer() reads this at call time
        out = R.infer(N)
        lab = (W > 0.01)
        rc = out["rowmax_rho0.1"]
        tp, fp, fn = rc["tp"], rc["fp"], rc["fn"]
        G = np.array(out["G_out"])
        m = ~np.eye(N, dtype=bool)
        invisible = int(sum(1 for i in range(N)
                            for j in np.nonzero(lab[i])[0] if G[i, j] <= 0))
        res = dict(N=N, seed=seed, r=r, edges=int(lab.sum()),
                   indeg_mean=float(din.mean()),
                   indeg_max=int(din.max()),
                   zero_indeg=int((din == 0).sum()),
                   AUC_out=out["AUC_out"], AUC_in=out["AUC_in"],
                   tp=tp, fp=fp, fn=fn,
                   f1=2 * tp / max(1, 2 * tp + fp + fn),
                   invisible=invisible,
                   invisible_pct=100 * invisible / int(lab.sum()),
                   wall=time.perf_counter() - t0)
        path = f"{OUT}/n100_seed{seed}.json"
        json.dump(res, open(path, "w"), indent=1)
        print(f"seed {seed}: r={r:.3f} AUC={out['AUC_out']:.3f} "
              f"F1={res['f1']:.3f} invisible={invisible}/"
              f"{int(lab.sum())} ({res['wall']:.0f}s)", flush=True)
    print("done")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]])
