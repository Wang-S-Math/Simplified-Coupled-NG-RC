# -*- coding: utf-8 -*-
"""Realisation-to-realisation spread of the inference AUC at fixed N.

run_infer_n100_sweep.py scored four independent N = 100 graphs and the AUC
spread out over 0.91 -- 1.00 at a constant order parameter, which means the
single number quoted for one graph is not a measurement of a size trend.  This
script generalises that check to any N so the same spread can be measured where
the manuscript *does* claim a trend (N = 20, 50).

Same generator as make_n100.py (Binomial(7, 3/7) in-degree, eps = 0.30,
dt = 0.01, 42 000 rows), same scorer (run_infer.infer, untouched), same
protocol.  One output file per seed so seeds can run in parallel.

Usage:  python run_infer_sweepN.py <N> <seed>
Writes: results/sweepN<N>_seed<seed>.json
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
import sys
import time

import numpy as np
from scipy.signal import hilbert

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))) if False else None
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp
import run_infer as R

OUT = R.OUT


def order_param(X, d=3):
    x = X[:, 0::d]
    ph = np.angle(hilbert(x - x.mean(0), axis=0))
    return float(np.abs(np.exp(1j * ph).mean(axis=1)).mean())


def make(N, seed):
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


def main(N, seed):
    t0 = time.perf_counter()
    W, X = make(N, seed)
    # load_repo decimates the stored series by 2 (dt 0.01 -> 0.02); a stub that
    # bypasses it must apply the same step or the protocol changes under it.
    X = X[::2]
    r = order_param(X)
    din = W.sum(1).astype(int)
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
               indeg_mean=float(din.mean()), indeg_max=int(din.max()),
               zero_indeg=int((din == 0).sum()),
               AUC_out=out["AUC_out"], AUC_in=out["AUC_in"],
               tp=tp, fp=fp, fn=fn, f1=2 * tp / max(1, 2 * tp + fp + fn),
               invisible=invisible,
               invisible_pct=100 * invisible / int(lab.sum()),
               wall=time.perf_counter() - t0)
    path = f"{OUT}/sweepN{N}_seed{seed}.json"
    json.dump(res, open(path, "w"), indent=1)
    print(f"N={N} seed {seed}: r={r:.3f} AUC={out['AUC_out']:.3f} "
          f"F1={res['f1']:.3f} invisible={invisible}/{int(lab.sum())} "
          f"({res['wall']:.0f}s)", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
