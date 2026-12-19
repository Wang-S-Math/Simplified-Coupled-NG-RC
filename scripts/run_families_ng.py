# -*- coding: utf-8 -*-
"""Global (NG-RC) reference for the auxiliary coupling families of Table VIII.

run_families.py fitted the four *local* tiers only, so the NG column of the
nbr_sq and tanh rows had no source in this protocol.  This script recomputes
exactly that column, on the same trajectories and with the same lambda rule as
run_families/run_alpha (fit_score): train 10 000, validate 3 000 with four
validation starts, 20 test starts, rollout 600 steps, VPS threshold 0.5, mean
over starts, lambda chosen on validation only.

NG-RC here is the global all-pairs quadratic embedding of the whole network
(exp.build_global_design): for N = 7, d = k = 3 that is 63 + 2016 + 1 = 2080
features fitted jointly, which is what the NG column of the manuscript means.

Usage: OPENBLAS_NUM_THREADS=1 python run_families_ng.py nbr_sq tanh
"""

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

sys.path.insert(0, _ROOT)
from scngrc import core, exp

D, K, Q0 = 3, 3, 100
LAMS = [10.0 ** e for e in np.arange(-1, -11.01, -0.5)]
N_ROLL, N_ST = 600, 20
NL = {"lin": 0, "quad_self": 1, "tgt_nbr": 4, "nbr_sq": 5, "tanh": 7}
EPS = {"lin": 1.1151, "quad_self": 0.1324, "tgt_nbr": 0.1008,
       "nbr_sq": 0.1451, "tanh": 14.2444}
OUT = os.path.join(_ROOT, "results", "families_ng.json")


def global_fit_score(tr, va, te):
    F, ii, jj = exp.build_global_design(tr, D, K)
    G = F[Q0:-1].T @ F[Q0:-1]
    B = F[Q0:-1].T @ tr[Q0 + 1:, :]
    bank = exp.solve_all(G, B, LAMS, mode="eig")
    vs = np.linspace(2 * K + 2, len(va) - N_ROLL - 3, 4).astype(int)
    tv = np.stack([va[s + 1:s + 1 + N_ROLL] for s in vs], axis=1)
    best, bv = None, -1.0
    for l in LAMS:
        pv = exp.rollout_global_multi(bank[l], vs, va, N_ROLL, D, K)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, l
    ts = np.linspace(2 * K + 2, len(te) - N_ROLL - 3, N_ST).astype(int)
    tt = np.stack([te[s + 1:s + 1 + N_ROLL] for s in ts], axis=1)
    pt = exp.rollout_global_multi(bank[best], ts, te, N_ROLL, D, K)
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    w = bank[best].T
    sd = tr[Q0 + 1:, :].std(0)
    one = float(np.sqrt(np.mean(((F[Q0:-1] @ w - tr[Q0 + 1:, :]) / sd) ** 2)))
    del F, G, B, bank
    return dict(vps=float(v.mean()), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), lam=best, onestep=one,
                nfeat=float(63 + len(ii) + 1))


def run(fam, N=7, nsteps=40000):
    W = exp.load_repo(N)[0]
    X = core.integrate(W, eps=EPS[fam], dt=0.01, nsteps=nsteps, nl=NL[fam],
                       dt_int=0.005, transient=40.0)
    if np.isnan(X).any():
        bad = int(np.argmax(np.isnan(X[:, 0])))
        X = X[:bad - 1]
    Xs = X[::2]
    Xs = Xs / np.ceil(Xs.max() + 1)
    tr, va, te = Xs[:10000], Xs[10000:13000], Xs[13000:]
    return global_fit_score(tr, va, te)


if __name__ == "__main__":
    fams = sys.argv[1:] or ["nbr_sq", "tanh"]
    store = {}
    if os.path.exists(OUT):
        store = json.load(open(OUT))
    for fam in fams:
        t0 = time.perf_counter()
        r = run(fam)
        store[fam] = r
        print(f"{fam:10s} F={r['nfeat']:.0f} lam*={r['lam']:.1e} "
              f"one={r['onestep']:.4e} VPS={r['vps']:.1f} "
              f"[{r['q1']:.0f},{r['q3']:.0f}] ({time.perf_counter()-t0:.1f}s)",
              flush=True)
        json.dump(store, open(OUT, "w"), indent=1)
    print("wrote", OUT)
