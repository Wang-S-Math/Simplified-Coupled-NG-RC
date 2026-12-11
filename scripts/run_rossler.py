# -*- coding: utf-8 -*-
"""Item 1 : Rössler network at small coupling (the network diverges for eps>=0.1
because the z component is unbounded once x>c; keep eps small)."""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp, pipe

OUT = os.path.join(_ROOT, "results")
D, K = 3, 3
W = core.random_digraph(7, 2, seed=5)
CC = exp.cc_of(W)
EPS = [0.005, 0.01, 0.02, 0.03, 0.05]
MASKS = ["full", "scng", "self_lin"]

if __name__ == "__main__":
    rows = []
    for eps in EPS:
        X = core.integrate(W, eps=eps, dt=0.01, nsteps=30000, kind="rossler",
                           dt_int=0.0025, transient=40.0)
        bad = np.isnan(X).any()
        if bad:
            n = int(np.argmax(np.isnan(X[:, 0])))
            X = X[:max(0, n - 1)]
        if len(X) < 20000:
            print(f"eps={eps}: diverged after {len(X)} steps -> skipped", flush=True)
            rows.append(dict(eps=eps, diverged=True, n_steps=len(X)))
            continue
        X = X / np.ceil(X.max() + 1)
        lam = core.lyap_rk4(W, eps=eps, dt=0.02, n_iter=6000, n_trans=1000,
                            kind="rossler")
        for m in MASKS:
            r = pipe.evaluate(X, CC, m, D, K, n_tr=10000, n_va=2000, n_roll=6000,
                              n_starts=6)
            r.update(dict(eps=eps, mask=m, lmax=float(lam[0]), diverged=False))
            rows.append(r)
            print(f"eps={eps:5.3f} {m:9s} F={r['nfeat']:4d} VPS={r['vps']:7.1f} "
                  f"({r['vps']*0.01*lam[0]:5.1f} Lyap) [{r['q1']:.0f},{r['q3']:.0f}]", flush=True)
        json.dump(rows, open(f"{OUT}/rossler.json", "w"), indent=1)
    print("done")
