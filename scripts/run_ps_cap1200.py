# -*- coding: utf-8 -*-
"""Do the four feature tiers still agree inside the synchronised regimes?

Gamma_21 coupling, eps = 1 (partially phase-coherent), 3 (phase synced,
r = 0.96) and 8 (complete sync, transverse exponent negative).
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

import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp
from run_alpha import fit_score, TIERS
from run_ps2 import order_parameter, sync_error


def run(eps_list=(1.0, 3.0, 8.0), N=7, nsteps=40000):
    W = exp.load_repo(N)[0]
    cc = exp.cc_of(W)
    rows = []
    for eps in eps_list:
        X = core.integrate(W, eps=eps, dt=0.01, nsteps=nsteps, dt_int=0.005,
                           transient=40.0)
        if np.isnan(X).any():
            print(f"eps={eps}: diverged", flush=True)
            continue
        Xs = X[::2]
        Xs = Xs / np.ceil(Xs[:10000].max() + 1)   # r420: fitting-block scalar
        tr, va, te = Xs[:10000], Xs[10000:13000], Xs[13000:]
        rec = {m: fit_score(tr, va, te, cc, m) for m in TIERS}
        rows.append(dict(eps=eps, r=order_parameter(X), sync=sync_error(X), res=rec))
        print(f"eps={eps:4.1f}  r={order_parameter(X):.3f} "
              f"sync={sync_error(X):.4f}  " + "  ".join(
                  f"{m}: F={rec[m]['nfeat']:5.0f} one={rec[m]['onestep']:.4f} "
                  f"VPS={rec[m]['vps']:6.1f} n2={rec[m]['n2']:.4f}" for m in TIERS),
              flush=True)
        json.dump(rows, open(os.path.join(_ROOT, "results", "ps_tiers_cap1200.json"), "w"), indent=1)
    print("done")


if __name__ == "__main__":
    import run_alpha, json as _json
    run_alpha.N_ROLL = 1200
    rows = []
    for eps in (1.0, 3.0, 8.0):
        W = exp.load_repo(7)[0]
        cc = exp.cc_of(W)
        X = core.integrate(W, eps=eps, dt=0.01, nsteps=40000, dt_int=0.005,
                           transient=40.0)
        if np.isnan(X).any():
            print(f"eps={eps}: diverged", flush=True); continue
        Xs = X[::2]; Xs = Xs / np.ceil(Xs[:10000].max() + 1)   # r420: fitting-block scalar
        tr, va, te = Xs[:10000], Xs[10000:13000], Xs[13000:]
        rec = {m: fit_score(tr, va, te, cc, m) for m in TIERS}
        rows.append(dict(eps=eps, r=order_parameter(X), sync=sync_error(X), res=rec, cap=1200))
        print(f"eps={eps:4.1f}  r={order_parameter(X):.3f} " + "  ".join(
              f"{m}: VPS={rec[m]['vps']:6.1f} [{rec[m]['q1']:.0f},{rec[m]['q3']:.0f}]" for m in TIERS), flush=True)
        json.dump(rows, open(os.path.join(_ROOT, "results", "ps_tiers_cap1200.json"), "w"), indent=1)
    print("done")