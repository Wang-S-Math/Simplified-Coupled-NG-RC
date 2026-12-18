# -*- coding: utf-8 -*-
"""Alpha-interpolation sweep at a 1500-step rollout cap.

For eps (argv) and alpha = 0 ... 1, integrates the coupled Lorenz network
with the alpha-interpolated coupling and runs the four feature tiers of
``run_alpha.py`` at ``N_ROLL = 1500``; no start reaches the cap.  Writes
results/alpha_eps{eps}_cap1500.json.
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

import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from scngrc import core, exp
import run_alpha as RA

CAP = 1500
if __name__ == "__main__":
    eps = float(sys.argv[1])
    RA.N_ROLL = CAP
    W = exp.load_repo(7)[0]; cc = exp.cc_of(W)
    rows = []
    for a in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        t0 = time.perf_counter()
        X = core.integrate(W, eps=eps, dt=0.01, nsteps=30000, nl=3, alpha=a,
                           dt_int=0.005, transient=40.0)
        if np.isnan(X).any():
            print('diverged alpha',a); rows.append(dict(alpha=a, diverged=True)); continue
        Xs = X[::2]; Xs = Xs / np.ceil(Xs.max() + 1)
        tr, va, te = Xs[:10000], Xs[10000:13000], Xs[13000:]
        rec = {m: RA.fit_score(tr, va, te, cc, m) for m in RA.TIERS}
        r = dict(alpha=a, eps=eps, res=rec, cap=CAP, t=time.perf_counter()-t0)
        rows.append(r)
        print(f"eps={eps} alpha={a:4.2f} " + " ".join(
            f"{m}: VPS={rec[m]['vps']:.1f} [{rec[m]['q1']:.0f},{rec[m]['q3']:.0f}] lam={rec[m]['lam']:.0e}"
            for m in RA.TIERS) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
        json.dump(rows, open(f"{_ROOT}/results/alpha_eps{eps:.1f}_cap1500.json", "w"), indent=1)
    print("done")
