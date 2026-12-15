# -*- coding: utf-8 -*-
"""E9b : transfer entropy WITHOUT the y-component restriction.

The stored TE row of tab:basecomp scores j -> i on (y_j -> y_i), while PCMCI
uses all three components.  This asymmetry deserves a control.  The script recomputes
the TE matrix with the FULL state: for every ordered pair the score is the
MAXIMUM KSG transfer entropy over the nine component pairs x_j^a -> x_i^b
(k=4, lag 1, whole training block -- every other choice as stored).  If the
full-state score is no better, the caption's restriction to the directly
driven y channel is supported by measurement, not by preference.

Writes results/te_fullstate.json.  Single-threaded like the stored timing.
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
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, json, time
import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp
from run_infer import auc
from run_baselines import te_ksg, D, K, Q0, OUT


def run(N):
    W, Xtr, _ = exp.load_repo(N)
    tr = Xtr[:10000]
    S = np.zeros((N, N))
    t0 = time.perf_counter()
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            best = -np.inf
            for a in range(D):
                yi = tr[Q0 + 1:, i * D + a]
                for b in range(D):
                    xj = tr[Q0:-1, j * D + b]
                    best = max(best, te_ksg(xj, yi, k=4, max_pts=10000, seed=0))
            S[i, j] = best
    cost = time.perf_counter() - t0
    m = ~np.eye(N, dtype=bool)
    lab = (W > 0.01)[m]
    a = auc(S[m], lab)
    print(f"N={N}: TE full-state (max over 9 component pairs) AUC={a:.3f} "
          f"t={cost:.1f}s", flush=True)
    return S, a, cost


if __name__ == "__main__":
    res = {}
    for N in (7, 10):
        S, a, cost = run(N)
        res[str(N)] = dict(AUC=a, t=cost, S=S.tolist())
    json.dump(res, open(f"{OUT}/te_fullstate.json", "w"), indent=1)
    print("wrote", f"{OUT}/te_fullstate.json", flush=True)
