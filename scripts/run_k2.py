# -*- coding: utf-8 -*-
"""B4: with k = 2 instead of 3, how much of the headline speed-up survives?

Global NG-RC at N = 20, identical protocol (lambda on validation, 20 test
starts), only the delay depth changes.
"""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import json
import sys
import time

import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp

D = 3
Q0 = 100
LAMS = [10.0 ** e for e in np.arange(-1, -11.01, -0.5)]
N_ROLL, N_ST = 600, 20


def global_design(X, k):
    """lag-major: [x(t) all nodes, x(t-1), ...] -> (T, N*d*k)"""
    return np.concatenate([np.roll(X, s, axis=0) for s in range(k)], axis=1)


def run(N=20, k=3):
    W, Xtr, Xte = exp.load_repo(N)
    L = N * D * k
    t0 = time.perf_counter()
    Vtr = global_design(Xtr, k)
    Vte = global_design(Xte, k)
    ii, jj = np.triu_indices(L, 0)
    def design(V):
        F = np.empty((V.shape[0], L + len(ii) + 1))
        F[:, :L] = V
        for a in range(0, len(ii), 256):
            b = min(a + 256, len(ii))
            F[:, L + a:L + b] = V[:, ii[a:b]] * V[:, jj[a:b]]
        F[:, -1] = 1.0
        return F
    Ftr = design(Vtr)
    del Vtr
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    G = Ftr[Q0:-1].T @ Ftr[Q0:-1]
    B = Ftr[Q0:-1].T @ Xtr[Q0 + 1:, :]
    t_gram = time.perf_counter() - t0
    del Ftr
    t0 = time.perf_counter()
    ev, Q = np.linalg.eigh(G)
    Ws = {}
    for lam in LAMS:
        Ws[lam] = (Q * (1.0 / (ev + lam))) @ (Q.T @ B)
    t_solve = time.perf_counter() - t0
    del G, Q

    # validation: rollouts from the validation part of the training segment
    nva = 2000
    tr, va = Xtr[:len(Xtr) - nva], Xtr[len(Xtr) - nva:]
    best, bv = None, -1.0
    vs = np.linspace(2 * k + 2, len(va) - N_ROLL - 3, 4).astype(int)
    tv = np.stack([va[s + 1:s + 1 + N_ROLL] for s in vs], axis=1)
    for lam in LAMS:
        pv = exp.rollout_global_multi(Ws[lam].T, vs, va, N_ROLL, D, k)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, lam
    ts = np.linspace(2 * k + 2, len(Xte) - N_ROLL - 3, N_ST).astype(int)
    tt = np.stack([Xte[s + 1:s + 1 + N_ROLL] for s in ts], axis=1)
    pt = exp.rollout_global_multi(Ws[best].T, ts, Xte, N_ROLL, D, k)
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    return dict(N=N, k=k, F=int(L + len(ii) + 1), lam=best, val=float(bv),
                vps=float(v.mean()), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)),
                t_build=t_build, t_gram=t_gram, t_solve=t_solve)


if __name__ == "__main__":
    out = []
    for k in (3, 2):
        r = run(20, k)
        out.append(r)
        print(f"k={k}  F={r['F']:6d}  lam*={r['lam']:.1e}  val={r['val']:6.1f}  "
              f"TEST={r['vps']:6.1f} [{r['q1']:.0f},{r['q3']:.0f}]  "
              f"build={r['t_build']:.1f}s gram={r['t_gram']:.1f}s "
              f"solve={r['t_solve']:.1f}s total={r['t_build']+r['t_gram']+r['t_solve']:.1f}s",
              flush=True)
        json.dump(out, open(os.path.join(_ROOT, "results", "k2.json"), "w"), indent=1)
    print("done")
