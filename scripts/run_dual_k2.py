# -*- coding: utf-8 -*-
"""N = 50 global NG-RC with k = 2, fitted in the dual form.

Primal Gram would be F^2 = 45,451^2 doubles (16.5 GB), so the n x n kernel
matrix is accumulated by streaming feature blocks instead.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp

OUT = os.path.join(_ROOT, "results")


def dual_fit(X, k, q0, lam, col_blk=4000):
    n_x = X.shape[1]
    L = n_x * k
    iu = np.triu_indices(L, 0)
    Fdim = L + len(iu[0]) + 1
    n = len(X) - q0 - 1
    Xlag = np.concatenate([np.roll(X, s, axis=0) for s in range(k)], axis=1)
    R = Xlag[q0:-1]
    U = X[q0 + 1:]
    M = np.zeros((n, n))
    t0 = time.perf_counter()
    for a in range(0, len(iu[0]), col_blk):
        b = min(a + col_blk, len(iu[0]))
        Rb = R[:, iu[0][a:b]] * R[:, iu[1][a:b]]
        M += Rb @ Rb.T
        del Rb
    M += R @ R.T
    M += np.ones((n, n))
    t_gram = time.perf_counter() - t0
    t0 = time.perf_counter()
    A = np.linalg.solve(M + lam * np.eye(n), U)
    del M
    t_solve = time.perf_counter() - t0
    t0 = time.perf_counter()
    Wt = np.zeros((len(iu[0]), n_x))
    for a in range(0, len(iu[0]), col_blk):
        b = min(a + col_blk, len(iu[0]))
        Rb = R[:, iu[0][a:b]] * R[:, iu[1][a:b]]
        Wt[a:b] = Rb.T @ A
        del Rb
    Wlin = R.T @ A
    Wbias = A.sum(0)[None, :]
    t_back = time.perf_counter() - t0
    return dict(F=Fdim, n=n, L=L, iu=iu, Wlin=Wlin, Wquad=Wt, Wbias=Wbias,
                t_gram=t_gram, t_solve=t_solve, t_back=t_back)


def assemble(d):
    L, iu = d["L"], d["iu"]
    W = np.zeros((d["Wlin"].shape[1], L + len(iu[0]) + 1))
    W[:, :L] = d["Wlin"][:L].T
    W[:, L:L + len(iu[0])] = d["Wquad"].T
    W[:, -1] = d["Wbias"][0]
    return W


def run(N, k, lam=1e-6, n_roll=600, n_starts=20):
    Wnet, Xtr, Xte = exp.load_repo(N)
    q0 = 100
    d = dual_fit(Xtr, k, q0, lam)
    W = assemble(d)
    L = d["L"]
    starts = np.linspace(2 * k + 2, len(Xte) - n_roll - 3, n_starts).astype(int)
    H = np.stack([Xte[starts - s] for s in range(k)], axis=1)
    out = np.empty((n_roll, len(starts), Xte.shape[1]))
    for t in range(n_roll):
        V = H.reshape(len(starts), L)
        Fm = np.empty((len(starts), L + len(d["iu"][0]) + 1))
        Fm[:, :L] = V
        Fm[:, L:-1] = V[:, d["iu"][0]] * V[:, d["iu"][1]]
        Fm[:, -1] = 1.0
        nx = Fm @ W.T
        out[t] = nx
        H[:, 1:] = H[:, :-1]
        H[:, 0] = nx
    truth = np.stack([Xte[s + 1:s + 1 + n_roll] for s in starts], axis=1)
    v = exp.vps_multi(out, truth, 0.5)
    sd = truth.reshape(-1, truth.shape[-1]).std(0)
    e = np.sqrt(np.mean(((out - truth) / sd) ** 2, axis=2))
    return dict(N=N, k=k, F=int(d["F"]), n=int(d["n"]), lam=lam,
                t_gram=d["t_gram"], t_solve=d["t_solve"], t_back=d["t_back"],
                t_total=d["t_gram"] + d["t_solve"] + d["t_back"],
                vps=float(v.mean()), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)),
                nrmse=float(np.median(e[:200])))


if __name__ == "__main__":
    res = []
    for N, k in [(50, 3), (50, 2)]:
        r = run(N, k)
        print(f"N={N} k={k}  F={r['F']:6d}  n={r['n']}  gram={r['t_gram']:.1f}s "
              f"solve={r['t_solve']:.1f}s back={r['t_back']:.1f}s "
              f"total={r['t_total']:.1f}s  VPS={r['vps']:.1f} "
              f"[{r['q1']:.0f},{r['q3']:.0f}]  nrmse={r['nrmse']:.3f}", flush=True)
        res.append(r)
        json.dump(res, open(f"{OUT}/dual50_k.json", "w"), indent=1)
    print("done")
