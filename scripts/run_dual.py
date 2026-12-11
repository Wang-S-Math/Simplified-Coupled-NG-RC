# -*- coding: utf-8 -*-
"""E2b : is the N=50 global NG-RC really infeasible, or just badly solved?

Dual (kernel) form:   W = R^T (R R^T + lam I)^{-1} U
The n x n Gram is accumulated by streaming feature blocks, so the (n x F)
feature matrix is never materialised.  Reported: wall time, peak memory,
VPS.  Compare with the primal solve of ref.40 (memory O(F^2)).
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
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp

OUT = os.path.join(_ROOT, "results")
os.makedirs(OUT, exist_ok=True)


def dual_fit(X, q0, lam, col_blk=4000):
    """Fit NG-RC by the dual form with streamed features."""
    n_x = X.shape[1]
    L = n_x * 3
    iu = np.triu_indices(L, 0)
    F = L + len(iu[0]) + 1
    n = len(X) - q0 - 1
    Xlag = np.concatenate([np.roll(X, s, axis=0) for s in range(3)], axis=1)
    R_rows = Xlag[q0:-1]
    U = X[q0 + 1:]
    M = np.zeros((n, n))
    t0 = time.perf_counter()
    for a in range(0, len(iu[0]), col_blk):
        b = min(a + col_blk, len(iu[0]))
        ii, jj = iu[0][a:b], iu[1][a:b]
        Rb = R_rows[:, ii] * R_rows[:, jj]
        M += Rb @ Rb.T
        del Rb
    # linear block + bias
    lin = R_rows
    M += lin @ lin.T
    M += np.ones((n, n))
    t_gram = time.perf_counter() - t0
    t0 = time.perf_counter()
    A = np.linalg.solve(M + lam * np.eye(n), U)
    del M
    t_solve = time.perf_counter() - t0
    t0 = time.perf_counter()
    Wt = np.zeros((F, n_x))
    for a in range(0, len(iu[0]), col_blk):
        b = min(a + col_blk, len(iu[0]))
        ii, jj = iu[0][a:b], iu[1][a:b]
        Rb = R_rows[:, ii] * R_rows[:, jj]
        Wt[a:b] = Rb.T @ A
        del Rb
    Wlin = R_rows.T @ A
    Wbias = A.sum(0)[None, :]
    t_back = time.perf_counter() - t0
    return dict(F=F, n=n, t_gram=t_gram, t_solve=t_solve, t_back=t_back,
                L=L, iu=iu, Wlin=Wlin, Wquad=Wt, Wbias=Wbias)


def assemble(d, L, iu):
    """Column order: linear (L), quadratic (pairs), bias."""
    W = np.zeros((d["Wlin"].shape[1], L + len(iu[0]) + 1))
    W[:, :L] = d["Wlin"][:L].T
    W[:, L:L + len(iu[0])] = d["Wquad"][:len(iu[0])].T
    W[:, -1] = d["Wbias"][0]
    return W


def run(N, lam=1e-6, n_roll=400, n_starts=5, repo=True):
    Wnet, Xtr, Xte = (exp.load_repo(N) if repo else (None, None, None))
    q0 = 100
    d = dual_fit(Xtr, q0, lam)
    W = assemble(d, d["L"], d["iu"])
    L = d["L"]
    starts = np.linspace(5, len(Xte) - n_roll - 5, n_starts).astype(int)
    out = np.empty((n_roll, len(starts), Xte.shape[1]))
    H = np.stack([Xte[starts - s] for s in range(3)], axis=1)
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
    truth = np.stack([Xte[s:s + n_roll] for s in starts], axis=1)
    v = exp.vps_multi(out, truth, 0.5)
    return dict(N=N, F=int(d["F"]), n=int(d["n"]), lam=lam,
                t_gram=d["t_gram"], t_solve=d["t_solve"], t_back=d["t_back"],
                t_total=d["t_gram"] + d["t_solve"] + d["t_back"],
                vps=float(np.mean(v)), vps_all=v.tolist())


if __name__ == "__main__":
    res = []
    for N in [int(a) for a in sys.argv[1:]] or [20, 50]:
        t = time.time()
        r = run(N)
        print(f"N={N} F={r['F']} n={r['n']}  gram={r['t_gram']:.1f}s "
              f"solve={r['t_solve']:.1f}s back={r['t_back']:.1f}s "
              f"total={r['t_total']:.1f}s  VPS={r['vps']:.1f} "
              f"{np.round(r['vps_all'],0)}", flush=True)
        res.append(r)
        json.dump(res, open(f"{OUT}/dual.json", "w"), indent=1)
    print("done")
