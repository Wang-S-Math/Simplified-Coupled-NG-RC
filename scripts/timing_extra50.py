# -*- coding: utf-8 -*-
"""Training cost of the two models that are off the scale of Fig. F11.

Same protocol as timing.py -- its own process, otherwise idle machine, best of
N repetitions, three stages -- but measured with the memory-lean route each
model actually needs at N=50:

  ACNG-RC  built, accumulated and solved one node at a time (4 465 features
           per node; the all-node design would be 25 GB),
  NG-RC    the exact dual form, whose kernel accumulation replaces both the
           feature construction and the Gram accumulation of the primal route.

Writes results/timing_extra50.json.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scngrc import core, exp
from redraw_all import variants, Q0

OUT = os.path.join(_ROOT, "results")
N, D, K = 50, 3, 3
LAM = 1e-6
BLK = 4000


def acng_build_gram(Xtr, cc):
    """Feature construction and Gram accumulation (one pass)."""
    Lg = core.make_lagged(Xtr, 3, 3)
    t0 = time.perf_counter()
    ds = []
    for i in range(N):
        idx = [i] + cc[i]
        V = np.concatenate([Lg[:, j * 9:(j + 1) * 9] for j in idx], axis=1)
        ds.append(core.design(V, "scng", 3, 3, len(idx) - 1))
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    Gs, Bs = [], []
    for i in range(N):
        A = ds[i][Q0:-1]
        Gs.append(A.T @ A)
        Bs.append(A.T @ Xtr[Q0 + 1:, i * 3:(i + 1) * 3])
    t_gram = time.perf_counter() - t0
    return ds, Gs, Bs, t_build, t_gram


def acng_solve(Gs, Bs):
    t0 = time.perf_counter()
    for i in range(N):
        core.solve_from_gram(Gs[i], Bs[i], LAM)
    return time.perf_counter() - t0


def ngrc_prepare(Xtr):
    """Build R, U and accumulate the dual kernel (one pass)."""
    n_x = Xtr.shape[1]
    L = n_x * 3
    iu = np.triu_indices(L, 0)
    n = len(Xtr) - Q0 - 1
    R = np.concatenate([np.roll(Xtr, s, axis=0) for s in range(3)],
                       axis=1)[Q0:-1]
    U = Xtr[Q0 + 1:]
    t0 = time.perf_counter()
    M = np.zeros((n, n))
    for a in range(0, len(iu[0]), BLK):
        b = min(a + BLK, len(iu[0]))
        Rb = R[:, iu[0][a:b]] * R[:, iu[1][a:b]]
        M += Rb @ Rb.T
        del Rb
    M += R @ R.T
    M += 1.0
    t_gram = time.perf_counter() - t0
    return R, U, iu, M, t_gram


def ngrc_solve(M, U):
    t0 = time.perf_counter()
    A = np.linalg.solve(M + LAM * np.eye(len(M)), U)
    return A, time.perf_counter() - t0


def ngrc_back(R, iu, A):
    t0 = time.perf_counter()
    for a in range(0, len(iu[0]), BLK):
        b = min(a + BLK, len(iu[0]))
        Rb = R[:, iu[0][a:b]] * R[:, iu[1][a:b]]
        _ = Rb.T @ A
        del Rb
    return time.perf_counter() - t0


def main():
    _, Xtr, _, spec = variants(N)
    Xtr = Xtr[:10000]   # r420: the 10 000-sample baseline fitting block
    rec = {}
    # same repetition protocol as timing.py: 3 calls for construction and
    # Gram/kernel accumulation, 5 calls for the linear solve (3 for the
    # back-transform of the dual route).
    tb, tg, ts = [], [], []
    for r in range(3):
        ds, Gs, Bs, a, b = acng_build_gram(Xtr, spec["ACNG-RC"]["cc"])
        tb.append(a), tg.append(b)
        print(f"  ACNG rep {r + 1}: build={a:6.2f} gram={b:6.2f} s", flush=True)
    for r in range(5):
        c = acng_solve(Gs, Bs)
        ts.append(c)
        print(f"  ACNG solve rep {r + 1}: solve={c:5.2f} s", flush=True)
    rec["ACNG-RC"] = dict(kind="scng", F=4465.0, t_build=min(tb), t_gram=min(tg),
                          t_solve=min(ts), n_rep=3, n_rep_solve=5)
    dg, ds_, db = [], [], []
    R, U, iu, M, kg = ngrc_prepare(Xtr)
    for r in range(3):
        dg.append(kg)
        print(f"  NG-RC kernel rep {r + 1}: kernel={kg:6.2f} s", flush=True)
        if r < 2:
            R, U, iu, M, kg = ngrc_prepare(Xtr)
    for r in range(5):
        A, sv = ngrc_solve(M, U)
        ds_.append(sv)
        print(f"  NG-RC solve rep {r + 1}: solve={sv:5.2f} s", flush=True)
    for r in range(3):
        bt = ngrc_back(R, iu, A)
        db.append(bt)
        print(f"  NG-RC back rep {r + 1}: back={bt:6.2f} s", flush=True)
    rec["NG-RC"] = dict(kind="global", F=101926.0, t_build=0.0,
                        t_gram=min(dg), t_solve=min(ds_), t_back=min(db),
                        t_sweep=min(dg) + min(ds_) + min(db),
                        n_rep=3, n_rep_solve=5)
    json.dump(rec, open(f"{OUT}/timing_extra50.json", "w"), indent=1)
    for m, r in rec.items():
        print(f"{m:8s} F={r['F']:8.0f} total={(r['t_build'] + r['t_gram'] + r['t_solve']):8.2f} s",
              flush=True)


if __name__ == "__main__":
    main()
