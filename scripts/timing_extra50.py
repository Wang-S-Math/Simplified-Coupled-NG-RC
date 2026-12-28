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


def acng_once(Xtr, cc):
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
    t0 = time.perf_counter()
    for i in range(N):
        core.solve_from_gram(Gs[i], Bs[i], LAM)
    t_solve = time.perf_counter() - t0
    return t_build, t_gram, t_solve


def ngrc_dual_once(Xtr):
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
    t0 = time.perf_counter()
    A = np.linalg.solve(M + LAM * np.eye(n), U)
    t_solve = time.perf_counter() - t0
    t0 = time.perf_counter()
    for a in range(0, len(iu[0]), BLK):          # back-transform to the primal W
        b = min(a + BLK, len(iu[0]))
        Rb = R[:, iu[0][a:b]] * R[:, iu[1][a:b]]
        _ = Rb.T @ A
        del Rb
    t_back = time.perf_counter() - t0
    return 0.0, t_gram, t_solve, t_back


def main():
    _, Xtr, _, spec = variants(N)
    Xtr = Xtr[:10000]   # r420: the 10 000-sample baseline fitting block
    rec = {}
    tb, tg, ts = [], [], []
    for r in range(3):
        a, b, c = acng_once(Xtr, spec["ACNG-RC"]["cc"])
        tb.append(a), tg.append(b), ts.append(c)
        print(f"  ACNG rep {r + 1}: build={a:6.2f} gram={b:6.2f} solve={c:5.2f} s",
              flush=True)
    rec["ACNG-RC"] = dict(kind="scng", F=4465.0, t_build=min(tb), t_gram=min(tg),
                          t_solve=min(ts), n_rep=3)
    dg, ds_, db = [], [], []
    for r in range(2):
        a, b, c, d = ngrc_dual_once(Xtr)
        dg.append(b), ds_.append(c), db.append(d)
        print(f"  NG-RC rep {r + 1}: kernel={b:6.2f} solve={c:5.2f} "
              f"back={d:6.2f} s", flush=True)
    rec["NG-RC"] = dict(kind="global", F=101926.0, t_build=0.0,
                        t_gram=min(dg), t_solve=min(ds_), t_back=min(db),
                        t_sweep=min(dg) + min(ds_) + min(db), n_rep=2)
    json.dump(rec, open(f"{OUT}/timing_extra50.json", "w"), indent=1)
    for m, r in rec.items():
        print(f"{m:8s} F={r['F']:8.0f} total={(r['t_build'] + r['t_gram'] + r['t_solve']):8.2f} s",
              flush=True)


if __name__ == "__main__":
    main()
