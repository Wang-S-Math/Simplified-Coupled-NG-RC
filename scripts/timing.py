# -*- coding: utf-8 -*-
"""Stand-alone timing pass for the training-cost figure.

Wall-clock timings taken inside a long experiment are contaminated by whatever
else is running on the machine, so the cost figure is measured here, in its own
process, single-threaded, with the machine otherwise idle and with the minimum
over repeated calls (the minimum is the least noisy estimator of the cost of a
deterministic computation).

Measured per (N, method):
    t_build  feature matrix construction
    t_gram   accumulation of G = F^T F and B = F^T Y
    t_solve  one ridge solve at lambda = 1e-6
    F        number of features per node (mean over nodes) or in total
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
import redraw_all as R

OUT = os.path.join(_ROOT, "results")
Q0, D, K = 100, 3, 3
LAM = 1e-6
REP = 5


def best(fn, rep=REP):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter()
        out = fn()
        t.append(time.perf_counter() - t0)
    return min(t), out


def one(N, Xtr, spec):
    kind, cc = spec["kind"], spec["cc"]
    rec = {"kind": kind}
    if kind == "global":
        def build():
            Lg = np.concatenate([np.roll(Xtr, s, axis=0) for s in range(K)], axis=1)
            ii, jj = np.triu_indices(Lg.shape[1], 0)
            return np.hstack([Lg, Lg[:, ii] * Lg[:, jj], np.ones((len(Lg), 1))])
        rec["t_build"], F = best(build, 3)
        rec["F"] = F.shape[1]
        A, Y = F[Q0:-1], Xtr[Q0 + 1:, :]
        rec["t_gram"], (G, B) = best(lambda: (A.T @ A, A.T @ Y), 3)
        del F, A
        rec["t_solve"], _ = best(lambda: core.solve_from_gram(G, B, LAM))
        rec["t_sweep"] = rec["t_build"] + rec["t_gram"] + 19 * rec["t_solve"]
        return rec

    rec["t_build"], ds = best(lambda: exp.build_node_design(Xtr, cc, kind, D, K), 3)
    rec["F"] = float(np.mean([ds[i][0].shape[1] for i in range(N)]))
    rec["F_max"] = int(max(ds[i][0].shape[1] for i in range(N)))

    def gram():
        Gs, Bs = [], []
        for i in range(N):
            Fi = ds[i][0]
            Gs.append(Fi[Q0:-1].T @ Fi[Q0:-1])
            Bs.append(Fi[Q0:-1].T @ Xtr[Q0 + 1:, i * D:(i + 1) * D])
        return Gs, Bs

    rec["t_gram"], (Gs, Bs) = best(gram, 3)
    del ds

    def solve():
        return [core.solve_from_gram(Gs[i], Bs[i], LAM) for i in range(N)]

    rec["t_solve"], _ = best(solve)
    rec["t_sweep"] = rec["t_build"] + rec["t_gram"] + 19 * rec["t_solve"]
    return rec


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [7, 10, 20, 50]
    for N in sizes:
        W, Xtr, Xte, _ = R.variants(N)
        Xtr = Xtr[:10000]   # r420: the timing pass uses the 10 000-sample baseline fitting block
        rec = {}
        for m in R.ORDER8 if N <= 10 else (R.ORDER20 if N == 20 else R.ORDER6):
            rec[m] = one(N, Xtr, R.variants(N)[3][m])
            r = rec[m]
            print(f"{N:3d} {m:8s} F={r['F']:8.0f} build={1e3 * r['t_build']:9.2f} ms"
                  f" gram={1e3 * r['t_gram']:9.2f} ms solve={1e3 * r['t_solve']:7.3f} ms"
                  f"  sweep={r['t_sweep']:7.2f} s", flush=True)
        json.dump(rec, open(f"{OUT}/timing_{N}.json", "w"), indent=1)
    print("done")
