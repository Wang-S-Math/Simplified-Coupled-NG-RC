# -*- coding: utf-8 -*-
"""Restate the VPS(lambda) curves of results/redraw_vps_<N>.json under the
FITTING(training)-block normaliser.

The curves shipped before this script were baked with the default vps_multi
denominator, i.e. the std of the test-block truth.  The manuscript's global
protocol statement says every statistic except the input rescaling is pinned
to the fitting block, so those curves contradicted it.  This script recomputes
ONLY the four VPS fields (vps, q1, q3, vps_one) with scale=np.std(Xtr, axis=0);
every other field (t_build, t_gram, t_solve, nfeat, kind) is copied through
untouched so the timing figures are unaffected.

It mirrors redraw_all.one_method exactly (same starts, same lambda grid, same
3-draw equal-weight average for the perturbed-graph variants), so the only
thing that changes is the denominator inside vps_multi.

Usage (from the repository root):
    python scripts/retrain_scope_vps.py 7
    python scripts/retrain_scope_vps.py 7 10 20 50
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

from scngrc import core, exp
from redraw_all import variants, LAMS, Q0, N_START, N_DRAW, CAP

D, K = 3, 3
VPS_KEYS = ("vps", "q1", "q3", "vps_one")
OUT = os.path.join(_ROOT, "results")


def vps_fields(N, Xtr, Xte, spec, n_roll):
    """VPS-only recompute with the fitting-block std as denominator."""
    kind, cc = spec["kind"], spec["cc"]
    starts = np.linspace(2 * K + 2, len(Xte) - n_roll - 2, N_START).astype(int)
    s_tr = np.std(Xtr, axis=0)          # <-- fitting-block normaliser
    out = {k: [] for k in VPS_KEYS}
    if kind == "global":
        # The global library has F=101 926 at N=50, so the primal Gram A.T@A
        # (F x F) is ~77 GiB.  Use the dual (kernel) form W = R^T(M+lam I)^-1 U,
        # exactly the fit the manuscript says is used at this size, so all
        # lambdas share one streamed kernel factorisation.
        truth = np.stack([Xte[s + 1:s + 1 + n_roll] for s in starts], axis=1)
        n_x = Xtr.shape[1]
        L = n_x * K
        iu = np.triu_indices(L, 0)
        Fdim = L + len(iu[0]) + 1
        n = len(Xtr) - Q0 - 1
        R_rows = np.concatenate([np.roll(Xtr, s, axis=0) for s in range(K)],
                                axis=1)[Q0:-1]
        U = Xtr[Q0 + 1:]
        blk = 4000
        M = np.zeros((n, n))
        for a in range(0, len(iu[0]), blk):
            b = min(a + blk, len(iu[0]))
            Rb = R_rows[:, iu[0][a:b]] * R_rows[:, iu[1][a:b]]
            M += Rb @ Rb.T
            del Rb
        M += R_rows @ R_rows.T + 1.0     # linear block + bias column
        for lam in LAMS:
            A = np.linalg.solve(M + lam * np.eye(n), U)
            Wt = np.empty((Fdim, n_x))
            for a in range(0, len(iu[0]), blk):
                b = min(a + blk, len(iu[0]))
                Rb = R_rows[:, iu[0][a:b]] * R_rows[:, iu[1][a:b]]
                Wt[L + a:L + b] = Rb.T @ A
                del Rb
            Wt[:L] = R_rows.T @ A
            Wt[-1] = A.sum(0)
            W = Wt.T                      # (3N, F)
            pred = exp.rollout_global_multi(W, starts, Xte, n_roll, D, K)
            v = exp.vps_multi(pred, truth, 0.5, scale=s_tr)
            out["vps"].append(float(np.median(v)))
            out["q1"].append(float(np.percentile(v, 25)))
            out["q3"].append(float(np.percentile(v, 75)))
            out["vps_one"].append(int(v[0]))
            del A, Wt, W, pred
        return out

    ds = exp.build_node_design(Xtr, cc, kind, D, K)
    iil = [ds[i][1] for i in range(N)]
    jjl = [ds[i][2] for i in range(N)]
    Gs, Bs = [], []
    for i in range(N):
        Fi = ds[i][0]
        Gs.append(Fi[Q0:-1].T @ Fi[Q0:-1])
        Bs.append(Fi[Q0:-1].T @ Xtr[Q0 + 1:, i * D:(i + 1) * D])
    for lam in LAMS:
        wouts = [core.solve_from_gram(Gs[i], Bs[i], lam) for i in range(N)]
        pred = exp.rollout_multi(wouts, starts, Xte, n_roll, cc, iil, jjl,
                                 D, K, masks=[kind] * N)
        truth = np.stack([Xte[s + 1:s + 1 + n_roll] for s in starts], axis=1)
        v = exp.vps_multi(pred, truth, 0.5, scale=s_tr)
        out["vps"].append(float(np.median(v)))
        out["q1"].append(float(np.percentile(v, 25)))
        out["q3"].append(float(np.percentile(v, 75)))
        out["vps_one"].append(int(v[0]))
    return out


def run(N):
    path = f"{OUT}/redraw_vps_{N}.json"
    rec = json.load(open(path))
    n_roll = CAP.get(N, 400)
    for m in list(rec):
        t0 = time.perf_counter()
        old_peak = float(np.max(rec[m]["vps"]))
        draws = N_DRAW if m in ("ZCNG-RC", "JCNG-RC", "RCNG-RC") else 1
        runs = []
        for d in range(draws):
            _, Xtr_d, Xte_d, spec_all = variants(N, draw=d)
            runs.append(vps_fields(N, Xtr_d, Xte_d, spec_all[m], n_roll))
        acc = {k: (np.mean([np.asarray(r[k], float) for r in runs], axis=0)
                   if len(runs) > 1 else np.asarray(runs[0][k], float))
               for k in VPS_KEYS}
        # vps_one was always an int list; keep it integral after averaging
        for k in VPS_KEYS:
            rec[m][k] = [float(x) for x in acc[k]]
        new_peak = float(np.max(rec[m]["vps"]))
        print(f"  N={N:<3d} {m:9s} peak {old_peak:6.1f} -> {new_peak:6.1f} "
              f"({time.perf_counter()-t0:5.1f}s)", flush=True)
    json.dump(rec, open(path, "w"), indent=1)
    return rec


if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]] or [7]:
        t = time.perf_counter()
        run(N)
        print(f"== N={N} done in {time.perf_counter()-t:.0f}s", flush=True)
