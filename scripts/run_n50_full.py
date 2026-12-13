# -*- coding: utf-8 -*-
"""N=50, all eight methods, same protocol as redraw_all.py.

Two things were previously impossible on a 32 GB machine and are revisited here
on a 128 GB one:

  * NG-RC  -- the global library has F = 101 926 features, so the primal normal
              equations need an 83 GB Gram matrix.  Fitted here by the exact
              dual (kernel) form, all 17 lambdas from one factorisation.
  * ACNG-RC -- the all-neighbour local library has 4 465 features per node and
              50 nodes; build_node_design() materialises all of them at once
              (50 x 13900 x 4465 x 8 B = 25 GB).  Fitted here node by node, so
              only one Gram (160 MB) is resident at a time.

Everything else is unchanged: Q0=100, lambda = 10^{-1..-9} in half decades,
eight test starts inside the test block, median VPS with IQR, three random
draws for the rewired/deleted/random graphs, n_roll = 350.

Usage:  python run_n50_full.py            # all eight
        python run_n50_full.py NG ACNG    # a subset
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp
from redraw_all import variants, ORDER8, LAMS, Q0, N_START, N_DRAW, CAP

OUT = os.path.join(_ROOT, "results")
N = 50
N_ROLL = CAP[N]


# --------------------------------------------------------------- NG-RC, dual
def ngrc_dual(Xtr, Xte, n_roll):
    """All lambdas from one streamed kernel factorisation."""
    n_x = Xtr.shape[1]
    L = n_x * 3                                    # 450
    iu = np.triu_indices(L, 0)
    Fdim = L + len(iu[0]) + 1                      # 101 926
    n = len(Xtr) - Q0 - 1                          # 13 899
    R_rows = np.concatenate([np.roll(Xtr, s, axis=0) for s in range(3)],
                            axis=1)[Q0:-1]
    U = Xtr[Q0 + 1:]
    blk = 4000

    t0 = time.perf_counter()
    M = np.zeros((n, n))
    for a in range(0, len(iu[0]), blk):
        b = min(a + blk, len(iu[0]))
        Rb = R_rows[:, iu[0][a:b]] * R_rows[:, iu[1][a:b]]
        M += Rb @ Rb.T
        del Rb
    M += R_rows @ R_rows.T
    M += 1.0                                       # bias column
    t_kernel = time.perf_counter() - t0

    res = dict(kind="global", nfeat=float(Fdim), vps=[], q1=[], q3=[], vps_one=[],
               t_build=0.0, t_gram=t_kernel, t_solve=[])
    starts = np.linspace(2 * 3 + 2, len(Xte) - n_roll - 2, N_START).astype(int)
    truth = np.stack([Xte[s + 1:s + 1 + n_roll] for s in starts], axis=1)
    for lam in LAMS:
        t1 = time.perf_counter()
        A = np.linalg.solve(M + lam * np.eye(n), U)
        Wt = np.empty((Fdim, n_x))
        for a in range(0, len(iu[0]), blk):
            b = min(a + blk, len(iu[0]))
            Rb = R_rows[:, iu[0][a:b]] * R_rows[:, iu[1][a:b]]
            Wt[L + a:L + b] = Rb.T @ A          # quadratic block sits after L
            del Rb
        Wt[:L] = R_rows.T @ A
        Wt[-1] = A.sum(0)
        res["t_solve"].append(time.perf_counter() - t1)

        W = Wt.T                                    # (3N, F)
        pred = exp.rollout_global_multi(W, starts, Xte, n_roll, 3, 3)
        v = exp.vps_multi(pred, truth, 0.5)
        res["vps"].append(float(np.median(v)))
        res["q1"].append(float(np.percentile(v, 25)))
        res["q3"].append(float(np.percentile(v, 75)))
        res["vps_one"].append(int(v[0]))
        print(f"    lam=1e{np.log10(lam):5.1f} VPS={np.median(v):6.1f}", flush=True)
        del A, Wt, W
    return res


# --------------------------------------------------- local methods, node-wise
def local_nodewise(Xtr, cc, kind, Xte, n_roll):
    """Build, accumulate and discard one node at a time (peak ~1 GB)."""
    NN = len(cc)
    Lg = core.make_lagged(Xtr, 3, 3)
    t_build = t_gram = 0.0
    Gs, Bs, iil, jjl = [], [], [], []
    feats = []
    for i in range(NN):
        t1 = time.perf_counter()
        idx = [i] if kind == "ing" else [i] + cc[i]
        V = np.concatenate([Lg[:, j * 9:(j + 1) * 9] for j in idx], axis=1)
        Fi = core.design(V, kind, 3, 3, len(idx) - 1)
        ii, jj = core.index_pairs(len(idx) - 1, 3, 3,
                                  "self" if kind == "ing" else kind)
        t_build += time.perf_counter() - t1
        t1 = time.perf_counter()
        A = Fi[Q0:-1]
        Gs.append(A.T @ A)
        Bs.append(A.T @ Xtr[Q0 + 1:, i * 3:(i + 1) * 3])
        t_gram += time.perf_counter() - t1
        iil.append(ii)
        jjl.append(jj)
        feats.append(Fi.shape[1])
        del Fi, A, V
    res = dict(kind=kind, nfeat=float(np.mean(feats)), vps=[], q1=[], q3=[],
               vps_one=[], t_build=t_build, t_gram=t_gram, t_solve=[])
    starts = np.linspace(2 * 3 + 2, len(Xte) - n_roll - 2, N_START).astype(int)
    truth = np.stack([Xte[s + 1:s + 1 + n_roll] for s in starts], axis=1)
    for lam in LAMS:
        t1 = time.perf_counter()
        wouts = [core.solve_from_gram(Gs[i], Bs[i], lam) for i in range(NN)]
        res["t_solve"].append(time.perf_counter() - t1)
        pred = exp.rollout_multi(wouts, starts, Xte, n_roll, cc, iil, jjl,
                                 3, 3, masks=[kind] * NN)
        v = exp.vps_multi(pred, truth, 0.5)
        res["vps"].append(float(np.median(v)))
        res["q1"].append(float(np.percentile(v, 25)))
        res["q3"].append(float(np.percentile(v, 75)))
        res["vps_one"].append(int(v[0]))
        print(f"    lam=1e{np.log10(lam):5.1f} VPS={np.median(v):6.1f}", flush=True)
    return res


def main(which):
    store = {}
    path = f"{OUT}/n50_full.json"
    if os.path.exists(path):
        store = json.load(open(path))
    for m in which:
        draws = N_DRAW if m in ("ZCNG-RC", "JCNG-RC", "RCNG-RC") else 1
        acc = None
        for d in range(draws):
            t = time.perf_counter()
            _, Xtr, Xte, spec = variants(N, draw=d)
            if m == "NG-RC":
                r = ngrc_dual(Xtr, Xte, N_ROLL)
            else:
                r = local_nodewise(Xtr, spec[m]["cc"], spec[m]["kind"],
                                   Xte, N_ROLL)
            if acc is None:
                acc = {k: (list(v) if isinstance(v, list) else v)
                       for k, v in r.items()}
            else:
                for k in ("vps", "q1", "q3", "vps_one", "t_solve"):
                    acc[k] = list(np.mean([acc[k], r[k]], axis=0))
                acc["t_build"] += r["t_build"]
                acc["t_gram"] += r["t_gram"]
            print(f"  {N} {m:8s} draw {d + 1}/{draws} F={r['nfeat']:7.0f} "
                  f"peak={max(r['vps']):5.0f} ({time.perf_counter() - t:6.1f} s)",
                  flush=True)
        if draws > 1:
            acc["t_build"] /= draws
            acc["t_gram"] /= draws
        store[m] = acc
        json.dump(store, open(path, "w"), indent=1)
    print("written", path)


if __name__ == "__main__":
    sel = sys.argv[1:] or [m.split("-")[0] if m != "NG-RC" else "NG"
                           for m in ORDER8]
    todo = [m for m in ORDER8
            if any(m.upper().startswith(s.upper()) for s in sel)]
    print("running", todo, flush=True)
    t = time.perf_counter()
    main(todo)
    print(f"== finished in {time.perf_counter() - t:.0f} s", flush=True)
