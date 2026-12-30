# -*- coding: utf-8 -*-
"""How much does validation-selected lambda lose against a test-block oracle?

For every method the manuscript reports, this script keeps the test-block VPS
of *every* lambda in the grid (20 starting points each) and then compares three
ways of using the grid:

  val          the protocol of the paper: one lambda picked on the validation
               block only, the same lambda for all 20 test starts;
  oracle-glob  a single lambda that maximises the *test-block median* (a global
               oracle that peeks at the test block);
  oracle-ps    for each test start, the lambda with the highest VPS for that
               start --- a per-start oracle, an upper bound no leakage-free protocol
               can reach.

All three columns roll the *re-solved* weights out (core.solve_from_gram), the
same path the main tables use, so the "validation" column reproduces Table IV
exactly and the columns of this table are comparable with each other.

If val is statistically indistinguishable from oracle-ps, the lambda rule is
not what limits the horizon.  Everything else (data, folds, rollouts, cap of
600, threshold 0.5, VPS median) is the unified protocol of
run_ablation_unified.py.

Usage: OPENBLAS_NUM_THREADS=1 python run_oracle.py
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
from run_ablation_unified import LAMS, N_ROLL, N_ST, N_TR, Q0, specs

D, K = 3, 3
OUT = os.path.join(_ROOT, "results", "oracle_lam.json")
METHODS = ["NG-RC", "ING-RC", "T1", "SCNG-RC", "CNG-RC, reduced", "CNG-RC"]


def make_solver(kind, cc, ds_or_F, Gs, Bs):
    """Return solve(lam) -> weight container and rollout(w, starts) -> pred."""
    N = 0 if cc is None else len(cc)

    def solve(lam):
        if kind == "global":
            return core.solve_from_gram(Gs[0], Bs[0], lam)
        return [core.solve_from_gram(Gs[i], Bs[i], lam) for i in range(N)]

    def rollout(w, starts, hist):
        if kind == "global":
            return exp.rollout_global_multi(w, (starts - 1), hist, N_ROLL, D, K)
        # build_node_design returns a dict keyed by node: {i: (F, ii, jj)}
        iil = [ds_or_F[i][1] for i in range(N)]
        jjl = [ds_or_F[i][2] for i in range(N)]
        return exp.rollout_multi(w, (starts - 1), hist, N_ROLL, cc, iil, jjl, D, K,
                                 masks=[kind] * N)

    return solve, rollout


def sweep(Xtr, Xte, spec):
    """VPS under the three lambda policies, all on re-solved weights."""
    kind, cc = spec["kind"], spec["cc"]
    N = 0 if cc is None else len(cc)
    tr, va = Xtr[:N_TR], Xtr[N_TR:]
    vs = np.arange(200, len(va) - 400, 200)
    ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_ST).astype(int)
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
    tt = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)

    if kind == "global":
        F, ii, jj = exp.build_global_design(tr, D, K)
        G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, :])
        Gs, Bs, ds = [G], [B], None
        del F
    else:
        ds = exp.build_node_design(tr, cc, kind, D, K)
        Gs, Bs = [], []
        for i in range(N):
            Fi = ds[i][0]
            Gi, Bi = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
            Gs.append(Gi)
            Bs.append(Bi)
    solve, rollout = make_solver(kind, cc, ds, Gs, Bs)

    # --- validation: one lambda, chosen on validation rollouts only --------
    val_scores = {}
    for lam in LAMS:
        w = solve(lam)
        pv = rollout(w, vs, va)
        val_scores[lam] = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
    lam_val = max(LAMS, key=lambda l: val_scores[l])
    v_val = exp.vps_multi(rollout(solve(lam_val), ts, Xte), tt, 0.5, scale=np.std(tr, axis=0))

    # --- test-block VPS at every lambda (for the two oracle policies) -----
    M = np.empty((len(LAMS), N_ST))
    for a, lam in enumerate(LAMS):
        w = solve(lam)
        M[a] = exp.vps_multi(rollout(w, ts, Xte), tt, 0.5, scale=np.std(tr, axis=0))

    lam_glob = LAMS[int(np.argmax(np.median(M, axis=1)))]
    v_glob = exp.vps_multi(rollout(solve(lam_glob), ts, Xte), tt, 0.5, scale=np.std(tr, axis=0))

    # per-start oracle: roll each start at its own best lambda, re-solved
    v_ps = np.empty(N_ST)
    arg = M.argmax(axis=0)
    for s in range(N_ST):
        w = solve(LAMS[int(arg[s])])
        one = np.array([ts[s]])
        pred = rollout(w, one, Xte)
        v_ps[s] = exp.vps_multi(pred, tt[:, s:s + 1], 0.5, scale=np.std(tr, axis=0))[0]

    return dict(lam_val=float(lam_val), lam_glob=float(lam_glob),
                v_val=v_val, v_glob=v_glob, v_ps=v_ps,
                lam_ps=[float(LAMS[int(a)]) for a in arg],
                val_scores={str(l): val_scores[l] for l in LAMS})


def q(v):
    return (float(np.median(v)), float(np.percentile(v, 25)),
            float(np.percentile(v, 75)))


def main():
    N = 7
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    store = {}
    for m in METHODS:
        t0 = time.perf_counter()
        r = sweep(Xtr, Xte, specs(N, cc, draw=0)[m])
        mv, q1v, q3v = q(r["v_val"])
        mg, _, _ = q(r["v_glob"])
        mp, _, _ = q(r["v_ps"])
        store[m] = dict(lam_val=r["lam_val"], lam_glob=r["lam_glob"],
                        val_median=mv, val_q1=q1v, val_q3=q3v,
                        glob_median=mg, ps_median=mp,
                        lam_ps=r["lam_ps"], val_scores=r["val_scores"])
        print(f"{m:16s} lam_val={r['lam_val']:.0e} val={mv:6.1f} [{q1v:.0f},{q3v:.0f}]"
              f"  lam_glob={r['lam_glob']:.0e} glob={mg:6.1f}"
              f"  per-start-oracle={mp:6.1f}  ({time.perf_counter()-t0:.0f}s)",
              flush=True)
        json.dump(store, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
