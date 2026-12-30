# -*- coding: utf-8 -*-
"""One protocol, every ablation variant --- the numbers behind the summary table.

N = 7 coupled Lorenz, eps = 0.30, dt = 0.02, d = 3, k = 3, p = 2.
Train on the first 10 000 samples of the training record, validate on the
remaining 4 000 with a rollout as long as the test block, report the median
over 20 starts inside the test block with a cap of 600 steps, and select
lambda on validation only.

Every row is fitted on the same data with the same rule --- including the
five topology variants, which the earlier ablation tables never contained ---
so the columns can be read down the table.  Timings are single-threaded, as
in Figs. 7, 10, 12 and 14 of the manuscript.

Usage
-----
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_ablation_unified.py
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

D, K, Q0 = 3, 3, 100
N_TR, N_ROLL, N_ST, N_VS = 10000, 600, 20, 5
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # as in run_ladder
OUT = os.path.join(_ROOT, "results", "ablation_unified.json")

# methods whose VPS is averaged over three random draws of the perturbation,
# exactly as in the figures; the others need one fit only
DRAWS = {"ZCNG-RC": 3, "JCNG-RC": 3, "RCNG-RC": 3}


def specs(N, cc, draw=0):
    """Neighbour lists and feature kind of every variant (one random draw).

    The order of construction matters: the random state of the generator is
    advanced by ACNG-RC before Z, J and R are built, so copying the order
    keeps the perturbation graphs identical to those of the main figures.
    """
    rng = np.random.default_rng(42 + draw)
    edges = [(i, j) for i in range(N) for j in cc[i]]
    free = [(i, j) for i in range(N) for j in range(N)
            if j != i and j not in cc[i]]
    all_nb = [[j for j in range(N) if j != i] for i in range(N)]
    out = {"NG-RC": dict(kind="global", cc=None),
           "ING-RC": dict(kind="ing", cc=cc),
           "T1": dict(kind="self_lin", cc=cc),
           "SCNG-RC": dict(kind="scng", cc=cc),
           "CNG-RC, reduced": dict(kind="local_nn", cc=cc),
           "CNG-RC": dict(kind="full", cc=cc),
           "ACNG-RC": dict(kind="scng", cc=all_nb)}
    c = [list(x) for x in cc]
    for k in rng.choice(len(free), min(2, len(free)), replace=False):
        c[free[k][0]].append(free[k][1])
    out["ZCNG-RC"] = dict(kind="scng", cc=c)
    c = [list(x) for x in cc]
    for k in rng.choice(len(edges), min(2, len(edges)), replace=False):
        c[edges[k][0]].remove(edges[k][1])
    out["JCNG-RC"] = dict(kind="scng", cc=c)
    c = [[] for _ in range(N)]
    for k in rng.choice(len(free), min(len(edges), len(free)), replace=False):
        c[free[k][0]].append(free[k][1])
    out["RCNG-RC"] = dict(kind="scng", cc=c)
    return out


def evaluate(Xtr, Xte, spec):
    """Fit, select lambda on validation, report the test distribution."""
    kind, cc = spec["kind"], spec["cc"]
    N = 0 if cc is None else len(cc)
    tr, va = Xtr[:N_TR], Xtr[N_TR:]
    # the validation starts and the test starts of run_ladder, so that the
    # rows of this table reproduce the numbers of the pruning-ladder table
    vs = np.arange(200, len(va) - 400, 200)
    ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_ST).astype(int)
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
    tt = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)

    t0 = time.perf_counter()
    if kind == "global":
        F, ii, jj = exp.build_global_design(tr, D, K)
        nfeat = float(F.shape[1])
        t_build = time.perf_counter() - t0
        t1 = time.perf_counter()
        G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, :])
        t_gram = time.perf_counter() - t1
        bank = exp.solve_all(G, B, LAMS, mode="eig")
        best, bv = None, -1.0
        for lam in LAMS:
            pv = exp.rollout_global_multi(bank[lam], vs - 1, va, N_ROLL, D, K)
            v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
            if v > bv:
                bv, best = v, lam
        t2 = time.perf_counter()
        wo = core.solve_from_gram(G, B, best)
        t_solve = time.perf_counter() - t2
        pt = exp.rollout_global_multi(bank[best], ts - 1, Xte, N_ROLL, D, K)
        # Eq. (19): per-node normalised RMSE, then average over nodes
        tgt = tr[Q0 + 1:, :]
        pred = F[Q0:-1] @ wo.T
        e1 = float(np.mean([
            float(np.sqrt(np.mean(((pred[:, i * D:(i + 1) * D]
                                   - tgt[:, i * D:(i + 1) * D])
                                  / tgt[:, i * D:(i + 1) * D].std(0)) ** 2)))
            for i in range(tr.shape[1] // D)]))
        del F, G, B
    else:
        ds = exp.build_node_design(tr, cc, kind, D, K)
        t_build = time.perf_counter() - t0
        bank, iil, jjl, nfs, Gs, Bs = [], [], [], [], [], []
        t_gram = 0.0
        for i in range(N):
            Fi, ii, jj = ds[i]
            t1 = time.perf_counter()
            Gi, Bi = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
            t_gram += time.perf_counter() - t1
            bank.append(exp.solve_all(Gi, Bi, LAMS, mode="eig"))
            iil.append(ii)
            jjl.append(jj)
            nfs.append(Fi.shape[1])
            Gs.append(Gi)
            Bs.append(Bi)
        nfeat = float(np.mean(nfs))
        best, bv = None, -1.0
        for lam in LAMS:
            wo = [b[lam] for b in bank]
            pv = exp.rollout_multi(wo, vs - 1, va, N_ROLL, cc, iil, jjl, D, K,
                                   masks=[kind] * N)
            v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
            if v > bv:
                bv, best = v, lam
        t2 = time.perf_counter()
        wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
        t_solve = time.perf_counter() - t2
        pt = exp.rollout_multi(wo, ts - 1, Xte, N_ROLL, cc, iil, jjl, D, K,
                               masks=[kind] * N)
        e1 = 0.0
        for i in range(N):
            Fi = ds[i][0]
            tgt = tr[Q0 + 1:, i * D:(i + 1) * D]
            e1 += float(np.sqrt(np.mean((((Fi[Q0:-1] @ wo[i].T) - tgt)
                                        / tgt.std(0)) ** 2)))
        e1 /= N

    vps = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    return dict(kind=kind, nfeat=nfeat, lam=best, val=bv,
                vps=float(np.median(vps)), vps_mean=float(np.mean(vps)),
                q1=float(np.percentile(vps, 25)),
                q3=float(np.percentile(vps, 75)),
                e1=float(e1),
                t_build=t_build, t_gram=t_gram, t_solve=t_solve,
                t_fit=t_build + t_gram + t_solve)


def main():
    N = 7
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    order = ["NG-RC", "ING-RC", "T1", "SCNG-RC", "CNG-RC, reduced", "CNG-RC",
             "ACNG-RC", "ZCNG-RC", "JCNG-RC", "RCNG-RC"]
    store = {}
    for m in order:
        t0 = time.perf_counter()
        per = [evaluate(Xtr, Xte, specs(N, cc, draw=d)[m])
               for d in range(DRAWS.get(m, 1))]
        acc = dict(per[0])
        if len(per) > 1:
            # equal-weight average over the perturbation draws.  An
            # incremental acc = 0.5*(acc + new) would weight three draws
            # (1/4, 1/4, 1/2) instead of (1/3, 1/3, 1/3), which is not the
            # average the manuscript states.
            for key in ("vps", "vps_mean", "q1", "q3", "e1"):
                acc[key] = sum(p[key] for p in per) / len(per)
            for key in ("t_build", "t_gram", "t_solve", "t_fit"):
                acc[key] = min(p[key] for p in per)
        store[m] = acc
        print(f"  {m:17s} F={acc['nfeat']:7.1f} lam*={acc['lam']:.0e} "
              f"VPS={acc['vps']:6.1f} [{acc['q1']:.0f},{acc['q3']:.0f}] "
              f"E1={acc['e1']:.2e} t={acc['t_fit']:6.3f}s "
              f"({time.perf_counter() - t0:5.1f}s)", flush=True)
        json.dump(store, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
