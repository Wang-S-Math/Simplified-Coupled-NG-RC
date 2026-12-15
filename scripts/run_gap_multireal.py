# -*- coding: utf-8 -*-
"""Gap 4: does every conclusion survive a *different network realisation*?

Every headline number in the manuscript comes from one adjacency matrix per
size (the deposited W_7, W_10, W_20, W_50).  It is therefore worth asking
whether the tier ordering T0 << T1 ~ T2 ~ T3 and the "topology matters, library
does not" statement are properties of the method or properties of those four
particular graphs.

This script re-runs the whole ablation ladder of Table IV on freshly drawn
bounded-degree random networks at N = 7 and N = 20, under exactly the protocol
of run_ablation_unified.py (train 10 000 / validate on the rest with a rollout
as long as the reported horizon / median over 20 test starts, 600-step cap,
single-threaded BLAS).  Because a new graph is also a new trajectory, the data
are regenerated at the same parameters as the deposited records
(eps = 0.30, dt = 0.01, dt_int = 0.005, transient 40, Lorenz).

The global NG-RC baseline is included at N = 7 and dropped at N = 20, where a
single realisation already costs ~150 s of solve time and five would buy
nothing the manuscript does not already say.

Output: results/gap_multireal.json   (incremental, completed cases are skipped)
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
from run_ablation_unified import evaluate

OUT = os.path.join(_ROOT, "results")
N_TR = 10000
NSTEPS = 50000          # raw integration at dt = 0.01, subsampled by 2 below
REALIZATIONS = 5


def log(*a):
    print(*a, flush=True)


def make_case(N, seed):
    """A fresh bounded-degree random network plus its Lorenz trajectory.

    Reproduces the deposited records exactly (Sec. IV.A of the manuscript):
    integration at dt = 0.01 for 50 000 samples, every second sample retained
    (effective dt = 0.02), the first 1 000 retained samples dropped as
    transient, blocks 1 000--15 000 / 15 000--20 000 as train / test, and the
    rescaling by ceil(max of the training block + 1) that exp.load_repo does.
    """
    W = core.random_digraph(N, 2, seed=seed)
    X = core.integrate(W, eps=0.3, dt=0.01, nsteps=NSTEPS, dt_int=0.005,
                       transient=40.0, seed=seed)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::2]                                   # effective dt = 0.02
    tr = X[1000:15000]
    suo = np.ceil(tr.max() + 1)
    return W, X / suo


def library_specs(N, cc):
    """The ladder of Table IV for one graph (no random perturbations here:
    ZCNG/JCNG/RCNG are already perturbation studies on the deposited graph)."""
    all_nb = [[j for j in range(N) if j != i] for i in range(N)]
    return [
        ("ING-RC", "ing", cc),
        ("LCNG-RC", "self_lin", cc),
        ("SCNG-RC", "scng", cc),
        ("CNG-RC reduced", "local_nn", cc),
        ("CNG-RC", "full", cc),
        ("ACNG-RC", "scng", all_nb),
    ]


def main():
    path = f"{OUT}/gap_multireal.json"
    res = json.load(open(path)) if os.path.exists(path) else {"cases": {}}
    for N in (7, 20):
        for r in range(REALIZATIONS):
            seed = 1000 + 37 * r
            key = f"N{N}_seed{seed}"
            if key in res["cases"]:
                log(f"skip {key}")
                continue
            W, X = make_case(N, seed)
            cc = exp.cc_of(W)
            deg = np.array([len(c) for c in cc])
            Xtr, Xte = X[1000:15000], X[15000:20000]
            log(f"--- {key}: edges={int((W > 0.01).sum())} "
                f"indeg {deg.mean():.2f} (max {deg.max()}) "
                f"zero-indeg {int((deg == 0).sum())} X={X.shape}", )
            row = {}
            for name, kind, c in library_specs(N, cc):
                if kind == "global":
                    continue
                t0 = time.perf_counter()
                try:
                    v = evaluate(Xtr, Xte, dict(kind=kind, cc=c))
                except Exception as exc:            # keep going, record failure
                    log(f"    {name:15s} FAILED {exc}")
                    row[name] = {"error": str(exc)}
                    continue
                row[name] = {k: v[k] for k in
                             ("nfeat", "lam", "val", "vps", "vps_mean",
                              "q1", "q3", "e1", "t_fit")}
                log(f"    {name:15s} F={v['nfeat']:7.1f} lam={v['lam']:.0e} "
                    f"VPS={v['vps']:6.1f} [{v['q1']:.0f},{v['q3']:.0f}] "
                    f"E1={v['e1']:.2e} ({time.perf_counter() - t0:5.1f}s)")
            if N == 7:
                t0 = time.perf_counter()
                v = evaluate(Xtr, Xte, dict(kind="global", cc=None))
                row["NG-RC"] = {k: v[k] for k in
                                ("nfeat", "lam", "val", "vps", "vps_mean",
                                 "q1", "q3", "e1", "t_fit")}
                log(f"    {'NG-RC':15s} F={v['nfeat']:7.1f} lam={v['lam']:.0e} "
                    f"VPS={v['vps']:6.1f} [{v['q1']:.0f},{v['q3']:.0f}] "
                    f"({time.perf_counter() - t0:5.1f}s)")
            res["cases"][key] = dict(N=N, seed=seed, protocol=dict(
                n_tr=N_TR, n_roll=600, n_starts=20, eps=0.3, dt=0.01),
                edges=int((W > 0.01).sum()),
                indeg_mean=float(deg.mean()), indeg_max=int(deg.max()),
                zero_indegree=int((deg == 0).sum()), methods=row)
            json.dump(res, open(path, "w"), indent=1)
    log("wrote results/gap_multireal.json")


if __name__ == "__main__":
    main()
