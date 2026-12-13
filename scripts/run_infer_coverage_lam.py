# -*- coding: utf-8 -*-
"""Coverage versus horizon, each model at its own best penalty.

run_infer_coverage.py fitted every candidate set at a single fixed penalty
(1e-8).  That is unfair to the all-candidate library, which has 2.7x (N = 7) to
13.7x (N = 50) the features per node and therefore wants a stronger ridge; it
gave 55% horizon retention at N = 50 where the size-ladder protocol of
Sec. IV D reports 73%.  This script repeats the comparison with the penalty
chosen per model over the same grid the ladder uses (10^-1 .. 10^-9 in half
decades), so that the number quoted for "coverage guaranteed" is the best that
library can do and the claim is not an artefact of an under-regularised fit.

Design of the measurement, per graph:
  * true graph        -> reference horizon
  * every node as a candidate in-neighbour -> coverage = 1 by construction,
    graph-recovery quality irrelevant
Both are swept over the penalty grid; the reported horizon is the median over
test starts at the penalty that maximises that median (the ladder rule).

Usage:  python run_infer_coverage_lam.py <N> <kind> [<seed> ...]
Writes: results/covlam<N>_<kind>[_<seed>].json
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
import sys
import time

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from scngrc import core, exp
import run_infer as R

OUT = R.OUT
D, K, Q0 = 3, 3, 100
LAMS = 10 ** np.arange(-1, -9.5, -0.5)
CAP = {7: 600, 20: 400, 10: 500, 50: 350}
N_START = 8


def fresh(W0, seed):
    rng = np.random.default_rng(seed)
    n = W0.shape[0]
    W = np.zeros((n, n))
    for i in range(n):
        k = int(rng.binomial(7, 3.0 / 7.0))
        if k:
            W[i, rng.choice([j for j in range(n) if j != i], size=k,
                            replace=False)] = 1.0
    return W


def vps_curve(W, Xtr, Xte, cc, n_roll):
    """Median VPS over test starts for every penalty (Gram built once)."""
    NN = W.shape[0]
    ds = exp.build_node_design(Xtr, cc, "scng", D, K)
    gbs = []
    for i in range(NN):
        F, ii, jj = ds[i]
        G, B = exp.gram_bank(F[Q0:-1], Xtr[Q0 + 1:, i * D:(i + 1) * D])
        gbs.append((G, B, ii, jj))
    starts = np.linspace(2 * D + 2, len(Xte) - n_roll - 2, N_START).astype(int)
    truth = np.stack([Xte[s + 1:s + 1 + n_roll] for s in starts], axis=1)
    curve = []
    for lam in LAMS:
        wouts = [core.solve_from_gram(g, b, lam) for g, b, _, _ in gbs]
        iil = [t[2] for t in gbs]
        jjl = [t[3] for t in gbs]
        pt = exp.rollout_multi(wouts, starts, Xte, n_roll, cc, iil, jjl, D, K)
        v = exp.vps_multi(pt, truth, 0.5)
        curve.append((float(np.median(v)), float(np.mean(v)), float(lam)))
    best = max(curve, key=lambda t: t[0])
    return best, curve


def cc_from_pred(W, pred):
    return [[int(j) for j in np.nonzero(pred[i])[0]] for i in range(W.shape[0])]


def main(N, kind, seeds=(0,)):
    W0 = np.load(f"{_ROOT}/data/llzc{N}.npz")["arr_0"]
    n_roll = CAP[N]
    for seed in seeds:
        t0 = time.perf_counter()
        W = W0 if kind == "dep" else fresh(W0, seed)
        if kind == "dep":
            _, Xtr, Xte = exp.load_repo(N)
        else:
            X = core.integrate(W, eps=0.30, dt=0.01, nsteps=42000, dt_int=0.0025,
                               transient=40.0, seed=7)
            assert not np.isnan(X).any(), "diverged"
            X = X[::2]
            tr, te = X[1000:15000], X[15000:20000]
            s = np.ceil(tr.max() + 1)
            Xtr, Xte = tr / s, te / s
        lab = (W > 0.01)
        mask = ~np.eye(N, dtype=bool)
        (tm, tmean, tlam), tcurve = vps_curve(W, Xtr, Xte, cc_from_pred(W, lab & mask), n_roll)
        (am, amean, alam), acurve = vps_curve(W, Xtr, Xte, cc_from_pred(W, mask.copy()), n_roll)
        out = dict(N=N, kind=kind, seed=seed, edges=int(lab.sum()), n_roll=n_roll,
                   vps_true=tm, vps_true_mean=tmean, lam_true=tlam,
                   vps_allcand=am, vps_allcand_mean=amean, lam_allcand=alam,
                   ratio=am / max(1e-9, tm),
                   curve_true=tcurve, curve_allcand=acurve,
                   wall=time.perf_counter() - t0)
        path = (f"{OUT}/covlam{N}_dep.json" if kind == "dep"
                else f"{OUT}/covlam{N}_{kind}_{seed}.json")
        json.dump(out, open(path, "w"), indent=1)
        print(f"N={N} {kind} seed{seed}: true={tm:.1f} (lam={tlam:.0e}) "
              f"allcand={am:.1f} (lam={alam:.0e}) ratio={out['ratio']:.2f} "
              f"({out['wall']:.0f}s)", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), a[1], [int(x) for x in a[2:]] or (0,))
