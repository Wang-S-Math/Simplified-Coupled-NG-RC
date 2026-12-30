# -*- coding: utf-8 -*-
"""Does the *horizon* track graph-recovery quality, or coverage of the true edges?

The manuscript's inference section quotes out-of-sample AUC (1.00 / 0.90 / 0.88 /
0.84 at N = 7 / 10 / 20 / 50) and a replicate check (run_infer_sweepN.py,
run_infer_rewire.py) shows that number moves by +-0.1 between graphs of the same
size, so it is not a size trend and it is not what the method is for.  What the
method is for is the prediction horizon: a candidate set that contains every true
in-edge should support a horizon close to the true-graph one even if it also
carries many spurious edges, i.e. even when AUC is poor.  That is the claim this
script measures directly, per graph:

  VPS(true graph)                       -- reference
  VPS(every node as candidate)          -- coverage guaranteed, AUC irrelevant
  VPS(threshold rho)  for a grid of rho -- with the coverage of rho recorded

so each graph gives a (coverage, VPS) curve instead of a single ranking score.
The quantity that cannot be repaired by any threshold is an edge whose score is
non-positive on a design where the target's own history is already included:
those are counted as `invisible` and they cap the coverage reachable by threshold.

Scoring and rollout protocols are copied from run_infer.infer / run_infer.edge_effects
unchanged (lam = 1e-4 for the score, lam = 1e-8 for prediction, 600-step cap,
20 test starts, median reported).

Usage:  python run_infer_coverage.py <N> <kind> [<seed> ...]
        kind = dep | rewire | fresh
Writes: results/cov<N>_<kind>[_<seed>].json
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
from scngrc import core, exp, pipe
import run_infer as R

OUT = R.OUT
D, K, Q0 = 3, 3, 100
N_ROLL, N_STARTS, LAM_PRED = 600, 20, 1e-8


def order_param(X, d=3):
    from scipy.signal import hilbert
    x = X[:, 0::d]
    ph = np.angle(hilbert(x - x.mean(0), axis=0))
    return float(np.abs(np.exp(1j * ph).mean(axis=1)).mean())


def rewire(W0, seed):
    rng = np.random.default_rng(seed)
    n = W0.shape[0]
    W = np.zeros((n, n))
    for i in range(n):
        k = int((W0[i] > 0.01).sum())
        if k:
            W[i, rng.choice([j for j in range(n) if j != i], size=k,
                            replace=False)] = 1.0
    return W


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


def vps_for(W, Xtr, Xte, cc):
    """Same fit/rollout/vps protocol as run_infer.edge_effects.fit_eval."""
    tr, va = Xtr[:10000], Xtr[10000:]
    ds = exp.build_node_design(tr, cc, "scng", D, K)
    wouts, iil, jjl = [], [], []
    for i in range(W.shape[0]):
        F, ii, jj = ds[i]
        G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
        wouts.append(core.solve_from_gram(G, B, LAM_PRED))
        iil.append(ii)
        jjl.append(jj)
    ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_STARTS).astype(int)
    pt = exp.rollout_multi(wouts, (ts - 1), Xte, N_ROLL, cc, iil, jjl, D, K)
    truth = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)
    v = exp.vps_multi(pt, truth, 0.5)
    return float(np.mean(v)), float(np.median(v))


def cc_from_pred(W, pred):
    return [[int(j) for j in np.nonzero(pred[i])[0]] for i in range(W.shape[0])]


def main(N, kind, seeds=(0,)):
    W0 = np.load(f"{_ROOT}/data/llzc{N}.npz")["arr_0"]
    for seed in seeds:
        t0 = time.perf_counter()
        if kind == "dep":
            W = W0
        elif kind == "rewire":
            W = rewire(W0, seed)
            assert int((W > 0.01).sum()) == int((W0 > 0.01).sum())
        else:
            W = fresh(W0, seed)
        if kind == "dep":
            _, Xtr, Xte = exp.load_repo(N)
        else:
            X = core.integrate(W, eps=0.30, dt=0.01, nsteps=42000,
                               dt_int=0.0025, transient=40.0, seed=7)
            if np.isnan(X).any():
                raise SystemExit(f"seed {seed} diverged")
            X = X[::2]
            tr, te = X[1000:15000], X[15000:20000]
            s = np.ceil(tr.max() + 1)
            Xtr, Xte = tr / s, te / s
            exp.load_repo = lambda *_a, **_k: (W, Xtr, Xte)

        lab = (W > 0.01)
        mask = ~np.eye(N, dtype=bool)
        res = R.infer(N)                      # scores, untouched protocol
        G = np.array(res["G_out"])
        AUC = res["AUC_out"]
        invisible = int(sum(1 for i in range(N)
                            for j in np.nonzero(lab[i])[0] if G[i, j] <= 0))

        v_mean, v_med = vps_for(W, Xtr, Xte, cc_from_pred(W, lab & mask))
        allc = mask.copy()
        a_mean, a_med = vps_for(W, Xtr, Xte, cc_from_pred(W, allc))

        rows = []
        for rho in [-0.01, -0.005, 0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10]:
            pred = (G >= rho) & mask
            tp = int((pred & lab).sum())
            fp = int((pred & ~lab).sum())
            cov = tp / int(lab.sum())
            m, md = vps_for(W, Xtr, Xte, cc_from_pred(W, pred))
            rows.append(dict(rho=rho, tp=tp, fp=fp, coverage=cov,
                             vps_mean=m, vps_med=md))
            print(f"  rho={rho:+.3f} cov={cov:.3f} fp={fp:4d} "
                  f"vps={md:.1f}", flush=True)

        out = dict(N=N, kind=kind, seed=seed, edges=int(lab.sum()),
                   AUC_out=AUC, invisible=invisible,
                   vps_true_mean=v_mean, vps_true_med=v_med,
                   vps_allcand_mean=a_mean, vps_allcand_med=a_med,
                   ratio_allcand=a_med / max(1e-9, v_med),
                   grid=rows, wall=time.perf_counter() - t0)
        path = (f"{OUT}/cov{N}_dep.json" if kind == "dep"
                else f"{OUT}/cov{N}_{kind}_{seed}.json")
        json.dump(out, open(path, "w"), indent=1)
        print(f"N={N} {kind} seed{seed}: AUC={AUC:.3f} invisible={invisible} "
              f"VPS true={v_med:.1f} all-cand={a_med:.1f} "
              f"ratio={out['ratio_allcand']:.2f} ({out['wall']:.0f}s)", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]), a[1], [int(x) for x in a[2:]] or (0,))
