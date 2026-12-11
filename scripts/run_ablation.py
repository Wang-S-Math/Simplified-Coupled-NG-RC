# -*- coding: utf-8 -*-
"""Where does the aggressive ablation break?

Two feature sets share the same "no neighbour-only monomials" truncation:
    SCNG      : target block  +  all monomials with >=1 target variable
    self_lin  : target block  +  target-only quadratic  +  *linear* neighbour terms
`self_lin` additionally drops every product of a target variable with a
neighbour variable.  Those terms enter the discrete flow map at O(dt^2) through
Df(u_i) * (eps c_i), i.e. with a relative weight ~ dt * ||Df|| compared with the
leading linear neighbour term.  So the ablation should break when

    (i)  dt is large (dt*||Df|| ~ 1),  while eps stays small so that the
         neighbour-only terms dropped by SCNG are still O(eps^2);
    (ii) the coupling itself is nonlinear, so the neighbour enters the vector
         field at first order and its products cannot be absorbed.

This script scans both axes and reports the one-step model error (a clean,
saturation-free measure) together with VPS.
"""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import sys, os, json
import numpy as np
sys.path.insert(0, _ROOT)
from scngrc import core, exp, pipe

OUT = os.path.join(_ROOT, "results")
D, K = 3, 3
W7 = np.load(f"{_ROOT}/data/llzc7.npz")["arr_0"]
CC7 = exp.cc_of(W7)
SETS = ["full", "scng", "self_lin"]


def run_case(eps, dt_sub, nl=0, gamma=0, seed=11, nsteps=None,
             n_tr=8000, n_va=1200, n_roll=600, n_starts=10):
    nsteps = nsteps or 12000 * dt_sub
    X = core.integrate(W7, eps=eps, dt=0.01, nsteps=nsteps, kind="lorenz", nl=nl,
                       gamma=gamma, dt_int=0.005, transient=40.0, seed=seed)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::dt_sub]
    if len(X) < n_tr + n_va + n_roll + 20:
        return None
    X = X / np.ceil(X.max() + 1)
    tr, va, te = X[:n_tr], X[n_tr:n_tr + n_va], X[n_tr + n_va:]
    res = {}
    for mask in SETS:
        r = pipe.evaluate(X, CC7, mask, D, K, n_tr=n_tr, n_va=n_va,
                          n_roll=n_roll, n_starts=n_starts)
        wo = None
        # one-step error on the validation block with the selected lambda
        ds = exp.build_node_design(tr, CC7, mask, D, K)
        errs = []
        for i in range(7):
            Fi, ii, jj = ds[i]
            G, B = exp.gram_bank(Fi[100:-1], tr[101:, i * D:(i + 1) * D])
            w = core.solve_from_gram(G, B, r["lam"])
            Fv = va
            V = np.concatenate(
                [np.roll(va[:, i * D:(i + 1) * D], s, axis=0) for s in range(K)] +
                [np.roll(va[:, j * D:(j + 1) * D], s, axis=0)
                 for j in CC7[i] for s in range(K)], axis=1)
            if mask == "ing":
                V = V[:, :D * K]
            Fh = core.design(V[100:-1], mask, D, K, len(CC7[i]))
            tgt = va[101:, i * D:(i + 1) * D]
            errs.append(np.sqrt(np.mean(((Fh @ w.T - tgt) / tgt.std(0)) ** 2)))
        r["onestep"] = float(np.mean(errs))
        res[mask] = r
    return res


def fmt(tag, res):
    if res is None:
        print(f"{tag}: diverged / too short")
        return None
    line = f"{tag}  1-step: " + " ".join(f"{m}={res[m]['onestep']:.5f}" for m in SETS)
    line += "   VPS: " + " ".join(f"{m}={res[m]['vps']:.0f}" for m in SETS)
    # relative degradation of the ablation
    line += (f"   abl/SCNG={res['self_lin']['onestep'] / res['scng']['onestep']:.2f}"
             f"  full/SCNG={res['full']['onestep'] / res['scng']['onestep']:.2f}")
    print(line, flush=True)
    return res


if __name__ == "__main__":
    out = {}
    cases = [
        ("lin eps=0.3 dt=0.02", dict(eps=0.3, dt_sub=2)),
        ("lin eps=0.3 dt=0.05", dict(eps=0.3, dt_sub=5)),
        ("lin eps=0.3 dt=0.07", dict(eps=0.3, dt_sub=7)),
        ("lin eps=1.0 dt=0.05", dict(eps=1.0, dt_sub=5)),
        ("quad eps=0.3 dt=0.02", dict(eps=0.3, dt_sub=2, nl=1)),
        ("quad eps=1.0 dt=0.02", dict(eps=1.0, dt_sub=2, nl=1)),
        ("quad eps=1.0 dt=0.05", dict(eps=1.0, dt_sub=5, nl=1)),
        ("GammaI eps=0.1 dt=0.02", dict(eps=0.1, dt_sub=2, gamma=1)),
        ("GammaI eps=0.3 dt=0.02", dict(eps=0.3, dt_sub=2, gamma=1)),
        ("GammaI eps=0.3 dt=0.05", dict(eps=0.3, dt_sub=5, gamma=1)),
    ]
    for tag, kw in cases:
        r = run_case(**kw)
        fmt(tag, r)
        if r:
            out[tag] = dict(**kw, **r)
        json.dump(out, open(f"{OUT}/ablation.json", "w"), indent=1)
    print("done")
