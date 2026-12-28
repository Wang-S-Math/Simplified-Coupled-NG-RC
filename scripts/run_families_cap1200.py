# -*- coding: utf-8 -*-
"""Which monomial class does the coupling actually need at leading order?

Five coupling families, chosen so that each injects a *different* monomial
class into the vector field:

  lin         sum_j w_ij (x_j - x_i)            linear in the neighbours
  quad_self   sum_j w_ij (x_j^2 - x_i^2)        neighbour squares, no target
  tgt_nbr     sum_j w_ij (x_i x_j - x_i^2)      target x neighbour
  nbr_sq      (sum_j w_ij x_j)^2 - mean         neighbour x neighbour
  tanh        sum_j w_ij tanh(x_j - x_i)        non-polynomial (approximation test)

Table VIII of the manuscript reports the lin, quad_self and tgt_nbr rows;
the nbr_sq and tanh branches are auxiliary controls and are not reported.

The perturbation size is equalised across families: eps is chosen so that
rms(eps*c) = 0.2 * rms(f) on an uncoupled trajectory.  Without this, a
family comparison would just measure coupling strength.

Feature tiers: ing / self_lin / scng / full (see run_alpha.py).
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
import json
import sys
import time

import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp
from run_alpha import fit_score, TIERS

D, K = 3, 3
FAMILIES = [
    ("lin", 0, {}),
    ("quad_self", 1, {}),
    ("tgt_nbr", 4, {}),
    ("nbr_sq", 5, {}),
    ("tanh", 7, {}),
]


def coupling_unit(X, W, nl, d=D):
    """c at eps = 1 for every row of X."""
    out = np.empty_like(X)
    for t in range(len(X)):
        x = X[t]
        N = W.shape[0]
        Xr = x.reshape(N, 3)
        xi = Xr[:, 0]
        if nl == 1:
            c = (xi ** 2) @ W.T - (xi ** 2) * W.sum(1)
        elif nl == 4:
            S = xi @ W.T
            c = xi * S - (xi ** 2) * W.sum(1)
        elif nl == 5:
            S = xi @ W.T
            q = S ** 2
            c = q - q.mean()
        elif nl == 7:
            diff = xi[None, :] - xi[:, None]
            c = (np.tanh(diff) * W).sum(-1)
        else:
            c = xi @ W.T - xi * W.sum(1)
        # put the coupling in the second component, as in the manuscript
        y = np.zeros_like(Xr)
        y[:, 1] = c
        out[t] = y.reshape(-1)
    return out


def field_unit(X, W):
    """f(u) at eps = 0."""
    out = np.empty_like(X)
    for t in range(len(X)):
        N = W.shape[0]
        Xr = X[t].reshape(N, 3)
        xi, yi, zi = Xr[:, 0], Xr[:, 1], Xr[:, 2]
        f = np.stack([10.0 * (yi - xi), -yi + 28.0 * xi - xi * zi,
                      xi * yi - (8.0 / 3.0) * zi], axis=-1)
        out[t] = f.reshape(-1)
    return out


def choose_eps(X0, W, nl, frac=0.2):
    c = coupling_unit(X0, W, nl)
    f = field_unit(X0, W)
    return frac * np.sqrt(np.mean(f ** 2)) / np.sqrt(np.mean(c ** 2)), \
        float(np.sqrt(np.mean(c ** 2)))


def run(fam, nl, kw, frac=0.2, N=7, nsteps=40000):
    W = exp.load_repo(N)[0]
    cc = exp.cc_of(W)
    # uncoupled trajectory to calibrate eps
    X0 = core.integrate(W, eps=0.0, dt=0.01, nsteps=3000, dt_int=0.005,
                        transient=40.0)
    eps, c_rms = choose_eps(X0, W, nl, frac)
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=nsteps, nl=nl, dt_int=0.005,
                       transient=40.0)
    if np.isnan(X).any():
        bad = int(np.argmax(np.isnan(X[:, 0])))
        X = X[:bad - 1]
    if len(X) < 20000:
        return None
    Xs = X[::2]
    Xs = Xs / np.ceil(Xs[:10000].max() + 1)   # r420: fitting-block scalar
    tr, va, te = Xs[:10000], Xs[10000:13000], Xs[13000:]
    rec = {m: fit_score(tr, va, te, cc, m) for m in TIERS}
    return dict(family=fam, nl=nl, eps=float(eps), c_rms=c_rms, res=rec,
                n=int(len(X)))


import run_alpha, run_topo_fill

CAP = 1200

if __name__ == "__main__":
    run_alpha.N_ROLL = CAP
    run_topo_fill.N_ROLL = CAP
    want = sys.argv[1:] if len(sys.argv) > 1 else [f[0] for f in FAMILIES]
    rows = []
    for fam, nl, kw in FAMILIES:
        if fam not in want:
            continue
        t0 = time.perf_counter()
        r = run(fam, nl, kw)
        if r is None:
            print(f"{fam:10s}: too short / diverged", flush=True)
            continue
        # global NG-RC on the same data
        W = exp.load_repo(7)[0]
        X0 = core.integrate(W, eps=0.0, dt=0.01, nsteps=3000, dt_int=0.005,
                            transient=40.0)
        eps = r["eps"]
        X = core.integrate(W, eps=eps, dt=0.01, nsteps=40000, nl=nl,
                           dt_int=0.005, transient=40.0)
        Xs = X[::2]; Xs = Xs / np.ceil(Xs[:10000].max() + 1)   # r420: fitting-block scalar
        tr, va, te = Xs[:10000], Xs[10000:13000], Xs[13000:]
        g = run_topo_fill.fit_global(tr, va, te, n_roll=CAP, n_st=20)
        g["cap"] = CAP
        r["global"] = g
        r["cap"] = CAP
        rows.append(r)
        base = r["res"]["scng"]["onestep"]
        print(f"{fam:10s} eps={r['eps']:.4f}  " + "  ".join(
            f"{m}: one={r['res'][m]['onestep']:.4f} "
            f"(x{r['res'][m]['onestep']/base:.2f}) VPS={r['res'][m]['vps']:6.1f} "
            f"[{r['res'][m]['q1']:.0f},{r['res'][m]['q3']:.0f}]" for m in TIERS)
              + f"  global={g['vps']:6.1f} [{g['q1']:.0f},{g['q3']:.0f}]  ({time.perf_counter()-t0:.0f}s)", flush=True)
        json.dump(rows, open(f"{_ROOT}/results/families_cap1200_{fam}.json", "w"), indent=1)
    print("done")
