# -*- coding: utf-8 -*-
"""Item 1: can this network be driven into (partial) synchronisation at all?

Two fixes relative to the first attempt:
  * the order parameter is averaged over NODES first and only then over time
    (averaging over time first gives ~0 even for identical oscillators);
  * the transverse exponent is measured after projecting the perturbation
    onto the complement of the sync manifold (the three diagonal directions),
    otherwise the parallel mode dominates and every state looks unstable.

Schemes: Gamma_21 (the manuscript), Gamma = I, symmetric normalised Laplacian.
"""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import json
import sys

import numpy as np
from scipy.signal import hilbert

sys.path.insert(0, _ROOT)
from scngrc import core, exp


def order_parameter(X, d=3):
    """r(t) = |<exp(i phi)>_nodes|, then <r>_time."""
    x = X[:, 0::d]
    ph = np.angle(hilbert(x - x.mean(0), axis=0))       # (T, N)
    r = np.abs(np.exp(1j * ph).mean(axis=1))            # average over nodes
    return float(r.mean())


def sync_error(X, d=3):
    x = X[:, 0::d]
    num = np.linalg.norm(x - x.mean(1, keepdims=True), axis=1).mean()
    den = np.linalg.norm(x, axis=1).mean()
    return float(num / den)


def _transverse(dv, d=3):
    """Remove the components along the three diagonal directions."""
    out = dv.reshape(-1, d).copy()
    out -= out.mean(0, keepdims=True)
    return out.reshape(-1)


def transverse_rate(W, eps, gamma=0, alpha=0.0, dt=0.01, T=100.0, seed=0,
                    renorm=1.0):
    rng = np.random.default_rng(seed)
    N = W.shape[0]
    x = rng.uniform(-2, 2, 3 * N) + np.repeat([0.0, 0.0, 15.0], N)
    for _ in range(4000):
        x = core.rk4(x, W, eps, dt, "lorenz", 0, gamma, alpha)
    dv = _transverse(rng.normal(size=3 * N))
    dv = dv / np.linalg.norm(dv) * 1e-8
    y = x + dv
    n_sub = int(round(renorm / dt))
    acc = 0.0
    for _ in range(int(round(T / renorm))):
        for _ in range(n_sub):
            x = core.rk4(x, W, eps, dt, "lorenz", 0, gamma, alpha)
            y = core.rk4(y, W, eps, dt, "lorenz", 0, gamma, alpha)
        dv = _transverse(y - x)
        nrm = np.linalg.norm(dv)
        if not np.isfinite(nrm) or nrm < 1e-14:
            return np.nan
        acc += np.log(nrm / 1e-8)
        y = x + dv / nrm * 1e-8
    return float(acc / T)


def scheme(W0, kind):
    if kind == "gamma21":
        return W0, dict(gamma=0)
    if kind == "gammaI":
        return W0, dict(gamma=1)
    if kind == "laplacian":
        d = W0.sum(1)
        d[d == 0] = 1.0
        return W0 / np.sqrt(np.outer(d, d)), dict(gamma=1)
    raise ValueError(kind)


def run(kind, eps_list, N=7):
    W0 = exp.load_repo(N)[0]
    rows = []
    for eps in eps_list:
        W, kw = scheme(W0, kind)
        X = core.integrate(W, eps=eps, dt=0.01, nsteps=12000, dt_int=0.005,
                           transient=40.0, **kw)
        if np.isnan(X).any() or np.abs(X).max() > 1e4:
            print(f"{kind:9s} eps={eps:5.2f}: diverged", flush=True)
            rows.append(dict(kind=kind, eps=eps, diverged=True))
            continue
        r = order_parameter(X)
        s = sync_error(X)
        lam = transverse_rate(W, eps, **kw)
        rows.append(dict(kind=kind, eps=eps, r=r, sync=s, lam_t=lam))
        print(f"{kind:9s} eps={eps:5.2f}  r={r:.3f}  sync_err={s:.4f}  "
              f"lambda_perp={lam:+.3f}", flush=True)
        json.dump(rows, open(os.path.join(_ROOT, "results", "ps.json"), "w"), indent=1)
    return rows


if __name__ == "__main__":
    out = []
    out += run("gamma21", (0.3, 1.0, 3.0, 8.0))
    out += run("gammaI", (0.5, 1.0, 2.0, 4.0, 8.0))
    out += run("laplacian", (0.5, 1.0, 2.0, 4.0))
    print("done")
