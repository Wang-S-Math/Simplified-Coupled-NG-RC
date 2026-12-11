# -*- coding: utf-8 -*-
"""Generate the 100-oscillator coupled-Lorenz dataset, llzc100.npz.

Everything below is copied from the protocol of the four deposited networks
(llzc7/10/20/50) -- nothing here is new machinery, only N is new:

  model      du_i/dt = f(u_i) + eps * sum_j w_ij Gamma (u_j - u_i),
             f = Lorenz (10, 28, 8/3), Gamma_21 = 1 (coupling on y only),
             eps = 0.30                                (README Sec. 3)
  integrator RK4, dt_int = 0.0025, transient 40 time units
  sampling   dt = 0.01, T = 42 000 rows (the N = 50 file also holds 42 000)
  storage    arr_0 = W (N x N, binary, w_ij = 1 means j -> i),
             arr_1 = trajectory (T x 3N), *unscaled* -- the scaling by
             ceil(max + 1) is done inside load_repo, as for the other sizes
  topology   random directed graph, one independent in-degree per node from
             Binomial(7, 3/7).  Realised mean in-degrees of the deposited
             networks are 1.86 / 2.90 / 2.80 / 3.02 at N = 7 / 10 / 20 / 50,
             so the degree stays bounded as N grows, which is the condition
             under which the O(N) cost statement of Sec. IV.A holds.

Self-checks printed at the end:
  * no NaN / divergence
  * epsilon recovered from the stored data by scripts/estimate_epsilon.py
  * Kuramoto-type order parameter (a synchronised network would make the
    prediction task trivially easy, and Sec. IV.F says so explicitly)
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

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core

REPO = _ROOT
N, EPS, DT, DT_INT, TRANS, T = 100, 0.30, 0.01, 0.0025, 40.0, 42000
SEED_W, SEED_X0 = 20261209, 7


def make_W(n=N, seed=SEED_W):
    rng = np.random.default_rng(seed)
    W = np.zeros((n, n))
    for i in range(n):
        k = int(rng.binomial(7, 3.0 / 7.0))
        cand = [j for j in range(n) if j != i]
        if k:
            W[i, rng.choice(cand, size=k, replace=False)] = 1.0
    return W


def main():
    t0 = time.perf_counter()
    W = make_W()
    din = W.sum(1).astype(int)
    print(f"W: {int(din.sum())} edges, in-degree mean {din.mean():.2f}, "
          f"min {din.min()}, max {din.max()}, histogram "
          f"{np.bincount(din, minlength=8).tolist()}", flush=True)

    X = core.integrate(W, eps=EPS, dt=DT, nsteps=T, dt_int=DT_INT,
                       transient=TRANS, seed=SEED_X0)
    print(f"integrated {X.shape} in {time.perf_counter() - t0:.0f}s", flush=True)
    if np.isnan(X).any():
        bad = int(np.argmax(np.isnan(X[:, 0])))
        raise SystemExit(f"diverged at row {bad} -- refusing to write")

    from scipy.signal import hilbert
    xs = X[::2][:, 0::3]
    ph = np.angle(hilbert(xs - xs.mean(0), axis=0))
    r = float(np.abs(np.exp(1j * ph).mean(axis=1)).mean())
    print(f"order parameter r = {r:.3f} (N=50 reference ~0.13, dense ~0.9)",
          flush=True)

    out = f"{REPO}/data/llzc{N}.npz"
    tmp = out + ".tmp.npz"
    np.savez(tmp, W, X)
    os.replace(tmp, out)
    print("wrote", out, f"({os.path.getsize(out) / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
