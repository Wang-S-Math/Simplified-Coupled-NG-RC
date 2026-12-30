# -*- coding: utf-8 -*-
"""E4/E5 : coupling-strength x sampling-interval sweep for four feature sets.

Theory under test (one-step flow map, dt = one sampling step):
    self-quadratic        ~ O(dt^2)          retained by every set
    self x neighbour      ~ O(eps*dt^2)      dropped by self_lin
    neighbour x neighbour ~ O(eps^2*dt^2)    dropped by scng / local_nn
=> pruning error should grow with eps; the quadratic closure should degrade
as dt grows.  We locate the validity boundary empirically.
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp

OUT = os.path.join(_ROOT, "results")
os.makedirs(OUT, exist_ok=True)
EPS = [0.03, 0.1, 0.3, 0.6, 1.0, 2.0]
SUBS = [(1, 0.01), (2, 0.02), (5, 0.05), (10, 0.10)]
MASKS = ["full", "local_nn", "scng", "self_lin"]
LAMS = [10 ** p for p in np.arange(-1, -10.01, -0.5)]   # r420: unified 19-point grid (matches results/epssweep_cap3000.json)
N = 7
W0 = np.load(f"{_ROOT}/data/llzc7.npz")["arr_0"]
CC = exp.cc_of(W0)
D, K, Q0 = 3, 3, 100
N_ROLL = 3000


def gen(eps, seed=11, nsteps=170000):
    """Raw (unrescaled) trajectory; the scalar C is computed per sampling
    interval from the fitting block of the decimated record (Sec. III.B)."""
    X = core.integrate(W0, eps=eps, dt=0.01, nsteps=nsteps, kind="lorenz",
                       seed=seed, dt_int=0.005, transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    return X


def lag_cols(X, i, d=3, k=3):
    cols = [np.roll(X[:, i * d:(i + 1) * d], s, axis=0) for s in range(k)]
    for j in CC[i]:
        cols += [np.roll(X[:, j * d:(j + 1) * d], s, axis=0) for s in range(k)]
    return np.concatenate(cols, axis=1)


def one_step_error(X, mask, wo):
    e = []
    for i in range(N):
        V = lag_cols(X, i)
        Fh = core.design(V[Q0:-1], mask, D, K, len(CC[i]))
        tgt = X[Q0 + 1:, i * D:(i + 1) * D]
        pr = Fh @ wo[i].T
        e.append(np.sqrt(np.mean(((pr - tgt) / tgt.std(0)) ** 2)))
    return float(np.mean(e))


def config(X, sub, dt, mask):
    Xs = X[::sub]
    T = len(Xs)
    n_tr = min(30000, int(0.55 * T))
    n_va = min(8000, int(0.20 * T))
    # r468: rescale by C = ceil(max over the fitting block + 1), as Sec. III.B
    suo = np.ceil(np.max(Xs[:n_tr]) + 1)
    Xs = Xs / suo
    tr, va, te = Xs[:n_tr], Xs[n_tr:n_tr + n_va], Xs[n_tr + n_va:]
    ds = exp.build_node_design(tr, CC, mask, D, K)
    wouts, iil, jjl = [], [], []
    for i in range(N):
        F, ii, jj = ds[i]
        G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
        wouts.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii)
        jjl.append(jj)
    vv = np.arange(2 * K + 2, len(va) - N_ROLL - 2,
                   max(1, (len(va) - N_ROLL) // 8))
    best, bestv = None, -1.0
    for lam in LAMS:
        wo = [w[lam] for w in wouts]
        pv = exp.rollout_multi(wo, (vv - 1), va, N_ROLL, CC, iil, jjl, D, K,
                               masks=[mask] * N)
        tv = np.stack([va[s:s + N_ROLL] for s in vv], axis=1)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bestv:
            bestv, best = v, lam
    wo = [w[best] for w in wouts]
    ts = np.linspace(2 * K + 2, len(te) - N_ROLL - 2, 20).astype(int)
    pt = exp.rollout_multi(wo, (ts - 1), te, N_ROLL, CC, iil, jjl, D, K,
                           masks=[mask] * N)
    truth = np.stack([te[s:s + N_ROLL] for s in ts], axis=1)
    vps = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
    return dict(dt=dt, mask=mask, lam=best, n_tr=n_tr,
                nfeat=int(np.mean([w.shape[1] for w in wo])),
                vps=float(np.mean(vps)), vps_med=float(np.median(vps)),
                q1=float(np.percentile(vps, 25)), q3=float(np.percentile(vps, 75)),
                one_step=one_step_error(tr, mask, wo),
                val=bestv)


if __name__ == "__main__":
    eps = float(sys.argv[1])
    res = []
    X = gen(eps)
    print(f"--- eps={eps}  T={len(X)}", flush=True)
    for sub, dt in SUBS:
        for mask in MASKS:
            r = config(X, sub, dt, mask)
            r["eps"] = eps
            res.append(r)
            print(f"  dt={dt:.2f} {mask:9s} F={r['nfeat']:4d} "
                  f"1step={r['one_step']:.4f} VPS={r['vps']:6.1f} "
                  f"[{r['q1']:.0f},{r['q3']:.0f}] lam={r['lam']:.0e}", flush=True)
    with open(f"{OUT}/epssweep_cap3000_{eps:.2f}.json", "w") as f:
        json.dump(res, f, indent=1)
    print("done", eps)
