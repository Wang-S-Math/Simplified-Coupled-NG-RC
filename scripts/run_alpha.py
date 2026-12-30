# -*- coding: utf-8 -*-
"""Crossover sweep: how nonlinear must the coupling be before the cheap
feature tier (self-quadratic + linear neighbour) stops being enough?

Coupling:  c_i = eps * sum_j w_ij [ (1-a)(x_j - x_i) + a(x_j^2 - x_i^2) ]
so a = 0 is the manuscript's linear diffusion and a = 1 is fully quadratic.
Four feature tiers are fitted on the same data, same lambda rule, 20 starts.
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

D, K, Q0 = 3, 3, 100
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # r420: 19-point grid
N_ROLL, N_ST = 600, 20
TIERS = ("ing", "self_lin", "scng", "full")


def fit_score(tr, va, te, cc, mask, lam=None):
    ds = exp.build_node_design(tr, cc, mask, D, K)
    bank, iil, jjl, nf = [], [], [], []
    for i in range(len(cc)):
        F, ii, jj = ds[i]
        G = F[Q0:-1].T @ F[Q0:-1]
        B = F[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
        bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii)
        jjl.append(jj)
        nf.append(F.shape[1])
        del F, G, B
    vs = np.arange(200, len(va) - N_ROLL + 200, 200)   # r420: unified validation-start rule
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)   # r420: baseline alignment
    best, bv = None, -1.0
    for l in (LAMS if lam is None else [lam]):
        pv = exp.rollout_multi([b[l] for b in bank], (vs - 1), va, N_ROLL, cc,
                               iil, jjl, D, K, masks=[mask] * len(cc))
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, l
    ts = np.linspace(5, len(te) - N_ROLL - 5, N_ST).astype(int)   # r420: unified test starts
    tt = np.stack([te[s:s + N_ROLL] for s in ts], axis=1)   # r420: baseline alignment
    pt = exp.rollout_multi([b[best] for b in bank], (ts - 1), te, N_ROLL, cc,
                           iil, jjl, D, K, masks=[mask] * len(cc))
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    sd = tt.reshape(-1, tt.shape[-1]).std(0)
    e = np.sqrt(np.mean(((pt - tt) / sd) ** 2, axis=2))
    # one-step (teacher-forced) error on the validation segment
    one = 0.0
    for i in range(len(cc)):
        F, ii, jj = ds[i]
        w = bank[i][best].T          # (F, n_x)
        pr = F[Q0:-1] @ w
        tgt = tr[Q0 + 1:, i * D:(i + 1) * D]
        one += float(np.sqrt(np.mean(((pr - tgt) / tgt.std(0)) ** 2)))
    one /= len(cc)
    return dict(vps=float(v.mean()), med=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), lam=best,
                n2=float(np.median(e[:100])), onestep=one,
                nfeat=float(np.mean(nf)))


def run(alpha_list=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0), eps=0.3, N=7):
    W = exp.load_repo(N)[0]
    cc = exp.cc_of(W)
    rows = []
    for a in alpha_list:
        t0 = time.perf_counter()
        X = core.integrate(W, eps=eps, dt=0.01, nsteps=30000, nl=3, alpha=a,
                           dt_int=0.005, transient=40.0)
        if np.isnan(X).any():
            print(f"alpha={a}: diverged at {int(np.argmax(np.isnan(X[:, 0])))}",
                  flush=True)
            rows.append(dict(alpha=a, diverged=True))
            continue
        Xs = X[::2]
        Xs = Xs / np.ceil(Xs.max() + 1)
        tr, va, te = Xs[:10000], Xs[10000:13000], Xs[13000:]
        rec = {}
        for m in TIERS:
            rec[m] = fit_score(tr, va, te, cc, m)
        r = core.order_param(X) if hasattr(core, "order_param") else None
        rows.append(dict(alpha=a, eps=eps, res=rec, t=time.perf_counter() - t0))
        print(f"alpha={a:4.2f}  " + "  ".join(
            f"{m}: F={rec[m]['nfeat']:5.0f} one={rec[m]['onestep']:.4f} "
            f"VPS={rec[m]['vps']:6.1f}" for m in TIERS), flush=True)
        json.dump(rows, open(f"{_ROOT}/results/alpha_eps{eps:.1f}.json", "w"), indent=1)
    return rows


if __name__ == "__main__":
    import sys
    eps = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
    alphas = [float(a) for a in sys.argv[2:]] or [0.0, 0.25, 0.5, 0.75, 1.0]
    run(alphas, eps=eps)
    print("done")
