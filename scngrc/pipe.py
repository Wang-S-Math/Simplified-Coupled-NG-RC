# -*- coding: utf-8 -*-
"""Generic evaluation pipeline shared by all drivers."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scngrc import core, exp

LAMS = [10 ** p for p in np.arange(-1, -10.01, -0.5)]   # r420: unified 19-point grid


def normalize(X, ref=None):
    ref = X if ref is None else ref
    return X / np.ceil(np.max(ref) + 1)


def lag_cols(X, i, cc, d=3, k=3):
    cols = [np.roll(X[:, i * d:(i + 1) * d], s, axis=0) for s in range(k)]
    for j in cc[i]:
        cols += [np.roll(X[:, j * d:(j + 1) * d], s, axis=0) for s in range(k)]
    return np.concatenate(cols, axis=1)


def evaluate(X, cc, mask, d=3, k=3, sub=1, n_tr=12000, n_va=4000, n_roll=400,
             n_starts=20, q0=100, lams=None, masks_all=None, noise=0.0, seed=0,
             return_model=False, n_val=None):
    """Fit / select on validation / report test distribution."""
    lams = lams or LAMS
    rng = np.random.default_rng(seed)
    X = X[::sub]
    if noise > 0:
        X = X + rng.normal(0, noise, X.shape) * X.std(0)
    T = len(X)
    n_tr = min(n_tr, T - n_va - n_roll - 10)
    tr, va, te = X[:n_tr], X[n_tr:n_tr + n_va], X[n_tr + n_va:]
    N = len(cc)
    ds = exp.build_node_design(tr, cc, mask, d, k)
    wouts, iil, jjl = [], [], []
    for i in range(N):
        F, ii, jj = ds[i]
        G, B = exp.gram_bank(F[q0:-1], tr[q0 + 1:, i * d:(i + 1) * d])
        wouts.append(exp.solve_all(G, B, lams, mode="eig"))
        iil.append(ii)
        jjl.append(jj)
    mm = masks_all or [mask] * N
    # r468: validation window matches the test rollout unless explicitly set
    nv = min(n_roll, max(20, len(va) - 2 * k - 5)) if n_val is None else n_val
    vv = np.arange(200, len(va) - nv + 1, 200)   # unified validation starts
    best, bestv = None, -1.0
    for lam in lams:
        wo = [w[lam] for w in wouts]
        pv = exp.rollout_multi(wo, (vv - 1), va, nv, cc, iil, jjl, d, k, masks=mm)
        tv = np.stack([va[s:s + nv] for s in vv], axis=1)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bestv:
            bestv, best = v, lam
    wo = [w[best] for w in wouts]
    ts = np.linspace(5, len(te) - n_roll - 5, n_starts).astype(int)   # r420: unified test starts
    pt = exp.rollout_multi(wo, (ts - 1), te, n_roll, cc, iil, jjl, d, k, masks=mm)
    truth = np.stack([te[s:s + n_roll] for s in ts], axis=1)
    vps = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
    out = dict(lam=best, val=bestv, vps=float(np.mean(vps)),
               vps_med=float(np.median(vps)),
               q1=float(np.percentile(vps, 25)),
               q3=float(np.percentile(vps, 75)),
               vps_list=[float(v) for v in vps],
               nfeat=int(np.mean([w.shape[1] for w in wo])),
               n_tr=n_tr)
    if return_model:
        out["wouts"] = wo
        out["ii"], out["jj"] = iil, jjl
        out["te"] = te
    return out


def one_step_error(X, cc, mask, wo, d=3, k=3, q0=100):
    e = []
    for i in range(len(cc)):
        V = lag_cols(X, i, cc, d, k)
        Fh = core.design(V[q0:-1], mask, d, k, len(cc[i]))
        tgt = X[q0 + 1:, i * d:(i + 1) * d]
        pr = Fh @ wo[i].T
        e.append(np.sqrt(np.mean(((pr - tgt) / tgt.std(0)) ** 2)))
    return float(np.mean(e))
