# -*- coding: utf-8 -*-
"""Rössler: SCNG vs the aggressive ablation, on prediction and on inference.

Prediction: VPS saturates at the 3000-step cap for several methods, so the
normalised RMSE at fixed horizons is reported as well -- that is the metric
that actually separates the two pruning strategies.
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
D, K, Q0 = 3, 3, 100
SUB = 2                       # dt = 0.02
N_ROLL = 3000
HOR = [200, 500, 1000, 2000]
SETS = ["full", "scng", "self_lin"]
LAMS = [10 ** p for p in np.arange(-3, -10.01, -0.5)]


def case(eps, seed=5, n_starts=12):
    W = core.random_digraph(7, 2, seed=seed)
    cc = exp.cc_of(W)
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=70000, kind="rossler",
                       dt_int=0.0025, transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::SUB]
    X = X / np.ceil(X.max() + 1)
    tr, va, te = X[:10000], X[10000:14000], X[14000:]
    lmax = float(core.lyap_rk4(W, eps=eps, dt=0.02, n_iter=6000, n_trans=1000,
                               kind="rossler")[0])
    res = {}
    for mask in SETS:
        ds = exp.build_node_design(tr, cc, mask, D, K)
        bank, iil, jjl = [], [], []
        for i in range(7):
            Fi, ii, jj = ds[i]
            G = Fi[Q0:-1].T @ Fi[Q0:-1]
            B = Fi[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
            bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
            iil.append(ii)
            jjl.append(jj)
        vs = np.linspace(2 * K + 2, len(va) - N_ROLL - 2, 3).astype(int)
        tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
        best, bv = None, -1
        for lam in LAMS:
            pv = exp.rollout_multi([b[lam] for b in bank], vs, va, N_ROLL, cc,
                                   iil, jjl, D, K, masks=[mask] * 7)
            v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
            if v > bv:
                bv, best = v, lam
        ts = np.linspace(2 * K + 2, len(te) - N_ROLL - 2, n_starts).astype(int)
        pt = exp.rollout_multi([b[best] for b in bank], ts, te, N_ROLL, cc, iil,
                               jjl, D, K, masks=[mask] * 7)
        truth = np.stack([te[s:s + N_ROLL] for s in ts], axis=1)
        v = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
        sd = truth.reshape(-1, 21).std(0)
        err = np.sqrt(np.mean(((pt - truth) / sd) ** 2, axis=2))
        res[mask] = dict(lam=best, vps=float(np.mean(v)),
                         q1=float(np.percentile(v, 25)),
                         q3=float(np.percentile(v, 75)),
                         nfeat=float(np.mean([b[LAMS[0]].shape[1] for b in bank])),
                         err={int(h): float(err[:h].mean()) for h in HOR})
        print(f"eps={eps:4.2f} {mask:9s} F={res[mask]['nfeat']:5.0f} "
              f"VPS={res[mask]['vps']:6.1f} ({res[mask]['vps'] * 0.02 * lmax:4.1f} Lyap) "
              f"[{res[mask]['q1']:.0f},{res[mask]['q3']:.0f}]  "
              f"RMSE t200={res[mask]['err'][200]:.4f} t1000={res[mask]['err'][1000]:.4f}",
              flush=True)
    return dict(lmax=lmax, **res)


if __name__ == "__main__":
    out = {}
    for eps in (0.02, 0.03, 0.05):
        out[str(eps)] = case(eps)
        json.dump(out, open(f"{OUT}/rossler_compare.json", "w"), indent=1)
    print()
    for eps, r in out.items():
        e = lambda m, h: r[m]["err"][h]
        print(f"eps={eps}: RMSE(1000) full={e('full', 1000):.4f} "
              f"scng={e('scng', 1000):.4f} self_lin={e('self_lin', 1000):.4f}  "
              f"self/scng={e('self_lin', 1000) / e('scng', 1000):.2f}")
    print("done")
