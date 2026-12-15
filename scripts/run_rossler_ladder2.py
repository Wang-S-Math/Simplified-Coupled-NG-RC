# -*- coding: utf-8 -*-
"""Rössler pruning ladder, corrected protocol.

Two corrections w.r.t. the first attempt:
  (1) lambda is selected on validation rollouts of the SAME length as the
      reported horizon (a 600-step selection vs a 3000-step test silently
      changes the ranking);
  (2) dt = 0.02 so that 3000 steps = 60 time units ~ 6 Lyapunov times,
      comparable to the Lorenz experiments (0.02 x 316 x 1.0 ~ 6.4).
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
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp, pipe

OUT = os.path.join(_ROOT, "results")
D, K, Q0, SUB = 3, 3, 100, 2
N_ROLL = 3000
N_STARTS = 12
LAMS = [10 ** p for p in np.arange(-3, -10.01, -0.5)]
EPS = [0.02, 0.03, 0.05]
METHODS = ["global", "full", "local_nn", "scng", "self_lin", "ing"]


def run(eps, seed=5):
    W = core.random_digraph(7, 2, seed=seed)
    cc = exp.cc_of(W)
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=68000, kind="rossler",
                       dt_int=0.0025, transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::SUB]                       # dt = 0.02
    if len(X) < 12000:
        return None
    X = X / np.ceil(X.max() + 1)
    lam = float(core.lyap_rk4(W, eps=eps, dt=0.02, n_iter=6000, n_trans=1000,
                              kind="rossler")[0])
    tr, va, te = X[:10000], X[10000:14000], X[14000:]
    rec = {"_lmax": lam, "_n_test": len(te)}
    for mask in METHODS:
        if mask == "global":
            F, ii, jj = exp.build_global_design(tr, D, K)
            G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, :])
            bank = exp.solve_all(G, B, LAMS, mode="eig")
            nf = float(G.shape[0])
        else:
            ds = exp.build_node_design(tr, cc, mask, D, K)
            bank, iil, jjl = [], [], []
            for i in range(7):
                Fi, ii, jj = ds[i]
                G, B = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
                bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
                iil.append(ii)
                jjl.append(jj)
            nf = float(np.mean([b[LAMS[0]].shape[1] for b in bank]))
        ts = np.linspace(2 * K + 2, len(te) - N_ROLL - 2, N_STARTS).astype(int)
        vs = np.linspace(2 * K + 2, len(va) - N_ROLL - 2, 3).astype(int)
        truth = np.stack([te[s:s + N_ROLL] for s in ts], axis=1)
        tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
        best, bv = None, -1.0
        for lam_ in LAMS:
            if mask == "global":
                pv = exp.rollout_global_multi(bank[lam_], vs, va, N_ROLL, D, K)
            else:
                pv = exp.rollout_multi([b[lam_] for b in bank], vs, va, N_ROLL,
                                       cc, iil, jjl, D, K, masks=[mask] * 7)
            v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
            if v > bv:
                bv, best = v, lam_
        if mask == "global":
            pt = exp.rollout_global_multi(bank[best], ts, te, N_ROLL, D, K)
        else:
            pt = exp.rollout_multi([b[best] for b in bank], ts, te, N_ROLL,
                                   cc, iil, jjl, D, K, masks=[mask] * 7)
        v = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
        rec[mask] = dict(nfeat=nf, lam=best, val=bv, vps=float(np.mean(v)),
                         q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                         lyap=float(np.mean(v) * 0.02 * lam),
                         vals=[float(x) for x in v])
        print(f"  eps={eps:5.3f} {mask:9s} F={nf:7.0f} lam={best:.0e} "
              f"VPS={rec[mask]['vps']:7.1f} ({rec[mask]['lyap']:4.1f} Lyap) "
              f"[{rec[mask]['q1']:.0f},{rec[mask]['q3']:.0f}]", flush=True)
    return rec


if __name__ == "__main__":
    res = {}
    for eps in EPS:
        print(f"--- eps={eps}", flush=True)
        r = run(eps)
        if r:
            res[str(eps)] = r
        json.dump(res, open(f"{OUT}/rossler_ladder2.json", "w"), indent=1)
    print()
    for eps, rec in res.items():
        base = np.array(rec["full"]["vals"])
        for m in ("local_nn", "scng", "self_lin", "ing", "global"):
            a = np.array(rec[m]["vals"])
            d = a - base
            p = wilcoxon(a, base).pvalue
            print(f"eps={eps} {m:9s} vs full: {d.mean():+7.1f} "
                  f"({np.mean(d > 0) * 100:3.0f}% better) p={p:.3g}")
    print("done")
