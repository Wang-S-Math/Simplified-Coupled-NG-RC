# -*- coding: utf-8 -*-
"""Table-1 (pruning ladder) repeated for the Rössler network.

Same protocol as the Lorenz ladder: 10k train / 4k validation / rest test,
lambda chosen on validation, 20 test starts, mean and IQR reported.
Rollouts are 3000 steps because Rössler is slow: lambda_max ~ 0.1, so 3000
steps at dt=0.01 is only ~3 Lyapunov times -- the horizon is quoted in both.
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
from scngrc import core, exp, pipe

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
EPS = [0.01, 0.03, 0.05]
METHODS = ["global", "full", "local_nn", "scng", "self_lin", "ing"]
N_ROLL = 3000
N_STARTS = 20


def run(eps, net_seed=5):
    W = core.random_digraph(7, 2, seed=net_seed)
    cc = exp.cc_of(W)
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=34000, kind="rossler",
                       dt_int=0.0025, transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
        print(f"  eps={eps}: diverged at {len(X)}", flush=True)
    if len(X) < 20000:
        return None
    X = X / np.ceil(X.max() + 1)
    lam = float(core.lyap_rk4(W, eps=eps, dt=0.02, n_iter=6000, n_trans=1000,
                              kind="rossler")[0])
    tr, va, te = X[:10000], X[10000:14000], X[14000:]
    rec = {}
    for mask in METHODS:
        if mask == "global":
            F, ii, jj = exp.build_global_design(tr, D, K)
            G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, :])
            bank = exp.solve_all(G, B, pipe.LAMS, mode="eig")
            nf = G.shape[0]
            # validation
            nv = min(600, len(va) - 2 * K - 5)
            vv = np.arange(2 * K + 2, len(va) - nv - 2, max(1, (len(va) - nv) // 6))
            best, bestv = None, -1
            for lam_ in pipe.LAMS:
                pv = exp.rollout_global_multi(bank[lam_], vv, va, nv, D, K)
                tv = np.stack([va[s:s + nv] for s in vv], axis=1)
                v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
                if v > bestv:
                    bestv, best = v, lam_
            w = bank[best]
            ts = np.linspace(2 * K + 2, len(te) - N_ROLL - 2, N_STARTS).astype(int)
            pt = exp.rollout_global_multi(w, ts, te, N_ROLL, D, K)
        else:
            ds = exp.build_node_design(tr, cc, mask, D, K)
            bank, iil, jjl = [], [], []
            for i in range(7):
                F, ii, jj = ds[i]
                G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
                bank.append(exp.solve_all(G, B, pipe.LAMS, mode="eig"))
                iil.append(ii)
                jjl.append(jj)
            nf = float(np.mean([b[pipe.LAMS[0]].shape[1] for b in bank]))
            nv = min(600, len(va) - 2 * K - 5)
            vv = np.arange(2 * K + 2, len(va) - nv - 2, max(1, (len(va) - nv) // 6))
            best, bestv = None, -1
            for lam_ in pipe.LAMS:
                wo = [b[lam_] for b in bank]
                pv = exp.rollout_multi(wo, vv, va, nv, cc, iil, jjl, D, K,
                                       masks=[mask] * 7)
                tv = np.stack([va[s:s + nv] for s in vv], axis=1)
                v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
                if v > bestv:
                    bestv, best = v, lam_
            wo = [b[best] for b in bank]
            ts = np.linspace(2 * K + 2, len(te) - N_ROLL - 2, N_STARTS).astype(int)
            pt = exp.rollout_multi(wo, ts, te, N_ROLL, cc, iil, jjl, D, K,
                                   masks=[mask] * 7)
        truth = np.stack([te[s:s + N_ROLL] for s in ts], axis=1)
        v = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
        rec[mask] = dict(mask=mask, nfeat=float(nf), vps=float(np.mean(v)),
                         q1=float(np.percentile(v, 25)),
                         q3=float(np.percentile(v, 75)),
                         lyap=float(np.mean(v) * 0.01 * lam),
                         vals=[float(x) for x in v])
        print(f"  eps={eps:5.3f} {mask:9s} F={nf:7.0f} VPS={rec[mask]['vps']:7.1f} "
              f"({rec[mask]['lyap']:4.1f} Lyap) [{rec[mask]['q1']:.0f},{rec[mask]['q3']:.0f}]",
              flush=True)
    rec["_lmax"] = lam
    return rec


if __name__ == "__main__":
    res = {}
    for eps in EPS:
        print(f"--- eps={eps}", flush=True)
        r = run(eps)
        if r:
            res[str(eps)] = r
        json.dump(res, open(f"{OUT}/rossler_ladder.json", "w"), indent=1)
    # paired comparison over identical starting points
    from scipy.stats import wilcoxon
    for eps, rec in res.items():
        base = np.array(rec["full"]["vals"])
        for m in ("local_nn", "scng", "self_lin", "ing", "global"):
            a = np.array(rec[m]["vals"])
            d = a - base
            p = wilcoxon(a, base).pvalue if len(a) > 5 else np.nan
            print(f"eps={eps} {m:9s} vs full: mean diff {d.mean():+7.1f} "
                  f"({np.mean(d>0)*100:3.0f}% of starts better)  p={p:.3g}", flush=True)
    print("done")
