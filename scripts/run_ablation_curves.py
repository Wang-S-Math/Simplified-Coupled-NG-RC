# -*- coding: utf-8 -*-
"""Is the VPS threshold hiding the degradation of the aggressive ablation?

VPS is a single crossing time; a model whose one-step error is 1.7x larger can
still cross delta=0.5 at almost the same step.  Here the *error curve* itself is
compared at fixed horizons, for the two regimes where the ablation degrades the
one-step map (nonlinear coupling, and Gamma=I with a coarser sampling).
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
HOR = [20, 50, 100, 200]


def curves(eps, sub, nl=0, gamma=0, nsteps=None, n_tr=8000, n_va=1200,
           n_roll=200, n_starts=12, seed=11):
    nsteps = nsteps or 12000 * sub
    X = core.integrate(W7, eps=eps, dt=0.01, nsteps=nsteps, kind="lorenz", nl=nl,
                       gamma=gamma, dt_int=0.005, transient=40.0, seed=seed)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = (X[::sub])[:12000]
    X = X / np.ceil(X.max() + 1)
    tr, va, te = X[:n_tr], X[n_tr:n_tr + n_va], X[n_tr + n_va:]
    te = te[:n_roll + max(HOR) + 5]
    res = {}
    for mask in SETS:
        r = pipe.evaluate(X, CC7, mask, D, K, n_tr=n_tr, n_va=n_va,
                          n_roll=n_roll, n_starts=n_starts)
        ds = exp.build_node_design(tr, CC7, mask, D, K)
        wouts, iil, jjl = [], [], []
        for i in range(7):
            Fi, ii, jj = ds[i]
            G = Fi[100:-1].T @ Fi[100:-1]
            B = Fi[100:-1].T @ tr[101:, i * D:(i + 1) * D]
            wouts.append(core.solve_from_gram(G, B, r["lam"]))
            iil.append(ii)
            jjl.append(jj)
        ts = np.linspace(3, len(te) - n_roll - 3, n_starts).astype(int)
        pred = exp.rollout_multi(wouts, (ts - 1), te, n_roll, CC7, iil, jjl, D, K,
                                 masks=[mask] * 7)
        truth = np.stack([te[s:s + n_roll] for s in ts], axis=1)
        sd = truth.reshape(-1, 21).std(0)
        err = np.sqrt(np.mean(((pred - truth) / sd) ** 2, axis=2))   # (n, R)
        res[mask] = dict(vps=r["vps"], lam=r["lam"], nfeat=r["nfeat"],
                         err={h: float(err[:h].mean()) for h in HOR})
    return res


def show(tag, res):
    if res is None:
        print(f"{tag}: failed")
        return
    e = lambda m, h: res[m]["err"][h]
    line = f"{tag}\n   VPS  full={res['full']['vps']:5.0f} scng={res['scng']['vps']:5.0f} self_lin={res['self_lin']['vps']:5.0f}"
    for h in HOR:
        line += (f"\n   t={h:3d}  RMSE full={e('full',h):.4f} scng={e('scng',h):.4f} "
                 f"self={e('self_lin',h):.4f}   self/scng={e('self_lin',h)/e('scng',h):.2f}")
    print(line, flush=True)


if __name__ == "__main__":
    out = {}
    for tag, kw in [("quad eps=1.0", dict(eps=1.0, sub=2, nl=1)),
                    ("quad eps=2.0", dict(eps=2.0, sub=2, nl=1)),
                    ("GammaI eps=0.3 dt=0.05", dict(eps=0.3, sub=5, gamma=1)),
                    ("GammaI eps=0.3 dt=0.03", dict(eps=0.3, sub=3, gamma=1)),
                    ("linear eps=0.3 dt=0.02", dict(eps=0.3, sub=2))]:
        r = curves(**kw)
        show(tag, r)
        out[tag] = dict(**kw, **r)
        json.dump(out, open(f"{OUT}/ablation_curves.json", "w"), indent=1)
    print("done")
