# -*- coding: utf-8 -*-
"""Teacher-forced one-step NRMSE for the six Rossler libraries at eps=0.02.

Uses exactly the trajectory, the split and the per-method ridge penalties of
run_rossler_ladder2.py, so the numbers can be quoted alongside TABLE V.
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
import sys, json
import numpy as np
sys.path.insert(0, _ROOT)
from scngrc import core, exp

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
EPS, SUB, NSTEPS = 0.02, 2, 68000
METHODS = ["global", "full", "local_nn", "scng", "self_lin", "ing"]

W = core.random_digraph(7, 2, seed=5)
cc = exp.cc_of(W)
X = core.integrate(W, eps=EPS, dt=0.01, nsteps=NSTEPS,
                   kind="rossler", dt_int=0.0025, transient=40.0)
if np.isnan(X).any():
    X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
X = X[::SUB]
X = X / np.ceil(X.max() + 1)
tr, te = X[:10000], X[14000:]

rec = json.load(open(f"{OUT}/rossler_ladder2.json"))["0.02"]
res = {}
for mask in METHODS:
    lam = rec[mask]["lam"]
    if mask == "global":
        Ftr, _, _ = exp.build_global_design(tr, D, K)
        A, Y = Ftr[Q0:-1], tr[Q0 + 1:, :]
        w = core.solve_from_gram(A.T @ A, A.T @ Y, lam)
        Fte, _, _ = exp.build_global_design(te, D, K)
        pr, tgt = Fte[Q0:-1] @ w.T, te[Q0 + 1:, :]
        e1 = float(np.sqrt(np.mean(((pr - tgt) / tgt.std(0)) ** 2)))
    else:
        dtr = exp.build_node_design(tr, cc, mask, D, K)
        dte = exp.build_node_design(te, cc, mask, D, K)
        errs = []
        for i in range(7):
            Fi, _, _ = dtr[i]
            A, Y = Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D]
            w = core.solve_from_gram(A.T @ A, A.T @ Y, lam)
            Fi2, _, _ = dte[i]
            pr, tgt = Fi2[Q0:-1] @ w.T, te[Q0 + 1:, i * D:(i + 1) * D]
            errs.append(np.sqrt(np.mean(((pr - tgt) / tgt.std(0)) ** 2)))
        e1 = float(np.mean(errs))
    res[mask] = e1
    print(f"{mask:9s} lam={lam:.1e}  E1(test)={e1:.6g}", flush=True)
json.dump(res, open(f"{OUT}/rossler_onestep.json", "w"), indent=1)
print("ratio CNG/SCNG =", res["full"] / res["scng"])
print("done")
