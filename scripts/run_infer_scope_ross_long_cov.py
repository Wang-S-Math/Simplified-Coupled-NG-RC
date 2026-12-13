# -*- coding: utf-8 -*-
"""E8n : coverage detail for the Rossler long record (the row quoted in the table).

E8m produced the uncensored horizon ratio for the Rossler record at
eps = 0.05 (AUC 0.40-0.59, retention 0.86-0.91) but recorded only the AUC and
the two horizons, so the coverage columns of the new scope table had no value
on that row.  Nothing new is integrated here: the record, the scoring block
and lambda are exactly E8m's, so the AUC must reproduce it (printed as a
cross-check).  Reported additionally:

  cov_zero  fraction of true in-edges whose score is positive (the graph a
            threshold at zero would return),
  cov_rho   fraction covered by the row-maximum rule of Eq. (15) at rho = 0.10
            (the graph the paper's rule returns),
  fp_rho    spurious edges that rule admits.

The permissive library of the table has coverage one by construction, which is
the point of the row.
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
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scngrc import core, exp
import run_infer_scope as S

OUT = f"{_ROOT}/results"
SEEDS = (0, 1, 2)
EPS = 0.05
RHO = 0.10


def rossler(seed):
    X = core.integrate(S.W0, eps=EPS, dt=0.01, nsteps=100000, kind="rossler",
                       dt_int=0.0025, transient=40.0, seed=seed)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::2]
    return X / np.ceil(X.max() + 1)


def one(seed):
    W = S.W0
    N_ = W.shape[0]
    m = ~np.eye(N_, dtype=bool)
    lab = (W > 0.01) & m
    X = rossler(seed)
    tr, va = X[:S.N_TR], X[S.N_TR:S.N_TR + S.N_VA]
    G = np.zeros((N_, N_))
    for i in range(N_):
        e0 = S.one_step_err(tr, va, i, [], S.LAM, 3)
        for j in range(N_):
            if i != j:
                G[i, j] = (e0 - S.one_step_err(tr, va, i, [j], S.LAM, 3)) / e0
    a = S.auc(G[m], lab[m])
    zero = (G > 0) & m
    rho = np.zeros_like(m)
    for i in range(N_):
        vals = [j for j in range(N_) if j != i]
        mx = max(G[i, j] for j in vals)
        for j in vals:
            rho[i, j] = G[i, j] >= RHO * mx
    rec = dict(case=f"rossler_eps{EPS}_long", seed=seed, auc=a,
               cov_zero=float((zero & lab).sum() / lab.sum()),
               n_zero=int(zero.sum()),
               cov_rho=float((rho & lab).sum() / lab.sum()),
               n_rho=int(rho.sum()),
               edges_true=int(lab.sum()))
    print(f"s{seed} AUC={a:.3f}  cov@0={rec['cov_zero']:.2f} ({rec['n_zero']} "
          f"edges)  cov@rho0.10={rec['cov_rho']:.2f} ({rec['n_rho']} edges)  "
          f"true={rec['edges_true']}", flush=True)
    return rec


if __name__ == "__main__":
    rows = [one(sd) for sd in SEEDS]
    json.dump(rows, open(f"{OUT}/infer_scope_ross_long_cov.json", "w"), indent=1)
    print("\ncov@0   %.2f-%.2f   cov@rho %.2f-%.2f   AUC %.2f-%.2f" % (
        min(r["cov_zero"] for r in rows), max(r["cov_zero"] for r in rows),
        min(r["cov_rho"] for r in rows), max(r["cov_rho"] for r in rows),
        min(r["auc"] for r in rows), max(r["auc"] for r in rows)))
