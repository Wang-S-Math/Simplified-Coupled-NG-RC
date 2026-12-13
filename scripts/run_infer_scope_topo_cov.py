# -*- coding: utf-8 -*-
"""E8o : coverage columns for the graph-axis rows of the scope table.

E8l scored the three non-random graphs (Barabasi-Albert at two sizes, dense
random) and recorded the edges the row-maximum rule keeps, but not the score
matrix, so the "fraction of true in-edges whose score is positive" column of
the scope table had no value on those rows.  Only the scoring block is rerun
here -- no fitting, no rollout -- on exactly E8l's records (same generator,
same eps, same integration seeds), so the AUC must reproduce E8l and is
printed as a cross-check.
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
from run_infer_scope_topo import record, cc_rho
from run_infer_topo import ba_network, dense_network

OUT = f"{_ROOT}/results"
SEEDS = (0, 1, 2)
RHO = 0.10


def one(W, tag, seed):
    N_ = W.shape[0]
    m = ~np.eye(N_, dtype=bool)
    lab = (W > 0.01) & m
    X = record(W, seed=seed)
    tr, va = X[:S.N_TR], X[S.N_TR:S.N_VA + S.N_TR]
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
    rec = dict(case=tag, seed=seed, auc=a, edges_true=int(lab.sum()),
               cov_zero=float((zero & lab).sum() / lab.sum()),
               n_zero=int(zero.sum()),
               cov_rho=float((rho & lab).sum() / lab.sum()),
               n_rho=int(rho.sum()))
    print(f"{tag:8s} s{seed} AUC={a:.3f}  cov@0={rec['cov_zero']:.2f} "
          f"({rec['n_zero']} edges positive)  cov@rho={rec['cov_rho']:.2f} "
          f"({rec['n_rho']} edges)", flush=True)
    return rec


if __name__ == "__main__":
    rows = []
    for tag, W in (("ba7", ba_network(7)), ("ba10", ba_network(10)),
                   ("dense7", dense_network(7))):
        for sd in SEEDS:
            rows.append(one(W, tag, sd))
    json.dump(rows, open(f"{OUT}/infer_scope_topo_cov.json", "w"), indent=1)
    by = {}
    for r in rows:
        by.setdefault(r["case"], []).append(r)
    print()
    for k, v in by.items():
        print(f"{k:8s} AUC {min(x['auc'] for x in v):.2f}-{max(x['auc'] for x in v):.2f}"
              f"  cov@0 {min(x['cov_zero'] for x in v):.2f}-"
              f"{max(x['cov_zero'] for x in v):.2f}"
              f"  cov@rho {min(x['cov_rho'] for x in v):.2f}-"
              f"{max(x['cov_rho'] for x in v):.2f}")
