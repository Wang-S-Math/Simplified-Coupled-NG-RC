"""Screening AUC for the extended seeds in results/scope_scr_ext.json.

The r266 extension (run_scope_screened_ext.py) recorded cov@0 and the three
horizons but left ``auc`` unset, because the table row does not display an
AUC.  The revision text does cite per-seed screening quality (the sparse BA
graph scores every true edge on every record), so the AUC of the same
lambda=1e-4 out-of-sample score matrix is computed here for every extended
row and written back into the ``auc`` field of the same artifact.  No fit or
rollout is repeated: only the gmat loop of run_scope_screened runs again,
which is deterministic for a given seed.
"""
from __future__ import annotations

# --- repository layout -------------------------------------------------------
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import json
import sys

import numpy as np

HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_infer_scope as S
import run_scope_screened as Q
from run_infer_scope_rep import lorenz
from run_infer_scope_topo import record as topo_record
from run_infer_topo import ba_network, dense_network

PATH = f"{_ROOT}/results/scope_scr_ext.json"

MATCHED = {"fam_diffusive": 0, "fam_quad_diffusive": 1, "fam_multiplicative": 4}


def main():
    rows = json.load(open(PATH, encoding="utf-8"))
    eps_cache = {}
    for r in rows:
        if not isinstance(r, dict) or "case" not in r:
            continue
        case, seed = r["case"], r["seed"]
        if case == "baseline_eps0.30":
            X, W, d = lorenz(0.30, seed=seed), S.W0, 3
        elif case in MATCHED:
            nl = MATCHED[case]
            if nl not in eps_cache:
                eps_cache[nl], _ = S.lorenz(matched=0.2, nl=nl)
            X, W, d = lorenz(eps=eps_cache[nl], nl=nl, seed=seed), S.W0, 3
        elif case == "ba7":
            W = ba_network(7)
            X, d = topo_record(W, seed=seed), 3
        elif case == "dense7":
            W = dense_network(7)
            X, d = topo_record(W, seed=seed), 3
        else:
            raise SystemExit(f"unknown case {case}")
        G = Q.gmat(X, W, d)
        m = ~np.eye(W.shape[0], dtype=bool)
        a = S.auc(G[m], (W > 0.01)[m])
        old = r["cov_zero"]
        r["auc"] = float(a)
        # the score matrix is deterministic: coverage must reproduce exactly
        assert abs(Q.cov0(G, W) - old) < 1e-12, (case, seed)
        print(f"{case:22s} s{seed} AUC={a:5.3f} (cov@0 reproduced)", flush=True)
    json.dump(rows, open(PATH, "w", encoding="utf-8"), indent=1)
    print("auc written back to", PATH, flush=True)


if __name__ == "__main__":
    main()
