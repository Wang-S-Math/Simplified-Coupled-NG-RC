# -*- coding: utf-8 -*-
"""Item 4 : evidence for the ill-conditioning claim at large in-degree.

The manuscript attributes the instability of CNG-RC at N=50 to
"ill-conditioning / overfitting" without evidence.  We measure the condition
number of the local Gram matrix as a function of the in-degree M, for the
three networks used in the paper, and relate it to the one-step validation
error.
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
from scngrc import core, exp

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
LAM = 1e-8


def analyse(N):
    W, Xtr, _ = exp.load_repo(N)
    cc = exp.cc_of(W)
    tr, va = Xtr[:10000], Xtr[10000:]
    rows = []
    for mask in ("full", "scng"):
        ds = exp.build_node_design(tr, cc, mask, D, K)
        dva = exp.build_node_design(va, cc, mask, D, K)
        for i in range(N):
            F, ii, jj = ds[i]
            G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
            ev = np.linalg.eigvalsh(G)
            rel = ev / ev[-1]
            rank = int((rel > 1e-10).sum())
            kappa = float(1.0 / max(rel[rel > 1e-10].min(), 1e-300))
            kap_lam = float(ev[-1] / (max(ev[0], 0.0) + LAM))
            w = core.solve_from_gram(G, B, LAM)
            Fi = dva[i][0]
            pr = Fi[Q0:-1] @ w.T
            tgt = va[Q0 + 1:, i * D:(i + 1) * D]
            err = float(np.sqrt(np.mean(((pr - tgt) / tgt.std(0)) ** 2)))
            rows.append(dict(N=N, mask=mask, node=i, M=len(cc[i]),
                             F=int(G.shape[0]), kappa=kappa, kappa_lam=kap_lam,
                             rank=rank, rank_frac=rank / G.shape[0],
                             onestep=err))
    return rows


if __name__ == "__main__":
    all_rows = []
    for N in (7, 20, 50):
        rows = analyse(N)
        all_rows += rows
        print(f"=== N={N}")
        for m in ("full", "scng"):
            sub = [r for r in rows if r["mask"] == m]
            print(f"  {m:5s} " + "  ".join(
                f"M={r['M']}:F={r['F']},rank={r['rank']}({r['rank_frac']:.0%}),"
                f"k={r['kappa']:.1e}"
                for r in sorted(sub, key=lambda x: x["M"])))
    json.dump(all_rows, open(f"{OUT}/cond.json", "w"), indent=1)
    print("done")
