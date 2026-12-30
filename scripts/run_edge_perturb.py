# -*- coding: utf-8 -*-
"""Single-edge deletion and multi-edge addition check under the baseline protocol.

Uses the aligned estimator ``run_zj_table_r274.evaluate_dec8`` (fitting-block
S normalisation, 19-point penalty grid selected by closed-loop validation,
20 test starts, 600-step cap).  Writes results/edge_perturb.json.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import json
import os
import numpy as np
from scngrc import exp
import run_zj_table_r274 as Z

OUT = os.path.join(_ROOT, "results", "edge_perturb.json")


def main():
    W, Xtr, Xte = exp.load_repo(7)
    n = W.shape[0]
    base = Z.evaluate_dec8(W, Xtr, Xte, n)
    edges = [(i, j) for i in range(n) for j in range(n) if W[i, j] > 0.01]
    free = [(i, j) for i in range(n) for j in range(n)
            if j != i and W[i, j] <= 0.01]
    removed = []
    for i, j in edges:
        Wm = W.copy()
        Wm[i, j] = 0.0
        r = Z.evaluate_dec8(Wm, Xtr, Xte, n)
        removed.append(dict(edge=[i, j], vps=float(r["vps"])))
    added = {}
    for k in (1, 2, 5, 10):
        rows = []
        for d in range(10):
            rng = np.random.default_rng(900 + 10 * k + d)
            Wa = W.copy()
            for t in rng.choice(len(free), k, replace=False):
                i, j = free[t]
                Wa[i, j] = 1.0
            r = Z.evaluate_dec8(Wa, Xtr, Xte, n)
            rows.append(float(r["vps"]))
        added[str(k)] = dict(vals=rows, mean=float(np.mean(rows)),
                             min=float(np.min(rows)), max=float(np.max(rows)),
                             rel_change=float(np.mean(rows) / base["vps"] - 1.0))
    out = dict(protocol=Z.PROTOCOL if hasattr(Z, "PROTOCOL") else
               "run_zj_table_r274.evaluate_dec8 (fitting-block S, 20 test starts, cap 600)",
               base=dict(vps=float(base["vps"]), q1=float(base["q1"]),
                         q3=float(base["q3"]), lam=float(base["lam"])),
               removed=removed, added=added)
    json.dump(out, open(OUT, "w"), indent=1)
    print("base", out["base"])
    print("removed", [round(r["vps"], 1) for r in removed])
    for k, v in added.items():
        print("add", k, "mean", round(v["mean"], 1), "range",
              [round(v["min"], 1), round(v["max"], 1)],
              "rel", round(v["rel_change"], 4))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
