# -*- coding: utf-8 -*-
"""Numerical ranks of the Kuramoto tier designs (Sec. IV.D.2).

In the lifted coordinates (sin theta_i, cos theta_i) the circle identity makes
every node's squared sine the bias minus its squared cosine; and at eps = 0.20
one mutually coupled pair (nodes 0 and 4) is phase-locked, so the pair differs
by a fixed rotation and, at a target that takes it as input, the neighbour
quadratic block of T3 reduces to quadratic monomials already in T2.  This
script builds the T2 (SCNG-RC) and T3 (CNG-RC) node designs on the
10 000-sample training block of run_kuramoto.py and reports, for each node, the
feature count F_i and the numerical rank (singular values above 1e-10 of the
largest).  Writes results/kuramoto_ranks.json.
"""
from __future__ import annotations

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
from scngrc import exp
import run_kuramoto as RK


def main():
    W, om = RK.net()
    cc = [list(np.nonzero(W[i])[0]) for i in range(RK.N)]
    th = RK.integrate(W, om, 16000, 20)
    X = RK.embed(th)
    tr = X[:RK.NT]
    out = {}
    for kind, name in (("scng", "T2"), ("full", "T3")):
        ds = exp.build_node_design(tr, cc, kind, RK.D, RK.K)
        F, rank = [], []
        for i in range(RK.N):
            Fi = ds[i][0]
            sv = np.linalg.svd(Fi[RK.Q0:-1], compute_uv=False)
            F.append(int(Fi.shape[1]))
            rank.append(int((sv > sv[0] * 1e-10).sum()))
        out[name] = dict(kind=kind, F=F, rank=rank)
        print(name, "F", F, "rank", rank, flush=True)
    with open(os.path.join(_ROOT, "results", "kuramoto_ranks.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("saved results/kuramoto_ranks.json")


if __name__ == "__main__":
    main()
