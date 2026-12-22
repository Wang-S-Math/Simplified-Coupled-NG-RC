# -*- coding: utf-8 -*-
"""r299 Exp3: N=20 external inference scores (TE, SINDy), same protocols as
base_best.json (TE) and sindy_infer.json (SINDy) at N=7/10.

  TE    : KSG k=4, y components, whole 10 000-sample training block, seed 0
          (identical loop to run_base_best.py)
  SINDy : quadratic dictionary of the current state of all N nodes, STLSQ with
          the same tau grid, selection on Xtr[10000:12000], edge score =
          L2 norm of the coefficient block touching node j
          (identical functions to run_sindy_infer.py)

Writes out/n20_scores.json.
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

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from scngrc import exp
from run_baselines import te_ksg
import run_sindy_infer as SI

OUT = os.path.join(_ROOT, "results")
D = 3
N_TR, N_VA = 10000, 2000
Q0 = 100


def main():
    N = 20
    W, Xtr, _ = exp.load_repo(N)
    m = ~np.eye(N, dtype=bool)
    lab = (W > 0.01)[m]
    res = {}

    # ---------------- TE
    tr = Xtr[:10000]
    St = np.zeros((N, N))
    t0 = time.perf_counter()
    for i in range(N):
        yi = tr[Q0 + 1:, i * D + 1]
        for j in range(N):
            if i == j:
                continue
            St[i, j] = te_ksg(tr[Q0:-1, j * D + 1], yi, k=4, max_pts=10000, seed=0)
    dt = time.perf_counter() - t0
    pos, neg = St[m][lab], St[m][~lab]
    a = float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :]))
              / (len(pos) * len(neg)))
    res["te"] = dict(AUC=a, t=dt, S=St.tolist())
    print("N=20 TE AUC=%.4f t=%.1fs" % (a, dt), flush=True)
    json.dump(res, open(os.path.join(OUT, "n20_scores.json"), "w"), indent=1)

    # ---------------- SINDy
    tr, va = Xtr[:N_TR], Xtr[N_TR:N_TR + N_VA]
    Dtr = (tr[2:] - tr[:-2]) / (2.0 * SI.DT)
    Dva = (va[2:] - va[:-2]) / (2.0 * SI.DT)
    Th, touch = SI.dictionary(tr[1:-1])
    Thv, _ = SI.dictionary(va[1:-1])
    print("SINDy dict", Th.shape, flush=True)
    S = np.zeros((N, N))
    t0 = time.perf_counter()
    for i in range(N):
        Yd = Dtr[:, i * D:(i + 1) * D]
        Ydv = Dva[:, i * D:(i + 1) * D]
        Xi, tau, mse = SI.stlsq(Th, Yd, Thv, Ydv)
        for j in range(N):
            if j == i:
                continue
            S[i, j] = float(np.linalg.norm(Xi[touch[:, j]]))
        print("  sindy target", i, "t=%.1fs" % (time.perf_counter() - t0), flush=True)
    dt = time.perf_counter() - t0
    pos, neg = S[m][lab], S[m][~lab]
    a = float((np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :]))
              / (len(pos) * len(neg)))
    res["sindy"] = dict(AUC=a, t=dt, S=S.tolist())
    json.dump(res, open(os.path.join(OUT, "n20_scores.json"), "w"), indent=1)
    print("N=20 SINDy AUC=%.4f t=%.1fs" % (a, dt), flush=True)


if __name__ == "__main__":
    main()
