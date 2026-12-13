# -*- coding: utf-8 -*-
"""E8u : single tuned configuration per baseline, applied IDENTICALLY at both sizes.

Why not the per-size argmax of E8t: choosing a different setting for N=7 and N=10
would be cherry-picking.  Each method gets ONE legitimate tuned setting, scored at
both sizes, and the numbers reported are whatever that setting gives:

  PCMCI    : predictor lags 0..2, all three state components in the partial
             correlation, alpha = 0.05      (stored: lag 0 only, y only, alpha=.01)
  TE       : KSG k=4 on the y components, using the WHOLE training block
             (stored: a 5,000-point subsample of the same block)
  LASSO    : extended penalty grid 10^-1..10^-6, candidate block scored by its L2
             mass                        (stored: grid to 10^-5, L1 mass)

Threads are pinned to one before numpy loads, so the wall-clock columns are
single-threaded exactly like the stored ones.  Writes results/base_best.json.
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
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp
from run_infer import auc
from run_baselines import te_ksg, D, K, Q0, OUT
from run_baselines_sweep import pcmci_v, lasso_v, LAMS_EXT
from run_base_table import operating_point

if __name__ == "__main__":
    res = {}
    for N in (7, 10):
        W, Xtr, _ = exp.load_repo(N)
        m = ~np.eye(N, dtype=bool)
        lab = (W > 0.01)[m]
        res[str(N)] = {}

        t0 = time.perf_counter()
        Sp = pcmci_v(Xtr, N, zthr=1.96, lags=(0, 1, 2), comps=(0, 1, 2))
        tp = time.perf_counter() - t0

        t0 = time.perf_counter()
        St = np.zeros((N, N))
        tr = Xtr[:10000]
        for i in range(N):
            yi = tr[Q0 + 1:, i * D + 1]
            for j in range(N):
                if i == j:
                    continue
                St[i, j] = te_ksg(tr[Q0:-1, j * D + 1], yi, k=4, max_pts=10000, seed=0)
        tt = time.perf_counter() - t0

        t0 = time.perf_counter()
        Sl = lasso_v(Xtr, N, lams=LAMS_EXT, norm="l2")
        tl = time.perf_counter() - t0

        for name, S, tsec in (("pcmci", Sp, tp), ("te", St, tt), ("lasso", Sl, tl)):
            a = float(auc(S[m], lab))
            (tp_, fp_, fn_, cov, thr), n_pos, n_neg = operating_point(S, W)
            res[str(N)][name] = dict(AUC=a, t=tsec, TP=tp_, FP=fp_, FN=fn_,
                                     cov=cov, theta=thr, n_pos=n_pos, n_neg=n_neg,
                                     S=S.tolist())
            print(f"N={N:2d} {name:6s} AUC {a:.4f}  cover {tp_}/{n_pos}={cov:.2f} "
                  f"miss {fn_}  FP {fp_}  theta {thr:+.4f}  t {tsec:.1f}s", flush=True)

        # criterion row for the same printout (unchanged, from infer.json)
        inf = json.load(open(f"{OUT}/infer.json"))
        G = np.array(inf[str(N)]["G_out"], float)
        (tp_, fp_, fn_, cov, thr), n_pos, n_neg = operating_point(G, W)
        print(f"N={N:2d} criterion AUC {inf[str(N)]['AUC_out']:.4f}  cover "
              f"{tp_}/{n_pos}={cov:.2f} miss {fn_}  FP {fp_}  t {inf[str(N)]['cost']:.1f}s",
              flush=True)

        json.dump(res, open(f"{OUT}/base_best.json", "w"), indent=1)

    print("written base_best.json")
