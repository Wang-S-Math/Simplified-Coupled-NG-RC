# -*- coding: utf-8 -*-
"""r311: PCMCI and LASSO-Granger screening at N=20 (missing two rows of
Table XVIII at N=20; the N=7/10 rows were produced by run_base_best.py).

Protocol identical to run_base_best.py (the unified configuration used in the
table at N=7/10):
  PCMCI    : run_baselines_sweep.pcmci_v(Xtr, N, zthr=1.96, lags=(0,1,2),
             comps=(0,1,2))
  LASSO    : run_baselines_sweep.lasso_v(Xtr, N, lams=LAMS_EXT, norm="l2")
same records (exp.load_repo(20)), same labels, same AUC function.
ROC operating point: run_base_table.operating_point (FPR<=5%).
CI: node bootstrap B=1000 with a fresh default_rng(12345) per score matrix,
exactly as run_r308_ci20.py for the other N=20 cells of Table XVIII.

Threads pinned to one before numpy loads (timing consistency, r130 lesson).
Writes out/r311_base20.json.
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
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from scngrc import exp
from run_infer import auc
from run_base_table import operating_point
from run_baselines_sweep import pcmci_v, lasso_v, LAMS_EXT

OUT = os.path.join(_ROOT, "results")
N = 20
SEED, B = 12345, 1000


def node_ci(S, W, seed=SEED, B=B):
    """Node-resampling percentile CI, fresh RNG per matrix (run_r308_ci20)."""
    rng = np.random.default_rng(seed)
    n = S.shape[0]
    lab = (W > 0.01)
    aucs = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        Sb, Wb = S[np.ix_(idx, idx)], lab[np.ix_(idx, idx)]
        m = idx[:, None] != idx[None, :]
        a = auc(Sb[m], Wb[m])
        if np.isfinite(a):
            aucs.append(a)
    a = np.array(aucs)
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


if __name__ == "__main__":
    W, Xtr, _ = exp.load_repo(N)
    m = ~np.eye(N, dtype=bool)
    lab = (W > 0.01)[m]
    res = {}

    t0 = time.perf_counter()
    Sp = pcmci_v(Xtr, N, zthr=1.96, lags=(0, 1, 2), comps=(0, 1, 2))
    tp = time.perf_counter() - t0
    a = float(auc(Sp[m], lab))
    lo, hi = node_ci(Sp, W)
    (ttp, tfp, tfn, cov, thr), n_pos, n_neg = operating_point(Sp, W)
    res["pcmci"] = dict(AUC=a, CI=[lo, hi], ROC=dict(tp=int(ttp), fp=int(tfp),
                       fn=int(tfn), E=int(n_pos)), t=tp, S=Sp.tolist())
    print(f"N=20 pcmci AUC={a:.3f} CI[{lo:.3f},{hi:.3f}] ROC {ttp}/{n_pos} "
          f"(fp {tfp}) t={tp:.1f}s", flush=True)
    json.dump(res, open(os.path.join(OUT, "r311_base20.json"), "w"), indent=1)

    t0 = time.perf_counter()
    Sl = lasso_v(Xtr, N, lams=LAMS_EXT, norm="l2")
    tl = time.perf_counter() - t0
    a = float(auc(Sl[m], lab))
    lo, hi = node_ci(Sl, W)
    (ttp, tfp, tfn, cov, thr), n_pos, n_neg = operating_point(Sl, W)
    res["lasso"] = dict(AUC=a, CI=[lo, hi], ROC=dict(tp=int(ttp), fp=int(tfp),
                       fn=int(tfn), E=int(n_pos)), t=tl, S=Sl.tolist())
    print(f"N=20 lasso AUC={a:.3f} CI[{lo:.3f},{hi:.3f}] ROC {ttp}/{n_pos} "
          f"(fp {tfp}) t={tl:.1f}s", flush=True)
    json.dump(res, open(os.path.join(OUT, "r311_base20.json"), "w"), indent=1)
    print("wrote r311_base20.json")
