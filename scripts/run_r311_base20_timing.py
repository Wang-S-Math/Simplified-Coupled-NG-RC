# -*- coding: utf-8 -*-
"""r311: clean re-timing of the N=20 PCMCI / LASSO-Granger screening.

run_r311_base20.py measured the wall time while 8/12 parallel sweep workers
were running for part of the interval; this script re-runs the same two
calls with nothing else active, to report the clean screening time (and to
confirm the S matrices reproduce bit for bit).
Writes out/r311_base20_timing.json.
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
from run_baselines_sweep import pcmci_v, lasso_v, LAMS_EXT

OUT = os.path.join(_ROOT, "results")

if __name__ == "__main__":
    W, Xtr, _ = exp.load_repo(20)
    m = ~np.eye(20, dtype=bool)
    lab = (W > 0.01)[m]
    old = json.load(open(os.path.join(OUT, "r311_base20.json")))
    res = {}
    t0 = time.perf_counter()
    Sp = pcmci_v(Xtr, 20, zthr=1.96, lags=(0, 1, 2), comps=(0, 1, 2))
    tp = time.perf_counter() - t0
    res["pcmci"] = dict(t=tp, AUC=float(auc(Sp[m], lab)),
                        same_S=bool(np.array_equal(Sp, np.array(old["pcmci"]["S"], float))))
    print("pcmci  t=%.1fs AUC=%.4f same_S=%s" % (tp, res["pcmci"]["AUC"], res["pcmci"]["same_S"]), flush=True)
    json.dump(res, open(os.path.join(OUT, "r311_base20_timing.json"), "w"), indent=1)

    t0 = time.perf_counter()
    Sl = lasso_v(Xtr, 20, lams=LAMS_EXT, norm="l2")
    tl = time.perf_counter() - t0
    res["lasso"] = dict(t=tl, AUC=float(auc(Sl[m], lab)),
                        same_S=bool(np.array_equal(Sl, np.array(old["lasso"]["S"], float))))
    print("lasso  t=%.1fs AUC=%.4f same_S=%s" % (tl, res["lasso"]["AUC"], res["lasso"]["same_S"]), flush=True)
    json.dump(res, open(os.path.join(OUT, "r311_base20_timing.json"), "w"), indent=1)
    print("wrote r311_base20_timing.json")
