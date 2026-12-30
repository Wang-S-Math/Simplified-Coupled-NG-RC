# -*- coding: utf-8 -*-
"""Spread of the training-cost measurement at N = 7 (repeat runs, not minima).

The figure reports the minimum over repeats; this separate timing-variability
pass records every repeat -- three runs for feature construction and for Gram
or kernel accumulation, ten for the linear solve -- so that the stage-wise
dispersion quoted in the manuscript (standard deviations over these repeats,
mean +- std) can be recomputed from results/timing_spread7.json.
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
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scngrc import core, exp
import run_ablation_unified as A

Q0, D, K = 100, 3, 3
LAM = 1e-6
REP = 10
N = 7

def times(fn, rep=REP):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter(); out = fn(); t.append(time.perf_counter() - t0)
    return np.array(t), out

def main():
    W, tr, te = exp.load_repo(N)
    tr = tr[:10000]   # r468: baseline 10 000-sample fitting block (was 14 000)
    cc = exp.cc_of(W)
    specs = A.specs(N, cc, 0)
    order = ["NG-RC","ING-RC","T1","SCNG-RC","CNG-RC","ACNG-RC","ZCNG-RC","JCNG-RC","RCNG-RC"]
    res = {}
    for m in order:
      try:
        sp = specs[m]
        if sp["kind"] == "global":
            b = lambda: exp.build_global_design(tr, D, K)
        else:
            b = lambda: exp.build_node_design(tr, sp["cc"], sp["kind"], D, K)
        tb, ds = times(b, 3)
        if sp["kind"] == "global":
            F = ds[0]
            gm = lambda: (F[Q0:-1].T @ F[Q0:-1], F[Q0:-1].T @ tr[Q0+1:, :])
        else:
            def gm():
                Gs, Bs = [], []
                for i in range(N):
                    Fi = ds[i][0]
                    Gs.append(Fi[Q0:-1].T @ Fi[Q0:-1])
                    Bs.append(Fi[Q0:-1].T @ tr[Q0+1:, i*D:(i+1)*D])
                return Gs, Bs
        tg, (Gs, Bs) = times(gm, 3)
        if sp["kind"] == "global":
            sv = lambda: core.solve_from_gram(Gs, Bs, LAM)
        else:
            sv = lambda: [core.solve_from_gram(Gs[i], Bs[i], LAM) for i in range(N)]
        ts_, _ = times(sv, REP)
        res[m] = dict(build=[float(tb.mean()), float(tb.std(ddof=1))],
                      gram=[float(tg.mean()), float(tg.std(ddof=1))],
                      solve=[float(ts_.mean()), float(ts_.std(ddof=1))],
                      n_b=len(tb), n_g=len(tg), n_s=len(ts_))
        print(f"{m:9s} build {1e3*tb.mean():8.1f}+-{1e3*tb.std(ddof=1):5.1f} ms"
              f"  gram {1e3*tg.mean():8.1f}+-{1e3*tg.std(ddof=1):5.1f} ms"
              f"  solve {1e3*ts_.mean():7.2f}+-{1e3*ts_.std(ddof=1):5.2f} ms", flush=True)
        del ds, Gs, Bs
      except Exception as e:
        print(f"{m:9s} skipped: {type(e).__name__}", flush=True)
    json.dump(res, open(os.path.join(_ROOT, "results", "timing_spread7.json"),"w"), indent=1)
    print("done")
if __name__ == "__main__":
    main()
