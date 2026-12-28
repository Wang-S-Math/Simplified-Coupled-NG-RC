# -*- coding: utf-8 -*-
"""Training cost at delay depth k = 2, N = 20, for global NG-RC and SCNG-RC.

The text claims the training-time factor depends on the delay depth.  That
claim was carried over from an earlier run whose timing we no longer trust, so
it is re-measured here with the protocol of timing.py: own process, otherwise
idle machine, three stages, minimum of repeated calls.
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
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scngrc import core, exp
import redraw_all as R

OUT = os.path.join(_ROOT, "results")
N, D, K, Q0, LAM, REP = 20, 3, 2, 100, 1e-6, 5


def best(fn, rep):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter()
        out = fn()
        t.append(time.perf_counter() - t0)
    return min(t), out


def main():
    W, Xtr, Xte, spec = R.variants(N)
    Xtr = Xtr[:10000]   # r420: the 10 000-sample baseline fitting block
    cc = exp.cc_of(W)
    rec = {"k": K, "threads": os.environ.get("OPENBLAS_NUM_THREADS", "auto")}

    tb, F = best(lambda: exp.build_global_design(Xtr, D, K)[0], 3)
    A, Y = F[Q0:-1], Xtr[Q0 + 1:, :]
    rec["global"] = {"F": F.shape[1], "t_build": tb}
    rec["global"]["t_gram"], (G, B) = best(lambda: (A.T @ A, A.T @ Y), 3)
    del F, A
    rec["global"]["t_solve"], _ = best(lambda: core.solve_from_gram(G, B, LAM), REP)
    del G, B

    tb, ds = best(lambda: exp.build_node_design(Xtr, cc, "scng", D, K), 3)
    rec["scng"] = {"F": float(np.mean([ds[i][0].shape[1] for i in range(N)])),
                   "t_build": tb}

    def gram():
        return [(ds[i][0][Q0:-1].T @ ds[i][0][Q0:-1],
                 ds[i][0][Q0:-1].T @ Xtr[Q0 + 1:, i * D:(i + 1) * D])
                for i in range(N)]

    rec["scng"]["t_gram"], gb = best(gram, 3)
    del ds
    rec["scng"]["t_solve"], _ = best(
        lambda: [core.solve_from_gram(g, b, LAM) for g, b in gb], REP)

    for m in ("global", "scng"):
        r = rec[m]
        r["pass"] = r["t_build"] + r["t_gram"] + r["t_solve"]
    rec["ratio"] = rec["global"]["pass"] / rec["scng"]["pass"]
    json.dump(rec, open(f"{OUT}/timing_k2.json", "w"), indent=1)
    print(f"k=2  global F={rec['global']['F']} pass={rec['global']['pass']:.3f} s   "
          f"scng F={rec['scng']['F']:.0f} pass={rec['scng']['pass']:.3f} s   "
          f"ratio={rec['ratio']:.1f}   threads={rec['threads']}")


if __name__ == "__main__":
    main()
