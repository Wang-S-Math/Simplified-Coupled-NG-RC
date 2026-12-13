# -*- coding: utf-8 -*-
"""Timing of ACNG-RC at N = 20 and merge into timing_20.json.

ORDER20 in redraw_all.py leaves ACNG-RC out on the premise that at N = 20 the
all-neighbour library coincides with the global one.  It does not: the
target-conditioned mask keeps only the target x neighbour cross terms, so the
per-node design carries 1 + 180 + 45 + 1539 = 1765 features, not 16471.  The
figure of the eight methods needs that bar, so it is measured here with exactly
the protocol of timing.py and merged into the file.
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
Q0, D, K, LAM, REP = 100, 3, 3, 1e-6, 5


def best(fn, rep):
    t = []
    for _ in range(rep):
        t0 = time.perf_counter()
        out = fn()
        t.append(time.perf_counter() - t0)
    return min(t), out


def main():
    N = 20
    W, Xtr, Xte, spec = R.variants(N)
    s = spec["ACNG-RC"]
    cc = s["cc"]
    rec = {"kind": "scng"}
    tb, ds = best(lambda: exp.build_node_design(Xtr, cc, "scng", D, K), 3)
    rec["t_build"] = tb
    rec["F"] = float(np.mean([ds[i][0].shape[1] for i in range(N)]))
    rec["F_max"] = int(max(ds[i][0].shape[1] for i in range(N)))

    def gram():
        return [(ds[i][0][Q0:-1].T @ ds[i][0][Q0:-1],
                 ds[i][0][Q0:-1].T @ Xtr[Q0 + 1:, i * D:(i + 1) * D])
                for i in range(N)]

    rec["t_gram"], gb = best(gram, 3)
    rec["t_solve"], _ = best(
        lambda: [core.solve_from_gram(g, b, LAM) for g, b in gb], REP)
    rec["t_sweep"] = rec["t_build"] + rec["t_gram"] + 19 * rec["t_solve"]

    p = os.path.join(OUT, "timing_20.json")
    d = json.load(open(p))
    d["ACNG-RC"] = rec
    json.dump(d, open(p, "w"), indent=1)
    print(f"ACNG N=20  F={rec['F']:.0f}  build={1e3 * rec['t_build']:.1f} ms  "
          f"gram={1e3 * rec['t_gram']:.1f} ms  solve={1e3 * rec['t_solve']:.1f} ms  "
          f"pass={rec['t_build'] + rec['t_gram'] + rec['t_solve']:.3f} s  "
          f"threads={os.environ.get('OPENBLAS_NUM_THREADS', 'auto')}")


if __name__ == "__main__":
    main()
