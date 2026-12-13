# -*- coding: utf-8 -*-
"""Item 5: does the reported speed-up depend on BLAS threading?

Runs the SCNG-RC training at N = 20 in subprocesses pinned to 1, 4 and 16
threads and reports the three stages separately.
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
import subprocess
import sys
import time

WORKER = r'''
import json, os, sys, time
import numpy as np
sys.path.insert(0, _ROOT)
from scngrc import core, exp
D, Q0 = 3, 100
LAMS = [10.0 ** e for e in np.arange(-1, -11.01, -0.5)]
W, Xtr, Xte = exp.load_repo(20)
cc = exp.cc_of(W)
t0 = time.perf_counter()
tr = Xtr[:10000]
ds = exp.build_node_design(tr, cc, "scng", D, 3)
t_build = time.perf_counter() - t0
t_gram = t_solve = 0.0
for i in range(20):
    F, ii, jj = ds[i]
    t0 = time.perf_counter()
    G = F[Q0:-1].T @ F[Q0:-1]
    B = F[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
    t_gram += time.perf_counter() - t0
    t0 = time.perf_counter()
    _ = exp.solve_all(G, B, LAMS, mode="eig")
    t_solve += time.perf_counter() - t0
    del F, G, B
print(json.dumps(dict(threads=int(os.environ.get("WB_THREADS", "1")),
                      t_build=t_build, t_gram=t_gram, t_solve=t_solve)))
'''


def main():
    rows = []
    for nt in (1, 4, 16):
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS"):
            env[k] = str(nt)
        env["WB_THREADS"] = str(nt)
        t0 = time.perf_counter()
        out = subprocess.run([sys.executable, "-c", WORKER], env=env,
                             capture_output=True, text=True)
        if out.returncode != 0:
            print("worker failed", out.stderr[-400:], flush=True)
            continue
        d = json.loads(out.stdout.strip().splitlines()[-1])
        d["wall"] = time.perf_counter() - t0
        rows.append(d)
        print(f"threads={nt:2d}  build={d['t_build']*1e3:7.1f}ms  "
              f"gram={d['t_gram']*1e3:8.1f}ms  solve={d['t_solve']*1e3:8.1f}ms  "
              f"total={(d['t_build']+d['t_gram']+d['t_solve'])*1e3:8.1f}ms",
              flush=True)
        json.dump(rows, open(os.path.join(_ROOT, "results", "threads.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
