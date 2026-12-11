# -*- coding: utf-8 -*-
"""Same criterion as run_infer.infer(), applied to N=20 (and optionally N=50).

No change to the score, the threshold rule or the protocol; only the network
size is new, so the result can be quoted next to the N=7 and N=10 rows.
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
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_infer as R

if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[1:]] or [20]
    path = f"{R.OUT}/infer_extra.json"
    # merge: N = 20 and 50 were run first, N = 100 later, same file
    out = json.load(open(path)) if os.path.exists(path) else {}
    out = {k: v for k, v in out.items() if int(k) not in Ns}
    for N in Ns:
        t0 = time.perf_counter()
        res = R.infer(N)
        res["wall"] = time.perf_counter() - t0
        out[str(N)] = res
        json.dump(out, open(path, "w"), indent=1)
        print("saved", path, flush=True)
        lab = np.array(res["W"]) > 0.01
        print(f"[N={N}] AUC_out={res['AUC_out']:.3f} AUC_in={res['AUC_in']:.3f} "
              f"rowmax={res['rowmax_rho0.1']} wall={res['wall']:.1f}s", flush=True)
    path = f"{R.OUT}/infer_extra.json"
    json.dump(out, open(path, "w"), indent=1)
    print("saved", path)
