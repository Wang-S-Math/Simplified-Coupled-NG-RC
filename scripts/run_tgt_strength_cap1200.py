# -*- coding: utf-8 -*-
"""Target-neighbour coupling strength at a 1200-step rollout cap.

Runs the target x neighbour family of ``run_families.py`` at perturbation
fractions 0.1 / 0.2 / 0.4 with ``run_alpha.N_ROLL = 1200``, giving the
three-strength comparison of Table VIII.  Writes
results/tgt_nbr_strength_cap1200.json.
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

import json, sys, time
import numpy as np
sys.path.insert(0, ".")
from scngrc import core, exp
import run_alpha, run_families as RF

CAP = 1200
if __name__ == "__main__":
    run_alpha.N_ROLL = CAP
    rows = []
    for frac in (0.1, 0.2, 0.4):
        t0 = time.perf_counter()
        r = RF.run("tgt_nbr", 4, {}, frac=frac)
        r["frac"] = frac
        r["cap"] = CAP
        rows.append(r)
        print(f"frac={frac} eps={r['eps']:.4f} " + " ".join(
            f"{m}: {r['res'][m]['vps']:.1f} [{r['res'][m]['q1']:.0f},{r['res'][m]['q3']:.0f}]"
            for m in r["res"]) + f" ({time.perf_counter()-t0:.0f}s)", flush=True)
        json.dump(rows, open(_os.path.join(_ROOT, "results", "tgt_nbr_strength_cap1200.json"), "w"), indent=1)
    print("done")
