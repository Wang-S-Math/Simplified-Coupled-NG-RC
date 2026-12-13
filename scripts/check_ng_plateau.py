# -*- coding: utf-8 -*-
"""Why is the NG-RC row of the lambda table flat over six decades?

Prints the twenty per-start horizons of NG-RC at several lambda on the plateau
and off it, so that the sentence in the manuscript ("the horizon is set by the
divergence of the closed loop, not by the ridge") can be checked rather than
asserted.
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

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp
from run_ablation_unified import LAMS, N_ROLL, N_ST, N_TR, Q0
from run_oracle import D, K

W, Xtr, Xte = exp.load_repo(7)
tr, va = Xtr[:N_TR], Xtr[N_TR:]
vs = np.arange(200, len(va) - 400, 200)
ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_ST).astype(int)
tt = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)

F, ii, jj = exp.build_global_design(tr, D, K)
G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, :])
rows = {}
for lam in LAMS:
    if np.log10(lam) % 1 != 0:      # decades only
        continue
    w = core.solve_from_gram(G, B, lam)      # (n_x, n_feat), as solve_from_gram returns
    pt = exp.rollout_global_multi(w, ts, Xte, N_ROLL, D, K)
    v = exp.vps_multi(pt, tt, 0.5)
    rows[float(lam)] = v
    print(f"lam={lam:.0e} mean={v.mean():7.1f} med={np.median(v):7.1f} "
          f"min={v.min():4d} max={v.max():4d} n600={int((v >= 600).sum())} "
          f"sd={v.std():6.1f}", flush=True)
json.dump({str(k): [int(x) for x in v] for k, v in rows.items()},
          open(os.path.join(_ROOT, "results", "oracle_ng_perstart.json"), "w"), indent=1)

base = rows[1e-08]
for lam in rows:
    d = rows[lam] - base
    print(f"|VPS(lam={lam:.0e}) - VPS(lam=1e-08)| : changed starts = "
          f"{int((d != 0).sum()):2d}/20, max |diff| = {int(np.abs(d).max()):3d}")
