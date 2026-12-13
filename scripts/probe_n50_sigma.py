# -*- coding: utf-8 -*-
"""N=50 sigma-scope probe: for the local libraries (the ones whose horizons the
paper quotes at N=50: SCNG-RC 308, ACNG-RC 226, CNG-RC 290), evaluate the SAME
fits under BOTH normalisers of Eq.(13) -- the test-block std (current) and the
train-block std (proposed) -- and report the per-lambda median under each.

The global NG-RC is skipped: it needs the 83 GB dual and its N=50 number is the
interpolation failure (4--5 steps), which the normaliser cannot move.

Usage:  python probe_n50_sigma.py SCNG ACNG CNG
"""
from __future__ import annotations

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
from scngrc import core, exp
from redraw_all import variants, ORDER8, LAMS, Q0, N_START, N_DRAW, CAP

N = 50
N_ROLL = CAP[N]


def probe(cc, kind):
    _, Xtr, Xte, spec = variants(N)
    NN = len(cc)
    s_tr = np.std(Xtr, axis=0)                     # train-block normaliser
    Lg = core.make_lagged(Xtr, 3, 3)
    Gs, Bs, iil, jjl = [], [], [], []
    for i in range(NN):
        idx = [i] if kind == "ing" else [i] + cc[i]
        V = np.concatenate([Lg[:, j * 9:(j + 1) * 9] for j in idx], axis=1)
        Fi = core.design(V, kind, 3, 3, len(idx) - 1)
        ii, jj = core.index_pairs(len(idx) - 1, 3, 3,
                                  "self" if kind == "ing" else kind)
        A = Fi[Q0:-1]
        Gs.append(A.T @ A); Bs.append(A.T @ Xtr[Q0 + 1:, i * 3:(i + 1) * 3])
        iil.append(ii); jjl.append(jj)
        del Fi, A, V
    starts = np.linspace(2 * 3 + 2, len(Xte) - N_ROLL - 2, N_START).astype(int)
    truth = np.stack([Xte[s + 1:s + 1 + N_ROLL] for s in starts], axis=1)
    out = {"test": [], "train": []}
    for lam in LAMS:
        wouts = [core.solve_from_gram(Gs[i], Bs[i], lam) for i in range(NN)]
        pred = exp.rollout_multi(wouts, starts, Xte, N_ROLL, cc, iil, jjl,
                                 3, 3, masks=[kind] * NN)
        vt = exp.vps_multi(pred, truth, 0.5)                     # test std
        vn = exp.vps_multi(pred, truth, 0.5, scale=s_tr)         # train std
        out["test"].append(float(np.median(vt)))
        out["train"].append(float(np.median(vn)))
    return out


KINDS = {"SCNG": dict(cc="true", kind="scng"), "CNG": dict(cc="true", kind="full"),
         "ACNG": dict(allnb=True, kind="scng")}

sel = sys.argv[1:] or ["SCNG", "ACNG", "CNG"]
W, Xtr, Xte = exp.load_repo(N)
cc_true = exp.cc_of(W)
res = {}
for s in sel:
    spec = KINDS[s]
    if spec.get("allnb"):
        cc = [[j for j in range(N) if j != i] for i in range(N)]
    else:
        cc = cc_true
    t0 = time.perf_counter()
    r = probe(cc, spec["kind"])
    res[s] = r
    print(f"{s:5s} test  max={max(r['test']):6.1f} @lam1e{np.log10(LAMS[int(np.argmax(r['test']))]):+.1f}"
          f" | train max={max(r['train']):6.1f} @lam1e{np.log10(LAMS[int(np.argmax(r['train']))]):+.1f}"
          f"  ({time.perf_counter()-t0:.0f}s)", flush=True)
json.dump(res, open(os.path.join(_ROOT, "results", "n50_sigma_probe.json"), "w"), indent=1)
print("wrote results/n50_sigma_probe.json")
