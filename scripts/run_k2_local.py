# -*- coding: utf-8 -*-
"""SCNG-RC at N = 20 with k = 2: cost and accuracy at the fair baseline setting."""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import json
import sys
import time

import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp

D, Q0 = 3, 100
LAMS = [10.0 ** e for e in np.arange(-1, -11.01, -0.5)]
N_ROLL, N_ST = 600, 20


def run(N=20, k=2, mask="scng"):
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    t0 = time.perf_counter()
    ds = exp.build_node_design(Xtr, cc, mask, D, k)
    t_build = time.perf_counter() - t0
    bank, iil, jjl, nf = [], [], [], []
    t_gram = t_solve = 0.0
    for i in range(N):
        F, ii, jj = ds[i]
        t0 = time.perf_counter()
        G = F[Q0:-1].T @ F[Q0:-1]
        B = F[Q0:-1].T @ Xtr[Q0 + 1:, i * D:(i + 1) * D]
        t_gram += time.perf_counter() - t0
        t0 = time.perf_counter()
        bk = exp.solve_all(G, B, LAMS, mode="eig")
        t_solve += time.perf_counter() - t0
        bank.append({lam: bk[lam] for lam in LAMS})
        iil.append(ii)
        jjl.append(jj)
        nf.append(F.shape[1])
        del F, G, B, bk
    nva = 4000
    va = Xtr[len(Xtr) - nva:]
    ts = np.linspace(2 * k + 2, len(Xte) - N_ROLL - 3, N_ST).astype(int)
    tt = np.stack([Xte[s + 1:s + 1 + N_ROLL] for s in ts], axis=1)
    vs = np.linspace(2 * k + 2, len(va) - N_ROLL - 3, 5).astype(int)
    tv = np.stack([va[s + 1:s + 1 + N_ROLL] for s in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        pv = exp.rollout_multi([b[lam] for b in bank], vs, va, N_ROLL, cc,
                               iil, jjl, D, k, masks=[mask] * N)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(Xtr, axis=0))))
        if v > bv:
            bv, best = v, lam
    pt = exp.rollout_multi([b[best] for b in bank], ts, Xte, N_ROLL, cc,
                           iil, jjl, D, k, masks=[mask] * N)
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(Xtr, axis=0))
    return dict(N=N, k=k, mask=mask, nfeat=float(np.mean(nf)), lam=best,
                val=float(bv), vps=float(v.mean()),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                t_build=t_build, t_gram=t_gram, t_solve=t_solve)


if __name__ == "__main__":
    r = run(20, 2)
    tot = r["t_build"] + r["t_gram"] + r["t_solve"]
    print(f"{r['mask']} k={r['k']}  F={r['nfeat']:.0f}  lam*={r['lam']:.1e}  "
          f"val={r['val']:6.1f}  TEST={r['vps']:6.1f} "
          f"[{r['q1']:.0f},{r['q3']:.0f}]  build={r['t_build']:.2f}s "
          f"gram={r['t_gram']:.2f}s solve={r['t_solve']:.2f}s total={tot:.2f}s",
          flush=True)
    json.dump(r, open(os.path.join(_ROOT, "results", "k2_local.json"), "w"), indent=1)
