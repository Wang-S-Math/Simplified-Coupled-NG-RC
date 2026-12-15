# -*- coding: utf-8 -*-
"""Delay-depth (k) and delay-step (s) scan under the paper's unified protocol.

N = 7 coupled Lorenz, eps = 0.30, dt = 0.02, d = 3, p = 2, SCNG-RC library.
Fit on the first 10 000 samples, select lambda on the remaining 4 000 with a
rollout as long as the reported horizon, report the MEDIAN over the same 20
test starts under the same 600-step cap --- the protocol of TABLE III.
"""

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
import json, sys
import numpy as np
sys.path.insert(0, _ROOT)
from scngrc import core, exp

D, Q0, N = 3, 100, 7
NT, NV, CAP, N_ST = 10000, 4000, 600, 20
LAMS = [10.0 ** e for e in np.arange(-1, -11.01, -0.5)]


def lag(X, k, s):
    T, M = X.shape
    out = np.empty((T, M // D * D * k))
    for j in range(M // D):
        for l in range(k):
            out[:, j * D * k + l * D: j * D * k + (l + 1) * D] = np.roll(
                X[:, j * D:(j + 1) * D], s * l, axis=0)
    return out


def run(k, s, W, tr, te, cc):
    trf, va = tr[:NT], tr[NT:NT + NV]
    Lt, Lv, Le = lag(trf, k, s), lag(va, k, s), lag(te, k, s)
    Vt = core.local_matrix(Lt, cc, D, k)
    bank, iil, jjl, Gs, Bs, nf = [], [], [], [], [], []
    for i in range(N):
        F = core.design(Vt[i], "scng", D, k, len(cc[i]))
        ii, jj = core.index_pairs(len(cc[i]), D, k, "scng")
        G, B = exp.gram_bank(F[Q0:-1], trf[Q0 + 1:, i * D:(i + 1) * D])
        bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii); jjl.append(jj); Gs.append(G); Bs.append(B); nf.append(F.shape[1])
    vs = np.arange(200, len(va) - CAP - 400, 200)
    tv = np.stack([va[z:z + CAP] for z in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        wo = [b[lam] for b in bank]
        pv = exp.rollout_multi(wo, vs, va, CAP, cc, iil, jjl, D, k, masks=["scng"] * N)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(trf, axis=0))))
        if v > bv:
            bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
    ts = np.linspace(5, len(te) - CAP - 5, N_ST).astype(int)
    tt = np.stack([te[z:z + CAP] for z in ts], axis=1)
    pt = exp.rollout_multi(wo, ts, te, CAP, cc, iil, jjl, D, k, masks=["scng"] * N)
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(trf, axis=0))
    return dict(k=k, s=s, lam=best, median=float(np.median(v)),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                mean=float(v.mean()), nmax=int(v.max()), F=float(np.mean(nf)))


if __name__ == "__main__":
    W, tr, te = exp.load_repo(N); cc = exp.cc_of(W)
    out = []
    for k in (1, 2, 3, 4):
        for s in (1, 2, 3):
            r = run(k, s, W, tr, te, cc)
            out.append(r)
            print(f"k={k} s={s}  F={r['F']:5.0f} lam*={r['lam']:.0e}  "
                  f"med={r['median']:6.1f} IQR=[{r['q1']:.0f},{r['q3']:.0f}] "
                  f"mean={r['mean']:6.1f} max={r['nmax']}", flush=True)
            json.dump(out, open(os.path.join(_ROOT, "results", "ks_unified.json"), "w"), indent=1)
    print("done")
