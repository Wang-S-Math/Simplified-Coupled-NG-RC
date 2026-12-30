# -*- coding: utf-8 -*-
"""Fill the four dashes of Table VIII: the p=3 rows of the two cubic families
were run only for SCNG (T2), CNG (T3) and LCNG (T1); ING (T0) and the global
readout (NG) were never run at degree three.

  p3_ing  target-only library, monomials of degree 1..3 of the 9 lagged
          target variables (9 + 45 + 165 + bias = 220 columns), solved and
          rolled out exactly as the other local tiers.

  p3_ng   the degree-three global readout: all monomials of degree 1..3 of the
          63 lagged network variables (63 + 2016 + 43680 + bias = 45,760
          columns against 9,899 training rows).  The primal Gram matrix
          (45,760^2) is infeasible, so the ridge bank is solved in the dual:
              W = F^T (F F^T + lam I)^{-1} Y,
          which is algebraically identical to (F^T F + lam I)^{-1} F^T Y for
          lam > 0; the Gram is 9,899^2 and is eigendecomposed once for the
          whole lambda grid.

Protocol is the cap2000 one already used for the p=3 rows of the table: same
split (train 10 000, validation 3 000, test remainder, Q0 = 100 burn-in),
same lambda grid, lambda chosen on four validation starts at the reporting
cap, VPS over twenty test starts, threshold 0.5, one-step error on the
training segment.  Results are merged into results/families_cubic.json under
"<fam>_cap2000" as res["p3_ing"] and res["p3_ng"].

Usage:  python run_fam_cubic_p3extra.py            # both families
        python run_fam_cubic_p3extra.py triplet    # one family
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
import gc
import json
import os
import sys
import time
from itertools import combinations_with_replacement

import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp
from run_fam_cubic import split
from run_p3_unified import LAMS, Q0

D, K = 3, 3
N_ST = 20
OUT = os.path.join(_ROOT, "results", "families_cubic.json")


# ------------------------------------------------------------ p3 ING
def ing_design(V):
    """V: (T, 9) lagged target-only -> (T, 220) design."""
    Ls = V.shape[1]
    i2, j2 = np.triu_indices(Ls, 0)
    tri = np.array(list(combinations_with_replacement(range(Ls), 3)))
    F = np.empty((V.shape[0], Ls + len(i2) + len(tri) + 1))
    F[:, :Ls] = V
    c = Ls
    F[:, c:c + len(i2)] = V[:, i2] * V[:, j2]
    c += len(i2)
    for a in range(0, len(tri), 4096):
        b = min(a + 4096, len(tri))
        F[:, c + a:c + b] = V[:, tri[a:b, 0]] * V[:, tri[a:b, 1]] * V[:, tri[a:b, 2]]
    F[:, -1] = 1.0
    return F


def rollout_ing(bank, lam, starts, hist_src, n_steps, N, cap=1e4):
    Ls = D * K
    i2, j2 = np.triu_indices(Ls, 0)
    tri = np.array(list(combinations_with_replacement(range(Ls), 3)))
    R = len(starts)
    H = np.stack([hist_src[starts - s] for s in range(K)], axis=1)   # (R,k,N*d)
    out = np.empty((n_steps, R, N * D))
    w = {i: bank[i][lam] for i in range(N)}
    for t in range(n_steps):
        Ht = H.reshape(R, K, N, D)
        nxt = np.empty((R, N * D))
        for i in range(N):
            V = Ht[:, :, i, :].reshape(R, Ls)
            F = ing_design(V)
            nxt[:, i * D:(i + 1) * D] = F @ w[i].T
        bad = (~np.isfinite(nxt)).any(1) | (np.abs(nxt) > cap).any(1)
        nxt[bad] = cap
        out[t] = nxt
        H[:, 1:] = H[:, :-1]
        H[:, 0] = nxt
    return out


def fit_ing_cubic(tr, va, te, N, cap):
    lgs = [core.make_lagged(X, D, K) for X in (tr, va, te)]
    tr_l, va_l, te_l = lgs
    nf = None
    bank = []
    for i in range(N):
        V = tr_l[:, i * D * K:(i + 1) * D * K]
        F = ing_design(V)
        nf = F.shape[1]
        G = F[Q0:-1].T @ F[Q0:-1]
        B = F[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
        bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
        del F, G, B
    vs = np.arange(200, len(va) - cap + 1, 200)   # r420: unified validation-start rule
    tv = np.stack([va[s:s + cap] for s in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        pv = rollout_ing(bank, lam, (vs - 1), va, cap, N)
        v = float(np.nanmean(np.nan_to_num(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0)), nan=0.0)))
        if v > bv:
            bv, best = v, lam
    ts = np.linspace(5, len(te) - cap - 5, N_ST).astype(int)   # r420: unified test starts
    tt = np.stack([te[s:s + cap] for s in ts], axis=1)
    pt = rollout_ing(bank, best, (ts - 1), te, cap, N)
    v = np.nan_to_num(exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0)), nan=0.0)
    one = 0.0
    for i in range(N):
        F = ing_design(tr_l[:, i * D * K:(i + 1) * D * K])
        tgt = tr[Q0 + 1:, i * D:(i + 1) * D]
        one += float(np.sqrt(np.mean(((F[Q0:-1] @ bank[i][best].T - tgt) / tgt.std(0)) ** 2)))
        del F
    one /= N
    return dict(vps=float(v.mean()), med=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), lam=best, onestep=one,
                nfeat=float(nf))


# ------------------------------------------------------------ p3 global (dual)
def global_cubic_design(X):
    Lg = np.concatenate([np.roll(X, s, axis=0) for s in range(K)], axis=1)
    L = Lg.shape[1]
    i2, j2 = np.triu_indices(L, 0)
    tri = np.array(list(combinations_with_replacement(range(L), 3)), dtype=np.int64)
    P = L + len(i2) + len(tri) + 1
    F = np.empty((X.shape[0], P))
    F[:, :L] = Lg
    c = L
    for a in range(0, len(i2), 32):
        b = min(a + 32, len(i2))
        F[:, c + a:c + b] = Lg[:, i2[a:b]] * Lg[:, j2[a:b]]
    c += len(i2)
    for a in range(0, len(tri), 8192):
        b = min(a + 8192, len(tri))
        F[:, c + a:c + b] = (Lg[:, tri[a:b, 0]] * Lg[:, tri[a:b, 1]]
                             * Lg[:, tri[a:b, 2]])
    F[:, -1] = 1.0
    return F


def rollout_global_cubic(w, starts, hist_src, n_steps, cap=1e4):
    R = len(starts)
    N = hist_src.shape[1] // D
    L = K * N * D
    i2, j2 = np.triu_indices(L, 0)
    tri = np.array(list(combinations_with_replacement(range(L), 3)), dtype=np.int64)
    P = L + len(i2) + len(tri) + 1
    H = np.stack([hist_src[starts - s] for s in range(K)], axis=1)
    out = np.empty((n_steps, R, N * D))
    F = np.empty((R, P))
    c = L + len(i2)
    for t in range(n_steps):
        V = H.reshape(R, L)
        F[:, :L] = V
        F[:, L:c] = V[:, i2] * V[:, j2]
        for a in range(0, len(tri), 8192):
            b = min(a + 8192, len(tri))
            F[:, c + a:c + b] = (V[:, tri[a:b, 0]] * V[:, tri[a:b, 1]]
                                 * V[:, tri[a:b, 2]])
        F[:, -1] = 1.0
        nxt = F @ w.T
        bad = (~np.isfinite(nxt)).any(1) | (np.abs(nxt) > cap).any(1)
        nxt[bad] = cap
        out[t] = nxt
        H[:, 1:] = H[:, :-1]
        H[:, 0] = nxt
    return out


def fit_global_cubic(tr, va, te, cap):
    F = global_cubic_design(tr)
    ncol = F.shape[1]
    Fs = F[Q0:-1]                                  # (n, 45760)
    Y = tr[Q0 + 1:, :]                             # (n, 21)
    n = Fs.shape[0]
    t0 = time.perf_counter()
    Kd = Fs @ Fs.T                                 # (n, n) dual Gram
    Kd = 0.5 * (Kd + Kd.T)
    vals, U = np.linalg.eigh(Kd)                   # once for the whole grid
    print(f"    dual gram+eigh {time.perf_counter()-t0:.0f}s (n={n}, p={ncol})",
          flush=True)
    A = U.T @ Y                                    # (n, 21)
    bank = {}
    for lam in LAMS:
        alpha = U @ (A / (vals + lam)[:, None])    # (n, 21)
        bank[lam] = alpha.T @ Fs                   # (21, p), as fit_global stores
    del Fs, Kd, U, vals, A
    gc.collect()
    vs = np.arange(200, len(va) - cap + 1, 200)   # r420: unified validation-start rule
    tv = np.stack([va[s:s + cap] for s in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        pv = rollout_global_cubic(bank[lam], (vs - 1), va, cap)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, lam
        print(f"    lam={lam:.0e} val VPS={v:7.1f}", flush=True)
    ts = np.linspace(5, len(te) - cap - 5, N_ST).astype(int)   # r420: unified test starts
    tt = np.stack([te[s:s + cap] for s in ts], axis=1)
    pt = rollout_global_cubic(bank[best], (ts - 1), te, cap)
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    sd = tr[Q0 + 1:, :].std(0)
    one = float(np.sqrt(np.mean(((F[Q0:-1] @ bank[best].T - Y) / sd) ** 2)))
    del F, bank
    gc.collect()
    return dict(vps=float(v.mean()), med=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), lam=best, onestep=one,
                nfeat=float(ncol))


# ------------------------------------------------------------ driver
if __name__ == "__main__":
    fams = sys.argv[1:] or ["triplet", "nbr3local"]
    CAP = 2000
    store = json.load(open(OUT))
    for fam in fams:
        key = f"{fam}_cap{CAP}"
        rec = store[key]
        tr, va, te, cc, W, eps, nsamp = split(fam)
        assert abs(eps - rec["eps"]) < 1e-9 and nsamp == rec["nsamp"], \
            f"{fam}: data does not reproduce the stored record"
        N = len(cc)
        print(f"== {key}: eps={eps:.5f} nsamp={nsamp}", flush=True)
        if "p3_ing" not in rec["res"]:
            t0 = time.perf_counter()
            r = fit_ing_cubic(tr, va, te, N, CAP)
            rec["res"]["p3_ing"] = r
            print(f"  p3 ing       F={r['nfeat']:5.0f} lam*={r['lam']:.1e} "
                  f"one={r['onestep']:.4e} VPS={r['vps']:6.1f} "
                  f"[{r['q1']:.0f},{r['q3']:.0f}] ({time.perf_counter()-t0:.0f}s)",
                  flush=True)
            store[key] = rec
            json.dump(store, open(OUT, "w"), indent=1)
        if "p3_ng" not in rec["res"]:
            t0 = time.perf_counter()
            r = fit_global_cubic(tr, va, te, CAP)
            rec["res"]["p3_ng"] = r
            print(f"  p3 ng        F={r['nfeat']:5.0f} lam*={r['lam']:.1e} "
                  f"one={r['onestep']:.4e} VPS={r['vps']:6.1f} "
                  f"[{r['q1']:.0f},{r['q3']:.0f}] ({time.perf_counter()-t0:.0f}s)",
                  flush=True)
            store[key] = rec
            json.dump(store, open(OUT, "w"), indent=1)
        print("merged into", OUT, flush=True)
