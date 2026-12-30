# -*- coding: utf-8 -*-
"""Cubic (three-body) coupling families: does the *order* of the coupling set
the order of the library?

Two families added to the Table VII scan, both zero-sum so that the
synchronisation manifold remains invariant:

  triplet      c_i = x_i (sum_k w_ik x_k)^2 - x_i^3 d_i^2
               lowest-order monomials x_i x_j^2, x_i x_j x_k  -> cubic, and each
               term contains the target, so it is representable by a cubic
               target-conditioned library but by no quadratic library at all
  nbr_cubic    c_i = (sum_k w_ik x_k)^3 - mean_i(...)
               lowest-order monomials x_j x_k x_l with no target variable ->
               absent from the target-conditioned library at *every* order, so
               only the complete local cubic library can carry it

Each family is fitted with the four quadratic tiers of run_alpha (ing,
self_lin, scng, full) plus the global readout, and, where a quadratic tier
fails, again at degree three with the target-conditioned and the complete local
library (run_p3_unified machinery, same split).  eps is calibrated per family
so that rms(eps*c) = 0.2 rms(f), as in run_families.py.

Split used here (Table VII protocol, not the Table V one): train 10 000,
validation 3 000, test the remainder; 20 test starts, 600-step cap, VPS
threshold 0.5, lambda scanned on validation only.

Usage:  python run_fam_cubic.py triplet
        python run_fam_cubic.py nbr_cubic
        python run_fam_cubic.py control      # cubic tiers on the standard data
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

sys.path.insert(0, _ROOT)
from scngrc import core, exp
from run_alpha import fit_score, TIERS
from run_p3_unified import design, make_idx, rollout, solve_all

D, K, Q0 = 3, 3, 100
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # r420: 19-point grid
N_ROLL, N_ST = 600, 20
# A VPS equal to the cap is a lower bound, not a measurement (the manuscript
# says so explicitly), so entries that sit on the 600-step cap are re-run at a
# higher cap with run_fam_cubic.py --cap=2000 and stored under "<fam>_cap2000".
OUT = os.path.join(_ROOT, "results", "families_cubic.json")
NL = {"lin": 0, "triplet": 6, "nbr_cubic": 8, "nbr3local": 9}


def coupling_unit(X, W, nl, d=D):
    """c at eps = 1 for every row of X (same convention as run_families)."""
    out = np.empty_like(X)
    for t in range(len(X)):
        Xr = X[t].reshape(W.shape[0], 3)
        xi = Xr[:, 0]
        S = xi @ W.T
        if nl == 0:
            c = xi @ W.T - xi * W.sum(1)
        elif nl == 6:
            c = xi * S ** 2 - (xi ** 3) * (W.sum(1) ** 2)
        elif nl == 8:
            q = S ** 3
            c = q - q.mean()
        elif nl == 9:
            c = (xi ** 3) @ W.T - (xi ** 3) * (W.sum(1))
        else:
            raise ValueError(nl)
        y = np.zeros_like(Xr)
        y[:, 1] = c
        out[t] = y.reshape(-1)
    return out


def field_unit(X, W):
    out = np.empty_like(X)
    for t in range(len(X)):
        Xr = X[t].reshape(W.shape[0], 3)
        xi, yi, zi = Xr[:, 0], Xr[:, 1], Xr[:, 2]
        f = np.stack([10.0 * (yi - xi), -yi + 28.0 * xi - xi * zi,
                      xi * yi - (8.0 / 3.0) * zi], axis=-1)
        out[t] = f.reshape(-1)
    return out


def fit_cubic(tr, va, te, cc, deg, mask):
    """Degree-`deg` local library (target-conditioned or complete), scored on
    the same split as fit_score."""
    tr_l, va_l, te_l = (core.local_matrix(core.make_lagged(X, D, K), cc, D, K)
                        for X in (tr, va, te))
    bank, idxs_list, nf = [], [], []
    for i in range(len(cc)):
        Ls = D * K
        L = tr_l[i].shape[1]
        idl = make_idx(L, Ls, deg, mask)
        idxs_list.append(idl)
        F = design(tr_l[i], idl)
        G = F[Q0:-1].T @ F[Q0:-1]
        B = F[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
        bank.append(solve_all(G, B, LAMS))
        nf.append(F.shape[1])
        del F, G, B
    vs = np.arange(200, len(va) - N_ROLL + 200, 200)   # r420: unified validation-start rule
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        pv = rollout([b[lam] for b in bank], (vs - 1), va, N_ROLL, cc, idxs_list)
        # a diverging rollout yields NaN; those penalties are not candidates
        v = float(np.nanmean(np.nan_to_num(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0)), nan=0.0)))
        if v > bv:
            bv, best = v, lam
    ts = np.linspace(5, len(te) - N_ROLL - 5, N_ST).astype(int)   # r420: unified test starts
    tt = np.stack([te[s:s + N_ROLL] for s in ts], axis=1)
    pt = rollout([b[best] for b in bank], (ts - 1), te, N_ROLL, cc, idxs_list)
    v = np.nan_to_num(exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0)), nan=0.0)
    # teacher-forced one-step error on the training segment (as in fit_score):
    # solve_all returns (F, n_x) already, so no transpose here
    one = 0.0
    for i in range(len(cc)):
        F = design(tr_l[i], idxs_list[i])
        w = bank[i][best]
        tgt = tr[Q0 + 1:, i * D:(i + 1) * D]
        one += float(np.sqrt(np.mean(((F[Q0:-1] @ w - tgt) / tgt.std(0)) ** 2)))
        del F
    one /= len(cc)
    return dict(vps=float(v.mean()), med=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), lam=best, onestep=one,
                nfeat=float(np.mean(nf)))


def fit_global(tr, va, te):
    global N_TOTAL
    F, ii, jj = exp.build_global_design(tr, D, K)
    ncol = F.shape[1]                       # N*d*k + #pairs + bias
    G = F[Q0:-1].T @ F[Q0:-1]
    B = F[Q0:-1].T @ tr[Q0 + 1:, :]
    bank = exp.solve_all(G, B, LAMS, mode="eig")
    vs = np.arange(200, len(va) - N_ROLL + 200, 200)   # r420: unified validation-start rule
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
    best, bv = None, -1.0
    for l in LAMS:
        pv = exp.rollout_global_multi(bank[l], (vs - 1), va, N_ROLL, D, K)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, l
    ts = np.linspace(5, len(te) - N_ROLL - 5, N_ST).astype(int)   # r420: unified test starts
    tt = np.stack([te[s:s + N_ROLL] for s in ts], axis=1)
    pt = exp.rollout_global_multi(bank[best], (ts - 1), te, N_ROLL, D, K)
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    sd = tr[Q0 + 1:, :].std(0)
    one = float(np.sqrt(np.mean(((F[Q0:-1] @ bank[best].T - tr[Q0 + 1:, :]) / sd) ** 2)))
    del F, G, B, bank
    return dict(vps=float(v.mean()), med=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), lam=best, onestep=one,
                nfeat=float(ncol))


def split(fam, N=7, nsteps=40000):
    """Integrate the family and return (tr, va, te, cc, W, eps)."""
    W = exp.load_repo(N)[0]
    cc = exp.cc_of(W)
    X0 = core.integrate(W, eps=0.0, dt=0.01, nsteps=3000, dt_int=0.005,
                        transient=40.0)
    c = coupling_unit(X0, W, NL[fam])
    f = field_unit(X0, W)
    eps = 0.2 * np.sqrt(np.mean(f ** 2)) / np.sqrt(np.mean(c ** 2))
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=nsteps, nl=NL[fam],
                       dt_int=0.005, transient=40.0)
    if np.isnan(X).any():
        bad = int(np.argmax(np.isnan(X[:, 0])))
        X = X[:bad - 1]
    if len(X) < 20000:
        raise RuntimeError(f"{fam}: trajectory too short ({len(X)}), diverged")
    Xs = X[::2] / np.ceil(X[::2][:10000].max() + 1)   # r420: fitting-block scalar
    return Xs[:10000], Xs[10000:13000], Xs[13000:], cc, W, float(eps), int(len(Xs))


def control_split(N=7):
    """Standard manuscript data (diffusive, eps = 0.30) on the Table VII split."""
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    X = np.concatenate([Xtr, Xte], axis=0)
    return X[:10000], X[10000:13000], X[13000:], cc, W, 0.30, int(len(X))


if __name__ == "__main__":
    fam = sys.argv[1] if len(sys.argv) > 1 else "triplet"
    # optional second argument: rollout/reporting cap (default 600, the cap of
    # Table VII).  lambda is always selected with the same horizon as the test,
    # so raising the cap re-selects lambda rather than merely extending the roll.
    cap = 600
    for a in sys.argv[2:]:
        if a.startswith("--cap"):
            cap = int(a.split("=")[1])
    N_ROLL = cap                     # module global: fit_cubic reads this
    import run_alpha
    run_alpha.N_ROLL = cap           # fit_score reads this at call time
    key = fam if cap == 600 else f"{fam}_cap{cap}"
    store = json.load(open(OUT)) if os.path.exists(OUT) else {}
    tr, va, te, cc, W, eps, nsamp = (control_split() if fam == "control"
                                     else split(fam))
    rec = {"family": key, "eps": eps, "nsamp": nsamp, "cap": cap, "res": {}}
    print(f"{key}: eps={eps:.4f}  n={nsamp}  cap={cap}", flush=True)
    for m in TIERS:
        t0 = time.perf_counter()
        r = fit_score(tr, va, te, cc, m)
        rec["res"][f"p2_{m}"] = r
        print(f"  p2 {m:9s} F={r['nfeat']:5.0f} lam*={r['lam']:.1e} "
              f"one={r['onestep']:.4e} VPS={r['vps']:6.1f} "
              f"[{r['q1']:.0f},{r['q3']:.0f}] ({time.perf_counter()-t0:.0f}s)",
              flush=True)
        store[key] = rec
        json.dump(store, open(OUT, "w"), indent=1)
    t0 = time.perf_counter()
    r = fit_global(tr, va, te)
    rec["res"]["p2_ng"] = r
    print(f"  p2 {'ng':9s} F={r['nfeat']:5.0f} lam*={r['lam']:.1e} "
          f"one={r['onestep']:.4e} VPS={r['vps']:6.1f} "
          f"[{r['q1']:.0f},{r['q3']:.0f}] ({time.perf_counter()-t0:.0f}s)",
          flush=True)
    store[key] = rec
    json.dump(store, open(OUT, "w"), indent=1)
    for mask in ("scng", "full"):
        t0 = time.perf_counter()
        r = fit_cubic(tr, va, te, cc, 3, mask)
        rec["res"][f"p3_{mask}"] = r
        print(f"  p3 {mask:9s} F={r['nfeat']:5.0f} lam*={r['lam']:.1e} "
              f"one={r['onestep']:.4e} VPS={r['vps']:6.1f} "
              f"[{r['q1']:.0f},{r['q3']:.0f}] ({time.perf_counter()-t0:.0f}s)",
              flush=True)
        store[key] = rec
        json.dump(store, open(OUT, "w"), indent=1)
    store[key] = rec
    json.dump(store, open(OUT, "w"), indent=1)
    print("wrote", OUT)
