# -*- coding: utf-8 -*-
"""E11 : attractor-level validation of the closed loop.

The manuscript reports only VPS.  Here the loop is closed for 3000 steps
(60 time units, ~60 Lyapunov times) and we ask whether the surrogate
reproduces the *attractor*: survival, per-component mean/std, marginal
Wasserstein-1, PSD agreement, GP correlation dimension, growth rate.
Training-time measurement noise is scanned because it is the standard cure
for the long-horizon instability of NG-RC-type surrogates.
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
import sys, os, json
import numpy as np
from scipy.stats import wasserstein_distance
from scipy.signal import welch
from scipy.spatial.distance import pdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp

OUT = os.path.join(_ROOT, "results")
os.makedirs(OUT, exist_ok=True)
D, K, Q0, DT = 3, 3, 100, 0.02
T_LONG = 3000
LAMS = [10 ** p for p in np.arange(-1, -10.01, -0.5)]


def fit_local(Xf, cc, lam=None):
    ds = exp.build_node_design(Xf, cc, "scng", D, K)
    out, iil, jjl = [], [], []
    for i in range(len(cc)):
        F, ii, jj = ds[i]
        G, B = exp.gram_bank(F[Q0:-1], Xf[Q0 + 1:, i * D:(i + 1) * D])
        if lam is None:
            out.append(exp.solve_all(G, B, LAMS, mode="eig"))
        else:
            out.append({lam: core.solve_from_gram(G, B, lam)})
        iil.append(ii)
        jjl.append(jj)
    return out, iil, jjl


def pick_lam(bank, va, cc, iil, jjl, n_roll=300, scale=None):
    best, bestv = None, -1
    vv = np.arange(200, len(va) - n_roll + 1, 200)   # r420: unified validation-start rule
    for lam in LAMS:
        wo = [b[lam] for b in bank]
        pv = exp.rollout_multi(wo, (vv - 1), va, n_roll, cc, iil, jjl, D, K)
        tv = np.stack([va[s:s + n_roll] for s in vv], axis=1)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=scale)))
        if v > bestv:
            bestv, best = v, lam
    return best, bestv


def gp_dim(X, seed=0):
    rng = np.random.default_rng(seed)
    n = min(1500, len(X))
    idx = np.sort(rng.choice(len(X), n, replace=False))
    Y = X[idx]
    Y = (Y - Y.mean(0)) / Y.std(0)
    d = pdist(Y, "euclidean")
    d = d[d > 0]
    if len(d) < 100:
        return np.nan
    rs = np.logspace(np.log10(np.percentile(d, 1)), np.log10(np.percentile(d, 40)), 24)
    C = np.array([(d < r).mean() for r in rs])
    ok = (C > 2e-3) & (C < 0.2)
    if ok.sum() < 4:
        return np.nan
    return float(np.polyfit(np.log(rs[ok]), np.log(C[ok]), 1)[0])


def growth(wo, hist, n_steps, cc, iil, jjl, eps0=1e-9):
    """Divergence rate of two nearby closed-loop orbits."""
    rng = np.random.default_rng(3)
    v = rng.normal(0, 1, hist.shape[1])
    h1 = hist.copy()
    h2 = hist.copy()
    h2[0] = hist[0] + eps0 * v
    o1 = core.rollout(wo, h1, n_steps, cc, iil, jjl, D, K)
    o2 = core.rollout(wo, h2, n_steps, cc, iil, jjl, D, K)
    diff = np.linalg.norm(o1 - o2, axis=1)
    ref = o1.std(0).mean()
    # r480: fit only up to the FIRST step at which the separation reaches
    # the threshold (or the series becomes non-finite).  The previous
    # `diff[:good.sum()]` slice equals that prefix only while the distance
    # grows monotonically; whenever a value dipped back below the threshold
    # after exceeding it, good.sum() overshot the first crossing and the
    # fit window included post-threshold points.
    bad = np.flatnonzero((~np.isfinite(diff)) | (diff >= 0.1 * ref))
    end = int(bad[0]) if bad.size else len(diff)
    if end < 30:
        return np.nan
    t = np.arange(1, end + 1) * DT
    return float(np.polyfit(t, np.log(diff[:end]), 1)[0])


def main():
    W, Xtr, Xte = exp.load_repo(7)
    cc = exp.cc_of(W)
    Xfull = np.concatenate([Xtr, Xte], axis=0)   # r420: the whole 19 000-sample record
    rng = np.random.default_rng(3)               # r420: unified noise draw seed
    res = []
    for sig in (0.0, 0.01, 0.05):
        Xall = Xfull + rng.normal(0, 1, Xfull.shape) * Xfull.std(0) * sig   # r420: sd = sigma*std(whole record), added to whole record
        Xf, va = Xall[:10000], Xall[10000:14000]
        bank, iil, jjl = fit_local(Xf, cc)
        lam, val = pick_lam(bank, va, cc, iil, jjl, scale=np.std(Xf, axis=0))
        wo = [b[lam] for b in bank]
        starts = np.linspace(5, len(Xte) - T_LONG - 5, 20).astype(int)   # r420: unified 20 test starts
        pred = exp.rollout_multi(wo, (starts - 1), Xte, T_LONG, cc, iil, jjl, D, K)
        truth = np.stack([Xte[s:s + T_LONG] for s in starts], axis=1)
        ok = np.isfinite(pred).all(axis=(0, 2)) & (np.abs(pred).max(axis=(0, 2)) < 1e3)
        row = dict(sigma=sig, lam=lam, val=val, survival=float(ok.mean()),
                   n_ok=int(ok.sum()))
        if ok.sum() >= 2:
            P, T = pred[:, ok], truth[:, ok]
            sd = T.reshape(-1, 21).std(0)
            row["std_rel_err"] = float(np.mean(np.abs(P.reshape(-1, 21).std(0) - sd) / sd))
            row["mean_shift"] = float(np.mean(np.abs(P.reshape(-1, 21).mean(0)
                                                   - T.reshape(-1, 21).mean(0)) / sd))
            row["wass"] = float(np.mean([[wasserstein_distance(P[:, j, c], T[:, j, c])
                                         for c in range(21)] for j in range(P.shape[1])])
                                / sd.mean())
            P0, T0 = P[:, 0], T[:, 0]
            _, p1 = welch(P0, axis=0, nperseg=256)
            _, p2 = welch(T0, axis=0, nperseg=256)
            lp1, lp2 = np.log10(p1 + 1e-20), np.log10(p2 + 1e-20)
            row["psd_corr"] = float(np.nanmean([np.corrcoef(lp1[:, c], lp2[:, c])[0, 1]
                                               for c in range(21)]))
            row["dim_pred"] = gp_dim(P0)
            row["dim_true"] = gp_dim(T0)
            row["growth"] = growth(wo, np.stack([Xte[1500 - s] for s in range(K)]),
                                   400, cc, iil, jjl)
        res.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in row.items()}), flush=True)
    json.dump(res, open(f"{OUT}/attractor.json", "w"), indent=1)
    print("done")


if __name__ == "__main__":
    main()
