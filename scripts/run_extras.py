# -*- coding: utf-8 -*-
"""E6/E7/E9/E10 : Lyapunov spectrum, k-s sensitivity, second oscillator,
nonlinear coupling, observational noise."""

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
from scngrc import core, exp, pipe

OUT = os.path.join(_ROOT, "results")
os.makedirs(OUT, exist_ok=True)
D, K, Q0 = 3, 3, 100
W7 = np.load(f"{_ROOT}/data/llzc7.npz")["arr_0"]
CC7 = exp.cc_of(W7)
LAMS = pipe.LAMS


# ---------------------------------------------------------------- A. Lyapunov
def lyapunov_table():
    eps_list = [0.0, 0.03, 0.1, 0.3, 0.6, 1.0, 2.0]
    rows = []
    for eps in eps_list:
        lam = core.lyap_rk4(W7, eps=eps, dt=0.02, n_iter=12000, n_trans=2000)
        rows.append(dict(eps=eps, lmax=float(lam[0]), l2=float(lam[1]),
                         lmin=float(lam[-1]),
                         spectrum=[float(v) for v in lam]))
        print(f"eps={eps:4.2f} lam_max={lam[0]:.4f}  lam_2={lam[1]:.3f} "
              f"sum={lam.sum():.3f}", flush=True)
    return rows


# ---------------------------------------------------------------- B. k and s
def lag_cols_stride(X, i, cc, d=3, k=3, s=1):
    cols = [np.roll(X[:, i * d:(i + 1) * d], s * lag, axis=0) for lag in range(k)]
    for j in cc[i]:
        cols += [np.roll(X[:, j * d:(j + 1) * d], s * lag, axis=0) for lag in range(k)]
    return np.concatenate(cols, axis=1)


def eval_ks(X, mask, k, s, cc=CC7, d=D, n_tr=12000, n_va=4000, n_roll=400):
    tr, va, te = X[:n_tr], X[n_tr:n_tr + n_va], X[n_tr + n_va:]
    N = len(cc)
    q0 = 100 + k * s           # warm-up must cover the delay window
    wouts, iil, jjl = [], [], []
    for i in range(N):
        V = lag_cols_stride(tr, i, cc, d, k, s)
        if mask == "ing":
            V = V[:, :d * k]
        F = core.design(V, mask, d, k, len(cc[i]) if mask != "ing" else 0)
        ii, jj = core.index_pairs(len(cc[i]) if mask != "ing" else 0, d, k,
                                  "self" if mask == "ing" else mask)
        G, B = exp.gram_bank(F[q0:-1], tr[q0 + 1:, i * d:(i + 1) * d])
        wouts.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii)
        jjl.append(jj)
    vv = np.arange(2 * k * s + 2, len(va) - n_roll - 2, max(1, (len(va) - n_roll) // 8))
    best, bestv = None, -1
    for lam in LAMS:
        wo = [w[lam] for w in wouts]
        pv = exp.rollout_multi(wo, (vv - 1), va, n_roll, cc, iil, jjl, d, k, masks=[mask] * N)
        tv = np.stack([va[s2:s2 + n_roll] for s2 in vv], axis=1)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bestv:
            bestv, best = v, lam
    wo = [w[best] for w in wouts]
    ts = np.linspace(2 * k * s + 2, len(te) - n_roll - 2, 20).astype(int)
    pt = exp.rollout_multi(wo, (ts - 1), te, n_roll, cc, iil, jjl, d, k, masks=[mask] * N)
    truth = np.stack([te[s2:s2 + n_roll] for s2 in ts], axis=1)
    vps = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
    return dict(k=k, s=s, mask=mask, vps=float(np.mean(vps)),
                q1=float(np.percentile(vps, 25)), q3=float(np.percentile(vps, 75)),
                nfeat=int(np.mean([w.shape[1] for w in wo])), lam=best)


def ks_grid():
    X = pipe.normalize(core.integrate(W7, eps=0.3, dt=0.01, nsteps=25000,
                                      dt_int=0.005, transient=40.0))
    rows = []
    for k in (1, 2, 3, 4):
        for s in (1, 2, 3):
            for mask in ("scng", "ing"):
                if (k - 1) * s > 20:
                    continue
                r = eval_ks(X, mask, k, s)
                rows.append(r)
                print(f"k={k} s={s} {mask:5s} F={r['nfeat']:4d} VPS={r['vps']:6.1f}", flush=True)
    # global NG-RC cost at k=1..3 for the full network
    glob = []
    for k in (1, 2, 3):
        L = k * 21
        glob.append(dict(k=k, nfeat=1 + L + L * (L + 1) // 2))
    return rows, glob


# ---------------------------------------------------------------- C/D. systems
def system_case(kind, nl, eps, masks=("full", "scng", "self_lin"), n=7, seed=5):
    W = core.random_digraph(n, 2, seed=seed)
    cc = exp.cc_of(W)
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=25000, kind=kind, nl=nl,
                       dt_int=0.005, transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = pipe.normalize(X)
    rows = []
    for mask in masks:
        r = pipe.evaluate(X, cc, mask, D, K, n_tr=12000, n_va=4000, n_roll=400)
        r.update(dict(system=kind, nl=nl, eps=eps, mask=mask))
        rows.append(r)
        print(f"   {kind} nl={nl} eps={eps:4.2f} {mask:9s} F={r['nfeat']:4d} "
              f"VPS={r['vps']:6.1f} [{r['q1']:.0f},{r['q3']:.0f}]", flush=True)
    return rows


# ---------------------------------------------------------------- E. noise
def noise_case():
    X0 = pipe.normalize(core.integrate(W7, eps=0.3, dt=0.01, nsteps=25000,
                                       dt_int=0.005, transient=40.0))
    rows = []
    for sig in (0.0, 0.01, 0.05, 0.10):
        for mask in ("full", "scng", "self_lin"):
            r = pipe.evaluate(X0, CC7, mask, D, K, n_tr=12000, n_va=4000,
                              n_roll=400, noise=sig, seed=3)
            r.update(dict(noise=sig, mask=mask))
            rows.append(r)
            print(f"noise={sig:.2f} {mask:9s} F={r['nfeat']:4d} VPS={r['vps']:6.1f}", flush=True)
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = {}
    if what in ("all", "lyap"):
        res["lyap"] = lyapunov_table()
        json.dump(res["lyap"], open(f"{OUT}/lyap.json", "w"), indent=1)
    if what in ("all", "ks"):
        rows, glob = ks_grid()
        res["ks"] = rows
        res["global_cost"] = glob
        json.dump(res, open(f"{OUT}/ks.json", "w"), indent=1)
    if what in ("all", "sys"):
        rows = []
        rows += system_case("rossler", 0, 0.3)
        rows += system_case("lorenz", 0, 0.3, masks=("full", "scng", "self_lin"))
        rows += system_case("lorenz", 1, 1.0)      # nonlinear coupling
        res["sys"] = rows
        json.dump(rows, open(f"{OUT}/systems.json", "w"), indent=1)
    if what in ("all", "noise"):
        res["noise"] = noise_case()
        json.dump(res["noise"], open(f"{OUT}/noise.json", "w"), indent=1)
    print("done")
