# -*- coding: utf-8 -*-
"""Kuramoto network at N = 7: the nine libraries of Table XI, mean track.

One session computes all nine rows (five ladder entries plus the four graph
perturbations of cc_sets with seed 42, the same graphs as the deposited rows).
Protocol (the published convention): the fitting-block scale S_fit = np.std(tr)
is passed to vps_multi both when lambda is selected on the validation block and
when the horizon is reported on the test block, so no test-block statistic enters
selection.  Each row stores the per-start values, mean, median and IQR.
BLAS threads are pinned to one before numpy loads.
Writes results/kuramoto_mean.json -- the only record behind the Kuramoto half of
Table XI; the other Kuramoto drivers are auxiliary (see their headers).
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
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scngrc import core, exp

N, D, K, Q0 = 7, 2, 3, 100
EPS, OMEGA0, OMEGA_SD = 0.20, 1.0, 0.80
NT, NV, NST, CAP = 10000, 4000, 20, 600
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # r420: 19-point grid
DT_INT = 1e-3
OUT = os.path.join(_ROOT, "results", "kuramoto_mean.json")


def net():
    rng = np.random.default_rng(7)
    W = np.zeros((N, N))
    for i in range(N):
        for j in rng.choice([k for k in range(N) if k != i], 2, replace=False):
            W[i, j] = 1.0
    return W, OMEGA0 + rng.normal(0.0, OMEGA_SD, N)


def integrate(W, om, n_store, every, burn=2000):
    """Same integrator as run_kuramoto_trainscale.integrate (RNG seed 11)."""
    rng = np.random.default_rng(11)
    x = rng.uniform(0, 2 * np.pi, N)
    def rhs(y):
        d = y[None, :] - y[:, None]
        return om + EPS * (W * np.sin(d)).sum(1)
    def step(y):
        k1 = rhs(y); k2 = rhs(y + .5 * DT_INT * k1)
        k3 = rhs(y + .5 * DT_INT * k2); k4 = rhs(y + DT_INT * k3)
        return y + DT_INT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    for _ in range(burn):
        x = step(x)
    th = np.empty((n_store, N))
    for t in range(n_store):
        for _ in range(every):
            x = step(x)
        th[t] = x
    return th


def embed(th):
    out = np.empty((th.shape[0], 2 * N))
    out[:, 0::2] = np.sin(th)
    out[:, 1::2] = np.cos(th)
    return out


def cc_sets(cc, seed=42):
    """Same perturbation sets as run_kuramoto_final_r198.cc_sets (seed 42)."""
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(N) for j in cc[i]]
    free = [(i, j) for i in range(N) for j in range(N)
            if j != i and j not in cc[i]]
    out = {"acng": [[j for j in range(N) if j != i] for i in range(N)]}
    c = [list(x) for x in cc]
    for k in rng.choice(len(free), min(2, len(free)), replace=False):
        c[free[k][0]].append(free[k][1])
    out["z"] = c
    c = [list(x) for x in cc]
    for k in rng.choice(len(edges), min(2, len(edges)), replace=False):
        c[edges[k][0]].remove(edges[k][1])
    out["j"] = c
    c = [[] for _ in range(N)]
    for k in rng.choice(len(free), min(len(edges), len(free)), replace=False):
        c[free[k][0]].append(free[k][1])
    out["r"] = c
    return out


def fit_eval(X, cc, kind):
    """Published convention: S_fit = np.std(tr) is used for lambda selection and for
    reporting alike; returns the per-start values."""
    tr, va, te = X[:NT], X[NT:NT + NV], X[NT + NV:]
    s_tr = np.std(tr, axis=0)
    vs = np.arange(200, len(va) - 400, 200)   # r420: unified validation starts
    tv = np.stack([va[s:s + CAP] for s in vs], axis=1)
    ts = np.linspace(5, len(te) - CAP - 5, NST).astype(int)
    tt = np.stack([te[s:s + CAP] for s in ts], axis=1)

    if kind == "global":
        F, _, _ = exp.build_global_design(tr, D, K)
        G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:])
        bank = exp.solve_all(G, B, LAMS, mode="eig")
        best, bv = None, -1.0
        for lam in LAMS:
            pv = exp.rollout_global_multi(bank[lam], (vs - 1), va, CAP, D, K)
            v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=s_tr)))   # r420: S_fit for selection (F1)
            if v > bv:
                bv, best = v, lam
        pt = exp.rollout_global_multi(bank[best], (ts - 1), te, CAP, D, K)
        nf = float(F.shape[1])
    else:
        ds = exp.build_node_design(tr, cc, kind, D, K)
        bank, iil, jjl, Gs, Bs, nfs = [], [], [], [], [], []
        for i in range(N):
            Fi, ii, jj = ds[i]
            G, B = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
            bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
            iil.append(ii); jjl.append(jj); Gs.append(G); Bs.append(B)
            nfs.append(Fi.shape[1])
        best, bv = None, -1.0
        for lam in LAMS:
            pv = exp.rollout_multi([b[lam] for b in bank], (vs - 1), va, CAP, cc,
                                   iil, jjl, D, K, masks=[kind] * N)
            v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=s_tr)))   # r420: S_fit for selection (F1)
            if v > bv:
                bv, best = v, lam
        wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
        pt = exp.rollout_multi(wo, (ts - 1), te, CAP, cc, iil, jjl, D, K,
                               masks=[kind] * N)
        nf = float(np.mean(nfs))
    v = exp.vps_multi(pt, tt, 0.5, scale=s_tr)
    return dict(kind=kind, F=nf, lam=best,
                mean=float(v.mean()), median=float(np.median(v)),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                vals=[float(x) for x in v])


def order_param(th):
    return float(np.abs(np.exp(1j * th).mean(1)).mean())


if __name__ == "__main__":
    W, om = net()
    cc = [[j for j in range(N) if W[i, j] > 0] for i in range(N)]
    cs = cc_sets(cc)
    ladder = [("global", cc, "global"), ("ing", cc, "ing"),
              ("self_lin", cc, "self_lin"), ("scng", cc, "scng"),
              ("full", cc, "full")]
    pert = [("acng", cs["acng"], "scng"), ("zcng", cs["z"], "scng"),
            ("jcng", cs["j"], "scng"), ("rcng", cs["r"], "scng")]
    res = {"omega": om.tolist(), "W": W.tolist(), "eps": EPS}
    for every, tag in ((50, "dt0.05"), (20, "dt0.02")):
        th = integrate(W, om, 16000, every)
        r = order_param(th)
        X = embed(th)
        rows = []
        print(f"--- {tag}: r={r:.3f}", flush=True)
        for name, ccl, kind in ladder + pert:
            t0 = time.perf_counter()
            out = fit_eval(X, ccl, kind)
            out["name"] = name
            out["secs"] = round(time.perf_counter() - t0, 1)
            rows.append(out)
            print(f"  {name:9s} F={out['F']:6.0f} lam*={out['lam']:.0e} "
                  f"mean={out['mean']:7.1f} med={out['median']:7.1f} "
                  f"[{out['q1']:.1f},{out['q3']:.1f}] ({out['secs']:.0f}s)",
                  flush=True)
            res[tag] = dict(r=r, rows=rows)
            json.dump(res, open(OUT, "w"), indent=1)
        res[tag] = dict(r=r, rows=rows)
        json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT, flush=True)
