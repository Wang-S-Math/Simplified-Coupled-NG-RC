# -*- coding: utf-8 -*-
"""Kuramoto control at N = 7.

    theta_i' = omega_i + eps * sum_j W_ij sin(theta_j - theta_i)

Integrated with RK4 at dt = 1e-3, stored every 50 steps (dt_eff = 0.05, the
sampling at a coarser stride) and every 20 steps (dt_eff = 0.02, the sampling
used for the Lorenz networks).

The predicted state of each node is (sin theta_i, cos theta_i), d = 2.  In
these coordinates the phase velocity is bilinear, but the lifted vector field
(d/dt)(sin theta_i, cos theta_i) = (cos theta_i, -sin theta_i) * theta_i' is
cubic, so a quadratic library is only a low-order polynomial approximation.
Predicting the unwrapped phase with a polynomial is not an admissible test (the
features span four orders of magnitude and the map is not polynomial); that
negative control is reported separately.

Protocol as Table I: fit on 10 000 samples, lambda on the remaining 4 000
with rollouts as long as the horizon, median over 20 initial conditions inside
the test block, 600-step cap.  The published Kuramoto rows of Table XI are read
from the mean track in run_kuramoto_mean.py.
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
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from scngrc import core, exp

N, D, K, Q0 = 7, 2, 3, 100
EPS, OMEGA0, OMEGA_SD = 0.20, 1.0, 0.80
NT, NV, NST, CAP = 10000, 4000, 20, 600
LAMS = [10.0 ** e for e in np.arange(-1, -11.01, -0.5)]
DT_INT = 1e-3


def net():
    rng = np.random.default_rng(7)
    W = np.zeros((N, N))
    for i in range(N):
        for j in rng.choice([k for k in range(N) if k != i], 2, replace=False):
            W[i, j] = 1.0
    return W, OMEGA0 + rng.normal(0.0, OMEGA_SD, N)


def integrate(W, om, n_store, every, burn=2000):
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
    """(T, N) phases -> (T, 2N) state [sin, cos] per node."""
    out = np.empty((th.shape[0], 2 * N))
    out[:, 0::2] = np.sin(th)
    out[:, 1::2] = np.cos(th)
    return out


def order_param(th):
    return float(np.abs(np.exp(1j * th).mean(1)).mean())


def fit_eval(X, cc, kind, lam_grid=LAMS):
    tr, va, te = X[:NT], X[NT:NT + NV], X[NT + NV:]
    vs = np.arange(200, len(va) - CAP - 400, 200)
    tv = np.stack([va[s:s + CAP] for s in vs], axis=1)
    ts = np.linspace(5, len(te) - CAP - 5, NST).astype(int)
    tt = np.stack([te[s:s + CAP] for s in ts], axis=1)

    if kind == "global":
        F, _, _ = exp.build_global_design(tr, D, K)
        G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:])
        bank = exp.solve_all(G, B, lam_grid, mode="eig")
        best, bv = None, -1.0
        for lam in lam_grid:
            pv = exp.rollout_global_multi(bank[lam], (vs - 1), va, CAP, D, K)
            v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
            if v > bv: bv, best = v, lam
        wo = core.solve_from_gram(G, B, best)
        pt = exp.rollout_global_multi(bank[best], (ts - 1), te, CAP, D, K)
        nf = float(F.shape[1])
    else:
        ds = exp.build_node_design(tr, cc, kind, D, K)
        bank, iil, jjl, Gs, Bs, nfs = [], [], [], [], [], []
        for i in range(N):
            Fi, ii, jj = ds[i]
            G, B = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
            bank.append(exp.solve_all(G, B, lam_grid, mode="eig"))
            iil.append(ii); jjl.append(jj); Gs.append(G); Bs.append(B); nfs.append(Fi.shape[1])
        best, bv = None, -1.0
        for lam in lam_grid:
            wo = [b[lam] for b in bank]
            pv = exp.rollout_multi(wo, (vs - 1), va, CAP, cc, iil, jjl, D, K, masks=[kind] * N)
            v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
            if v > bv: bv, best = v, lam
        wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
        pt = exp.rollout_multi(wo, (ts - 1), te, CAP, cc, iil, jjl, D, K, masks=[kind] * N)
        nf = float(np.mean(nfs))
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    e1 = float(np.sqrt(np.mean((((pt[0] - tt[0])) ** 2))))
    return dict(kind=kind, F=nf, lam=best, med=float(np.median(v)),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                mean=float(v.mean()), e1=e1)


def raw_phase_control(th, cc):
    """Negative control: the unwrapped phase as the state, d = 1."""
    X = th
    tr = X[:NT]
    Fi, _, _ = exp.build_node_design(tr, cc, "scng", 1, K)[0]
    s = np.abs(Fi).max(0)
    return dict(feature_max=float(np.abs(Fi).max()),
                ratio=float(np.abs(Fi).max() / max(np.abs(Fi).min(1).mean(), 1e-12)),
                cond=float(np.linalg.cond(Fi[Q0:-1])))


if __name__ == "__main__":
    W, om = net()
    cc = [[j for j in range(N) if W[i, j] > 0] for i in range(N)]
    print("omega", np.round(om, 3), " in-degree", W.sum(1).astype(int), flush=True)
    res = {"omega": om.tolist(), "W": W.tolist(), "eps": EPS}
    for every, tag in ((50, "dt0.05"), (20, "dt0.02")):
        th = integrate(W, om, 16000, every)
        r = order_param(th)
        print(f"--- {tag}: r = {r:.3f}", flush=True)
        rows = []
        for kind in ("global", "ing", "self_lin", "scng", "full"):
            t0 = time.perf_counter()
            out = fit_eval(embed(th), cc, kind)
            out["secs"] = time.perf_counter() - t0
            rows.append(out)
            print(f"   {kind:9s} F={out['F']:6.0f} lam*={out['lam']:.0e} "
                  f"med={out['med']:7.1f} IQR=[{out['q1']:.0f},{out['q3']:.0f}] "
                  f"E1={out['e1']:.2e} ({out['secs']:.0f}s)", flush=True)
        res[tag] = dict(r=r, rows=rows, control=raw_phase_control(th, cc))
        json.dump(res, open(os.path.join(_ROOT, "results", "kuramoto.json"), "w"), indent=1)
    print("done")
