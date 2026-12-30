# -*- coding: utf-8 -*-
"""The three experiments that were still missing.

E1  partial-synchronisation sweep: order parameter r(eps) and lambda_max(eps);
    does the truncation still hold in the synchronised regime?
E2  training realisations: five disjoint training windows, same test segment,
    so the VPS spread includes the training realisation, not only the start.
E3  N = 50 local models (full / ref.40 / SCNG): the manuscript claims the
    unpruned local model is unstable at N = 50.  Is it?

Usage:  python run_remaining.py e1 | e2 | e3 | all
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
import json
import sys
import time

import numpy as np
from scipy.signal import hilbert

sys.path.insert(0, _ROOT)
from scngrc import core, exp

D, Q0 = 3, 100
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # r420: 19-point grid
OUT = os.path.join(_ROOT, "results")


def order_parameter(X, d=D):
    """|mean exp(i phi)| over nodes and time, phases from the x component."""
    x = X[:, 0::d]
    ph = np.angle(hilbert(x - x.mean(0), axis=0))
    return float(np.abs(np.exp(1j * ph).mean()))


# ------------------------------------------------------------------ E1
def e1(eps_list=(0.3, 1.0, 2.0, 4.0, 6.0, 10.0, 16.0)):
    W = exp.load_repo(7)[0]
    cc = exp.cc_of(W)
    rows = []
    for eps in eps_list:
        t0 = time.perf_counter()
        X = core.integrate(W, eps=eps, dt=0.01, nsteps=30000, dt_int=0.005,
                           transient=40.0)
        if np.isnan(X).any() or np.abs(X).max() > 1e3:
            print(f"eps={eps}: diverged", flush=True)
            rows.append(dict(eps=eps, diverged=True))
            continue
        r = order_parameter(X)
        lam = core.lyap_rk4(W, eps=eps, dt=0.02, n_iter=600, n_trans=400)
        Xs = X[::2]
        Xs = Xs / np.ceil(Xs.max() + 1)
        tr, va, te = Xs[:10000], Xs[10000:13000], Xs[13000:]
        res = {}
        for m in ("full", "scng", "self_lin"):
            res[m] = pipe_eval(tr, va, te, cc, m, n_roll=600)
        rows.append(dict(eps=eps, diverged=False, r=r, lmax=float(lam[0]),
                         lam=lam[:3].tolist(), res=res,
                         t=time.perf_counter() - t0))
        print(f"eps={eps:5.1f}  r={r:.3f}  lmax={lam[0]:+.3f}  "
              + "  ".join(f"{m}: VPS={res[m]['vps']:6.1f} nrmse(t=5)={res[m]['n5']:.3f}"
                          for m in ("full", "scng", "self_lin")), flush=True)
        json.dump(rows, open(f"{OUT}/sync.json", "w"), indent=1)
    return rows


def pipe_eval(tr, va, te, cc, mask, n_roll=600, n_st=20):
    """fit on tr, lambda on va, score on te; also NRMSE at a fixed horizon."""
    k = 3
    ds = exp.build_node_design(tr, cc, mask, D, k)
    bank, iil, jjl = [], [], []
    for i in range(len(cc)):
        F, ii, jj = ds[i]
        G = F[Q0:-1].T @ F[Q0:-1]
        B = F[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
        bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii)
        jjl.append(jj)
        del F, G, B
    nva = min(3000, len(va) - n_roll - 3)
    vs = np.arange(200, len(va) - n_roll + 1, 200)   # r420: unified validation-start rule
    tv = np.stack([va[s:s + n_roll] for s in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        pv = exp.rollout_multi([b[lam] for b in bank], (vs - 1), va, n_roll, cc,
                               iil, jjl, D, k, masks=[mask] * len(cc))
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, lam
    ts = np.linspace(5, len(te) - n_roll - 5, n_st).astype(int)   # r420: unified test starts
    tt = np.stack([te[s:s + n_roll] for s in ts], axis=1)
    pt = exp.rollout_multi([b[best] for b in bank], (ts - 1), te, n_roll, cc,
                           iil, jjl, D, k, masks=[mask] * len(cc))
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    sd = tt.reshape(-1, tt.shape[-1]).std(0)
    e = np.sqrt(np.mean(((pt - tt) / sd) ** 2, axis=2))
    n5 = float(np.median(e[:250]))
    return dict(vps=float(v.mean()), med=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), lam=best, n5=n5,
                nfeat=float(np.mean([ds[i][0].shape[1] for i in range(len(cc))])))


# ------------------------------------------------------------------ E2
def e2(starts=(1000, 3000, 5000, 7000, 9000), masks=("scng", "full")):
    """Different training windows of the same trajectory = different
    training realisations; the test segment is shared."""
    W, Xtr, Xte = exp.load_repo(7)
    # r472: each actual fitting window determines its own rescaling scalar
    # C = ceil(max(fitting block) + 1); validation and test use the same C.
    _raw = np.load(os.path.join(exp.REPO, "data", "llzc7.npz"))["arr_1"][::2]
    C0 = float(np.ceil(np.max(_raw[1000:11000]) + 1.0))
    cc = exp.cc_of(W)
    rows = []
    for s0 in starts:
        seg = Xtr[s0 - 1000:s0 - 1000 + 12000] if s0 + 11000 <= len(Xtr) else None
        if seg is None:
            n = min(12000, len(Xtr) - (s0 - 1000))
            seg = Xtr[s0 - 1000:s0 - 1000 + n]
        tr, va = seg[:len(seg) - 3000], seg[len(seg) - 3000:]
        Cl = float(np.ceil(np.max(tr * C0) + 1.0))
        f = C0 / Cl
        tr, va, te = tr * f, va * f, Xte * f
        print(f"window@{s0:5d} C={Cl:g} (C0={C0:g})", flush=True)
        for m in masks:
            r = pipe_eval(tr, va, te, cc, m, n_roll=600)
            r.update(offset=int(s0), mask=m, n_train=len(tr), C=Cl)
            rows.append(r)
            print(f"window@{s0:5d} {m:5s}  F={r['nfeat']:5.0f}  "
                  f"VPS={r['vps']:6.1f} [{r['q1']:.0f},{r['q3']:.0f}]  "
                  f"nrmse={r['n5']:.4f}", flush=True)
        json.dump(rows, open(f"{OUT}/realisations.json", "w"), indent=1)
    return rows


# ------------------------------------------------------------------ E3
def e3(N=50, masks=("full", "local_nn", "scng")):
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    deg = (W > 0.01).sum(1)
    print(f"N={N}  in-degree: min {deg.min()} max {deg.max()} mean {deg.mean():.2f}  "
          f"zero in-degree nodes: {(deg == 0).sum()}", flush=True)
    rows = []
    for m in masks:
        t0 = time.perf_counter()
        r = pipe_eval(Xtr[:10000], Xtr[10000:], Xte, cc, m, n_roll=600, n_st=20)
        r.update(mask=m, t=time.perf_counter() - t0,
                 Fmax=float(max(exp.build_node_design(Xtr[:2000], cc, m, D, 3)[i][0].shape[1]
                                for i in range(min(N, 8)))))
        rows.append(r)
        print(f"  {m:9s} F_bar={r['nfeat']:6.0f}  VPS={r['vps']:6.1f} "
              f"[{r['q1']:.0f},{r['q3']:.0f}]  nrmse={r['n5']:.4f}  "
              f"t={r['t']:.1f}s", flush=True)
        json.dump(rows, open(f"{OUT}/n50_local.json", "w"), indent=1)
    return rows


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("e1", "all"):
        e1()
    if what in ("e2", "all"):
        e2()
    if what in ("e3", "all"):
        e3()
    print("done")
