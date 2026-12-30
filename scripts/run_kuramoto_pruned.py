# -*- coding: utf-8 -*-
"""Kuramoto at N = 7 with a *non-redundant* quadratic dictionary.

In the (sin theta, cos theta) state, sin^2 + cos^2 = 1 makes the squared-sine
monomial of every node and lag an exact linear combination of the bias and the
squared cosine.  Dropping those columns leaves a dictionary of full rank, so the
comparison between tiers becomes interpretable.  Everything else --- data,
protocol, readout --- is identical to run_kuramoto.py.
"""
from __future__ import annotations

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
import run_kuramoto as RK
from scngrc import core, exp

N = RK.N
D, K, Q0 = 2, 3, 100
NT, NV, NST, CAP = RK.NT, RK.NV, RK.NST, RK.CAP
LAMS = RK.LAMS


def pruned_pairs(n_neigh, kind):
    ii, jj = core.index_pairs(n_neigh, D, K, "self" if kind == "ing" else kind)
    drop = (ii == jj) & (ii % D == 0)          # squared sine only
    return ii[~drop], jj[~drop], int(drop.sum())


def fit(X, cc, kind):
    tr, va, te = X[:NT], X[NT:NT + NV], X[NT + NV:]
    L = D * K * (1 + max(1, len(cc[0])))
    ds = exp.build_node_design(tr, cc, kind, D, K)
    bank, iil, jjl, Gs, Bs, nfb, nfa, ranks = [], [], [], [], [], [], [], []
    for i in range(N):
        Fi, _, _ = ds[i]
        n_neigh = 0 if kind == "ing" else len(cc[i])
        Li = D * K * (1 + n_neigh)
        V = Fi[:, :Li]
        ii, jj, ndrop = pruned_pairs(n_neigh, kind)
        F = np.concatenate([V, V[:, ii] * V[:, jj], np.ones((V.shape[0], 1))], axis=1)
        sv = np.linalg.svd(F[Q0:-1], compute_uv=False)
        ranks.append(int((sv > sv[0] * 1e-10).sum()))
        G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
        bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii); jjl.append(jj); Gs.append(G); Bs.append(B)
        nfb.append(Fi.shape[1]); nfa.append(F.shape[1])
    vs = np.arange(200, len(va) - CAP - 400, 200)
    tv = np.stack([va[s:s + CAP] for s in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        wo = [b[lam] for b in bank]
        pv = exp.rollout_multi(wo, (vs - 1), va, CAP, cc, iil, jjl, D, K, masks=[kind] * N)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv: bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
    ts = np.linspace(5, len(te) - CAP - 5, NST).astype(int)
    tt = np.stack([te[s:s + CAP] for s in ts], axis=1)
    pt = exp.rollout_multi(wo, (ts - 1), te, CAP, cc, iil, jjl, D, K, masks=[kind] * N)
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    return dict(kind=kind, F_before=float(np.mean(nfb)), F_after=float(np.mean(nfa)),
                rank=float(np.mean(ranks)), lam=best,
                med=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)))


if __name__ == "__main__":
    W, om = RK.net()
    cc = [[j for j in range(N) if W[i, j] > 0] for i in range(N)]
    th = RK.integrate(W, om, 16000, 20)
    X = RK.embed(th)
    print("r =", round(RK.order_param(th), 3), flush=True)
    out = []
    for kind in ("ing", "self_lin", "scng", "full"):
        try:
            r = fit(X, cc, kind)
            out.append(r)
            print(f'{kind:9s} F {r["F_before"]:.0f}->{r["F_after"]:.0f} rank={r["rank"]:.0f} '
                  f'lam*={r["lam"]:.0e} med={r["med"]:7.1f} IQR=[{r["q1"]:.0f},{r["q3"]:.0f}]', flush=True)
        except Exception as e:
            print(kind, "ERR", type(e).__name__, e, flush=True)
    json.dump(out, open(os.path.join(_ROOT, "results", "kuramoto_pruned.json"), "w"), indent=1)
    print("done")
