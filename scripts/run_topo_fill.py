# -*- coding: utf-8 -*-
"""Add the five topology variants to the tables that never had them.

Every ablation table of the manuscript (Rössler ladder, the five coupling
families, the alpha scan, the noise scan) was run with the four feature tiers
only, so ACNG-RC, ZCNG-RC, JCNG-RC, RCNG-RC and NG-RC never appeared in any
of them.  This script re-uses the *same* data, the same split and the same
lambda rule, and appends the missing rows.  Rows that already exist are not
recomputed.

Outputs
-------
results/topo_rossler.json   3 coupling strengths x (acng, z, j, r)
results/topo_families.json  5 coupling families   x (acng, z, j, r, global)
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

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp

D, K, Q0 = 3, 3, 100
N_ROLL, N_ST = 600, 20
LAMS = [10.0 ** e for e in np.arange(-1, -11.01, -0.5)]


def cc_sets(N, cc, seed=42):
    """True graph, all-to-all, +2 edges, -2 edges, rewired."""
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


def fit_global(tr, va, te, n_roll=N_ROLL, n_st=N_ST):
    """NG-RC under the same rule (used by the families table)."""
    F, ii, jj = exp.build_global_design(tr, D, K)
    nfeat = float(F.shape[1])
    G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, :])
    bank = exp.solve_all(G, B, LAMS, mode="eig")
    vs = np.arange(200, len(va) - n_roll + 1, 200)   # r420: unified validation-start rule
    tv = np.stack([va[s:s + n_roll] for s in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        pv = exp.rollout_global_multi(bank[lam], (vs - 1), va, n_roll, D, K)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, lam
    ts = np.linspace(5, len(te) - n_roll - 5, n_st).astype(int)   # r420: unified test starts
    tt = np.stack([te[s:s + n_roll] for s in ts], axis=1)
    pt = exp.rollout_global_multi(bank[best], (ts - 1), te, n_roll, D, K)
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    pr = F[Q0:-1] @ bank[best].T
    tgt = tr[Q0 + 1:, :]
    one = float(np.sqrt(np.mean(((pr - tgt) / tgt.std(0)) ** 2)))
    sd = tt.reshape(-1, tt.shape[-1]).std(0)
    e = np.sqrt(np.mean(((pt - tt) / sd) ** 2, axis=2))
    del F, G, B
    return dict(vps=float(v.mean()), med=float(np.median(v)), q1=float(np.percentile(v, 25)),
                q3=float(np.percentile(v, 75)), lam=best,
                n2=float(np.median(e[:100])), onestep=one, nfeat=nfeat)


# ------------------------------------------------------------------ Rössler
def rossler_fill():
    from run_rossler_ladder2 import EPS, LAMS as RLAMS, N_ROLL as RR, N_STARTS as RS

    old = json.load(open(os.path.join(_ROOT, "results", "rossler_ladder2.json")))
    out = {}
    for eps in EPS:
        W = core.random_digraph(7, 2, seed=5)
        cc = exp.cc_of(W)
        X = core.integrate(W, eps=eps, dt=0.01, nsteps=68000, kind="rossler",
                           dt_int=0.0025, transient=40.0)
        if np.isnan(X).any():
            X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
        X = X[::2]
        X = X / np.ceil(X.max() + 1)
        tr, va, te = X[:10000], X[10000:14000], X[14000:]
        rec = dict(old[str(eps)])
        for key, c in cc_sets(7, cc).items():
            ds = exp.build_node_design(tr, c, "scng", D, K)
            bank, iil, jjl = [], [], []
            for i in range(7):
                Fi, ii, jj = ds[i]
                G, B = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
                bank.append(exp.solve_all(G, B, RLAMS, mode="eig"))
                iil.append(ii)
                jjl.append(jj)
            nf = float(np.mean([b[RLAMS[0]].shape[1] for b in bank]))
            ts = np.linspace(2 * K + 2, len(te) - RR - 2, RS).astype(int)
            vs = np.linspace(2 * K + 2, len(va) - RR - 2, 3).astype(int)
            truth = np.stack([te[s:s + RR] for s in ts], axis=1)
            tv = np.stack([va[s:s + RR] for s in vs], axis=1)
            best, bv = None, -1.0
            for lam in RLAMS:
                pv = exp.rollout_multi([b[lam] for b in bank], (vs - 1), va, RR, c,
                                       iil, jjl, D, K, masks=["scng"] * 7)
                v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
                if v > bv:
                    bv, best = v, lam
            pt = exp.rollout_multi([b[best] for b in bank], (ts - 1), te, RR, c,
                                   iil, jjl, D, K, masks=["scng"] * 7)
            v = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
            rec[key] = dict(nfeat=nf, lam=best, val=bv, vps=float(np.mean(v)),
                            q1=float(np.percentile(v, 25)),
                            q3=float(np.percentile(v, 75)),
                            vals=[float(x) for x in v])
            print(f"  rossler eps={eps:.2f} {key:5s} F={nf:6.0f} "
                  f"VPS={rec[key]['vps']:7.1f} "
                  f"[{rec[key]['q1']:.0f},{rec[key]['q3']:.0f}]", flush=True)
        out[str(eps)] = rec
        json.dump(out, open(os.path.join(_ROOT, "results", "topo_rossler.json"), "w"), indent=1)
    return out


# ----------------------------------------------------------------- families
def families_fill():
    import run_families as RF
    from run_alpha import fit_score

    W = exp.load_repo(7)[0]
    cc = exp.cc_of(W)
    X0 = core.integrate(W, eps=0.0, dt=0.01, nsteps=3000, dt_int=0.005,
                        transient=40.0)
    out = {}
    for fam, nl, kw in RF.FAMILIES:
        eps, c_rms = RF.choose_eps(X0, W, nl, 0.2)
        X = core.integrate(W, eps=eps, dt=0.01, nsteps=40000, nl=nl,
                           dt_int=0.005, transient=40.0)
        if np.isnan(X).any():
            X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
        Xs = X[::2]
        Xs = Xs / np.ceil(Xs.max() + 1)
        tr, va, te = Xs[:10000], Xs[10000:13000], Xs[13000:]
        rec = {}
        for key, c in cc_sets(7, cc).items():
            rec[key] = fit_score(tr, va, te, c, "scng")
        rec["global"] = fit_global(tr, va, te)
        out[fam] = dict(eps=float(eps), c_rms=c_rms, res=rec)
        print(f"  {fam:10s} eps={eps:.4f}  " + "  ".join(
            f"{k}: VPS={v['vps']:6.1f}" for k, v in rec.items()), flush=True)
        json.dump(out, open(os.path.join(_ROOT, "results", "topo_families.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("all", "rossler"):
        t0 = time.perf_counter()
        rossler_fill()
        print(f"rossler done in {time.perf_counter() - t0:.0f} s", flush=True)
    if what in ("all", "families"):
        t0 = time.perf_counter()
        families_fill()
        print(f"families done in {time.perf_counter() - t0:.0f} s", flush=True)
