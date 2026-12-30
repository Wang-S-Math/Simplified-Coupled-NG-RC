# -*- coding: utf-8 -*-
"""r299 Exp1 (Table XV, tab:infer-quality): does the missing/redundant asymmetry
survive short data and noise?  Writes results/infer_quality_asym.json.

N=7 linear diffusive Lorenz (baseline protocol: fit 10 000 / validation 4 000 /
test 5 000, validation penalty grid 1e-1..1e-10 half-decades, 20 test starts,
600-step cap, fixed fitting-block S -- the unified estimator of run_zj_table_r274).

Conditions (only one factor changed at a time):
  full        : baseline, fit 10 000
  train 5000  : fit block cut to the first 5 000 samples (validation/test unchanged)
  train 2000  : fit block cut to the first 2 000 samples
  noise 1/5/10%: i.i.d. Gaussian noise with sd = pct * per-component std added to
                 the whole record before splitting (as in the Table noise protocol)

Algorithms per condition: SCNG-RC (true W), ACNG-RC (all ordered pairs), and
three random draws each of ZCNG-RC (+2 random non-edges) and JCNG-RC (-2 random
true edges).  The graphs are the CANONICAL draws of run_ablation_unified
(Table IV): for each draw d the pool indices are consumed sequentially from a
single default_rng(42 + d) (z first, then j), so the perturbed graphs are
bit-identical to those behind Table IV and Fig. VPS.  The draws are reused
across all conditions so that the comparison is matched.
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

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from scngrc import core, exp
import run_zj_table_r274 as Z

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
N_TR = 10000
N_ROLL, N_ST = 600, 20
LAMS = Z.LAMS


def evaluate_cond(Winf, Xtrf, Xte, n_train):
    cc = exp.cc_of(Winf)
    tr, va = Xtrf[:n_train], Xtrf[N_TR:]
    vs = np.arange(200, len(va) - 400, 200)
    ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_ST).astype(int)
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
    tt = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)

    ds = exp.build_node_design(tr, cc, "scng", D, K)
    bank, iil, jjl, Gs, Bs, nfs = [], [], [], [], [], []
    for i in range(len(cc)):
        Fi, ii, jj = ds[i]
        Gi, Bi = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
        bank.append(exp.solve_all(Gi, Bi, LAMS, mode="eig"))
        iil.append(ii)
        jjl.append(jj)
        Gs.append(Gi)
        Bs.append(Bi)
        nfs.append(Fi.shape[1])
    best, bv = None, -1.0
    for lam in LAMS:
        wo = [b[lam] for b in bank]
        pv = exp.rollout_multi(wo, (vs - 1), va, N_ROLL, cc, iil, jjl, D, K,
                               masks=["scng"] * len(cc))
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(len(cc))]
    pt = exp.rollout_multi(wo, (ts - 1), Xte, N_ROLL, cc, iil, jjl, D, K,
                           masks=["scng"] * len(cc))
    vps = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    return dict(nfeat=float(np.mean(nfs)), lam=float(best), val=bv,
                vps=float(np.median(vps)), q1=float(np.percentile(vps, 25)),
                q3=float(np.percentile(vps, 75)),
                vps_mean=float(np.mean(vps)))


def main():
    # r472: keep the raw record so that each actual fitting block can set its
    # own rescaling scalar C = ceil(max(fit block) + 1); the noise rows keep
    # the Table XII convention (C from the noise-free fitting block).
    _d = np.load(os.path.join(_ROOT, "data", "llzc7.npz"))
    W = _d["arr_0"]
    _X = _d["arr_1"][::2]
    _tr_raw, _te_raw = _X[1000:15000], _X[15000:20000]
    C0 = float(np.ceil(np.max(_tr_raw[:10000]) + 1.0))
    Xtr, Xte = _tr_raw / C0, _te_raw / C0
    n = W.shape[0]
    Wf = np.ones((n, n)) - np.eye(n)

    # r421: canonical perturbation chain identical to run_ablation_unified.specs
    ccW = exp.cc_of(W)
    edges_pool = [(i, j) for i in range(n) for j in ccW[i]]
    free_pool = [(i, j) for i in range(n) for j in range(n)
                 if j != i and j not in ccW[i]]
    zod, jed = [], []
    for k in range(3):
        rng_p = np.random.default_rng(42 + k)   # one stream per draw, z then j
        wz = (W > 0.01).astype(float)
        for t in rng_p.choice(len(free_pool), min(2, len(free_pool)), replace=False):
            wz[free_pool[t][0], free_pool[t][1]] = 1.0
        wj = (W > 0.01).astype(float)
        for t in rng_p.choice(len(edges_pool), min(2, len(edges_pool)), replace=False):
            wj[edges_pool[t][0], edges_pool[t][1]] = 0.0
        zod.append(("z%d" % (k + 1), wz))
        jed.append(("j%d" % (k + 1), wj))

    conds = [("full", 10000, 0.0), ("train5000", 5000, 0.0),
             ("train2000", 2000, 0.0), ("noise1", 10000, 0.01),
             ("noise5", 10000, 0.05), ("noise10", 10000, 0.10)]
    Xfull = np.concatenate([Xtr, Xte], axis=0)
    rng = np.random.default_rng(3)
    res = {}
    for name, ntr, sig in conds:
        t0 = time.perf_counter()
        if sig > 0:
            Xf = Xfull + rng.normal(0, sig, Xfull.shape) * Xfull.std(0)
            Xtrf, Xtef = Xf[:len(Xtr)], Xf[len(Xtr):]
        else:
            # r472: per-fitting-block rescaling (C from the truncated fit block)
            Cl = float(np.ceil(np.max(_tr_raw[:ntr]) + 1.0))
            f = C0 / Cl
            Xtrf, Xtef = Xtr * f, Xte * f
            print("  [%s] C=%g (baseline C0=%g)" % (name, Cl, C0), flush=True)
        entry = {}
        for tag, Wq in [("scng", W), ("acng", Wf)] + zod + jed:
            r = evaluate_cond(Wq, Xtrf, Xtef, ntr)
            entry[tag] = r
            print("  %-9s %-4s VPS=%6.1f [%.0f,%.0f] lam=%.0e F=%.0f (%.1fs)"
                  % (name, tag, r["vps"], r["q1"], r["q3"], r["lam"],
                     r["nfeat"], time.perf_counter() - t0), flush=True)
        res[name] = entry
        json.dump(res, open(os.path.join(OUT, "infer_quality_asym.json"), "w"),
                  indent=1)
        print("done", name, flush=True)

    # summaries
    for name in res:
        e = res[name]
        zs = [e["z%d" % (k + 1)]["vps"] for k in range(3)]
        js = [e["j%d" % (k + 1)]["vps"] for k in range(3)]
        print("%-10s SCNG %6.1f ACNG %6.1f Z %.1f %.1f %.1f (mean %.1f) "
              "J %.1f %.1f %.1f (mean %.1f)"
              % (name, e["scng"]["vps"], e["acng"]["vps"], zs[0], zs[1], zs[2],
                 np.mean(zs), js[0], js[1], js[2], np.mean(js)), flush=True)
    print("wrote", os.path.join(OUT, "infer_quality_asym.json"))


if __name__ == "__main__":
    main()
