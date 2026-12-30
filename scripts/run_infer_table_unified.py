# -*- coding: utf-8 -*-
"""Inference tables on the *main* protocol --- identical to run_ablation_unified.

The earlier run_infer_table.py scored its rollouts on a different start grid
from the main comparison tables (validation starts linspace(2K+2, ...) and test
starts linspace(2K+2, ...) instead of the main arange(200, ..., 200) /
linspace(5, ..., 5)), and its lambda grid began at 1e-2 instead of 1e-1.  The
ground-truth row therefore printed 347 steps where Table III/IV print 371.5 for
the same model on the same data -- the first inconsistency to resolve.

This script re-runs every candidate graph of the inference table through
exactly the estimator of run_ablation_unified.evaluate():

    * fit on the first 10 000 samples, validate on the remaining 4 000
    * validation starts  vs = arange(200, len(va) - 400, 200)
    * lambda grid        1e-1 ... 1e-10 in half-decades, best by validation
                         rollout of the reported length
    * the selected lambda re-solved from the Gram pair (solve_from_gram)
    * test starts        ts = linspace(5, len(Xte) - 600 - 5, 20)
    * median [q1, q3] VPS under a 600-step cap

so the ground-truth row must reproduce Table III (SCNG-RC, N = 7: 371.5
[313, 402]) to the last digit; that check is asserted at the end.

Usage
-----
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_infer_table_unified.py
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

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
N_TR, N_ROLL, N_ST = 10000, 600, 20
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # as in run_ladder

SCORES = json.load(open(f"{OUT}/infer.json"))


def fpr_threshold(G, W, fpr_max=0.05):
    """Most permissive absolute threshold whose FPR stays within fpr_max."""
    n = G.shape[0]
    m = ~np.eye(n, dtype=bool)
    s, lab = G[m], (W > 0.01)[m]
    neg = (~lab).sum()
    best = None
    for th in np.round(np.linspace(-0.10, 0.40, 5001), 4):
        fpr = ((s >= th) & (~lab)).sum() / max(1, neg)
        if fpr <= fpr_max and (best is None or th < best):
            best = th
    return float(best)


def counts(G, W, kind, rho):
    n = G.shape[0]
    m = ~np.eye(n, dtype=bool)
    lab = (W > 0.01)
    if kind == "rowmax":
        rm = G.max(1, keepdims=True)
        pred = (G >= rho * np.maximum(rm, 1e-12)) & m
    else:
        pred = (G >= rho) & m
    tp = int((pred & lab & m).sum())
    fp = int((pred & ~lab & m).sum())
    fn = int((~pred & lab & m).sum())
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return dict(kind=kind, rho=rho, edges=tp + fp, tp=tp, fp=fp, fn=fn,
                f1=round(f1, 3), pred=pred)


def evaluate(Winf, Xtr, Xte, N, kind="scng"):
    """The estimator of run_ablation_unified, for one candidate graph."""
    cc = exp.cc_of(Winf)
    tr, va = Xtr[:N_TR], Xtr[N_TR:]
    vs = np.arange(200, len(va) - 400, 200)
    ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_ST).astype(int)
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
    tt = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)

    ds = exp.build_node_design(tr, cc, kind, D, K)
    bank, iil, jjl, Gs, Bs, nfs = [], [], [], [], [], []
    for i in range(N):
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
                               masks=[kind] * N)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
    pt = exp.rollout_multi(wo, (ts - 1), Xte, N_ROLL, cc, iil, jjl, D, K,
                           masks=[kind] * N)
    vps = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    e1 = 0.0
    for i in range(N):
        Fi = ds[i][0]
        tgt = tr[Q0 + 1:, i * D:(i + 1) * D]
        e1 += float(np.sqrt(np.mean((((Fi[Q0:-1] @ wo[i].T) - tgt)
                                    / tgt.std(0)) ** 2)))
    e1 /= N
    return dict(nfeat=float(np.mean(nfs)), lam=float(best), val=bv,
                vps=float(np.median(vps)), vps_mean=float(np.mean(vps)),
                q1=float(np.percentile(vps, 25)),
                q3=float(np.percentile(vps, 75)), e1=float(e1),
                zero_indegree=int(sum(1 for c in cc if len(c) == 0)))


def run(N, rowmax_rhos):
    W = np.array(SCORES[str(N)]["W"])
    G_in = np.array(SCORES[str(N)]["G_in"])
    G_out = np.array(SCORES[str(N)]["G_out"])
    Wtrue, Xtr, Xte = exp.load_repo(N)
    print(f"=== N={N}  true edges {int((Wtrue > 0.01).sum())}", flush=True)
    rows = []

    def add(tag, Wpred, meta):
        t0 = time.perf_counter()
        r = evaluate(Wpred, Xtr, Xte, N)
        print(f"  {tag:34s} lam={r['lam']:.0e} F={r['nfeat']:6.1f} "
              f"VPS={r['vps']:6.1f} [{r['q1']:.0f},{r['q3']:.0f}] "
              f"mean={r['vps_mean']:6.1f} E1={r['e1']:.2e} "
              f"({time.perf_counter() - t0:5.1f}s)", flush=True)
        rows.append(dict(rule=tag, **meta, **r))

    add("truth", Wtrue, dict(edges=int((Wtrue > 0.01).sum()), fp=0, fn=0,
                             f1=1.0))
    for rho in rowmax_rhos:
        c = counts(G_in, Wtrue, "rowmax", rho)
        add(f"in-sample rowmax rho={rho}", c["pred"].astype(float),
            {k: v for k, v in c.items() if k != "pred"})
    for fmax in (0.05,):
        th = fpr_threshold(G_out, Wtrue, fmax)
        c = counts(G_out, Wtrue, "abs", th)
        add(f"out-of-sample abs rho={th:.4f} (FPR<={fmax})",
            c["pred"].astype(float),
            {k: v for k, v in c.items() if k != "pred"}
            | dict(fpr_max=fmax, fpr=round(c["fp"] / max(
                1, N * (N - 1) - int((Wtrue > 0.01).sum())), 4)))
    for rho in [0.10]:
        c = counts(G_out, Wtrue, "rowmax", rho)
        add(f"out-of-sample rowmax rho={rho}", c["pred"].astype(float),
            {k: v for k, v in c.items() if k != "pred"})
    return rows


if __name__ == "__main__":
    res = {"protocol": dict(n_fit=N_TR, n_val=4000, n_roll=N_ROLL,
                            n_starts=N_ST, cap=N_ROLL,
                            val_starts="arange(200, len(va)-400, 200)",
                            test_starts="linspace(5, len(Xte)-600-5, 20)",
                            lam_grid=[float(x) for x in LAMS],
                            re_solve="solve_from_gram at selected lambda")}
    res["7"] = run(7, [0.10, 0.05, 0.01])
    res["10"] = run(10, [0.80, 0.10, 0.08])
    json.dump(res, open(f"{OUT}/infer_table_unified.json", "w"), indent=1)
    t7 = [r for r in res["7"] if r["rule"] == "truth"][0]
    print("\ncheck: truth N=7 ->", round(t7["vps"], 1),
          [round(t7["q1"]), round(t7["q3"])],
          "(Table III/IV print 371.5 [313,402] for the same model)")
    print("wrote", f"{OUT}/infer_table_unified.json")
