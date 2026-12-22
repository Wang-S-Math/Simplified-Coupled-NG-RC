# -*- coding: utf-8 -*-
"""r274: SCNG vs ZCNG(+2 random edges) vs JCNG(-2 random true edges).

Replaces the threshold-rule rows of Table 16 (tab:inferfpr) with a purely
constructive comparison that needs no score and no threshold from Eq.(20):
start from the TRUE topology, add two random non-edges (ZCNG) or drop two
random true edges (JCNG), and measure the closed-loop forecast horizon under
exactly the authoritative Dec-8 protocol that produced the archived
infer_table_unified.json / ablation_unified.json values:

    fit 10 000 / validate 4 000, validation starts arange(200, len-400, 200),
    lambda grid 1e-1..1e-10 half-decades selected by validation rollout
    scored WITHOUT window scaling (vps_multi(pv, tv, 0.5)), re-solved from
    the Gram pair at the selected lambda, test starts
    linspace(5, len(Xte)-600-5, 20), VPS scored WITHOUT scaling,
    median [q1,q3] under the 600-step cap.

NOTE (r129 regression): run_infer_table_unified.py currently carries
scale=np.std(tr,axis=0) on the SELECTION score (line 105); that flips the
N=7 truth row from lam=1e-08/371.5 to lam=3e-08/374.0 and does NOT
reproduce the archived JSON.  The authoritative numbers everywhere in the
paper (Table III/IV SCNG-RC, Table 16 ground truth) correspond to the
no-scale selection of the Dec-8 scripts, so this script implements that
rule inline instead of importing evaluate().

Construction of the perturbed graphs follows the main ablation
(run_ablation_unified / r128_kur_ab4): uniform sampling without replacement
of 2 ordered pairs from the free set (add) or the true-edge set (drop).
Five independent draws per direction and size, rng seeds 2740+k.

Self-checks (must hold to the last digit):
    N=7  truth -> 371.5 [313.25, 401.5]
    N=10 truth -> 340.0 [326.5, 374.0]

Usage:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_zj_table_r274.py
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scngrc import core, exp

OUT = f"{_ROOT}/results/r274_zj_table.json"
D, K, Q0 = 3, 3, 100
N_TR, N_ROLL, N_ST = 10000, 600, 20
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]
DRAWS = 5


def evaluate_dec8(Winf, Xtr, Xte, N):
    """Authoritative Dec-8 estimator: no window scaling anywhere."""
    cc = exp.cc_of(Winf)
    tr, va = Xtr[:N_TR], Xtr[N_TR:]
    vs = np.arange(200, len(va) - 400, 200)
    ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_ST).astype(int)
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
    tt = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)

    ds = exp.build_node_design(tr, cc, "scng", D, K)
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
        pv = exp.rollout_multi(wo, vs, va, N_ROLL, cc, iil, jjl, D, K,
                               masks=["scng"] * N)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5)))
        if v > bv:
            bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
    pt = exp.rollout_multi(wo, ts, Xte, N_ROLL, cc, iil, jjl, D, K,
                           masks=["scng"] * N)
    vps = exp.vps_multi(pt, tt, 0.5)
    return dict(nfeat=float(np.mean(nfs)), lam=float(best), val=bv,
                vps=float(np.median(vps)), vps_mean=float(np.mean(vps)),
                q1=float(np.percentile(vps, 25)),
                q3=float(np.percentile(vps, 75)),
                zero_indegree=int(sum(1 for c in cc if len(c) == 0)))


def perturbed(Wtrue, mode, seed):
    """+2 random non-edges (z) or -2 random true edges (j); 0/1 matrix."""
    W = (Wtrue > 0.01).astype(float)
    n = W.shape[0]
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(n) for j in range(n) if W[i, j] > 0]
    free = [(i, j) for i in range(n) for j in range(n)
            if j != i and W[i, j] == 0]
    pool = free if mode == "z" else edges
    assert len(pool) >= 2
    for k in rng.choice(len(pool), 2, replace=False):
        i, j = pool[k]
        W[i, j] = 1.0 if mode == "z" else 0.0
    return W


def run(N):
    Wtrue, Xtr, Xte = exp.load_repo(N)
    res = {"true_edges": int((Wtrue > 0.01).sum()),
           "non_edges": int(N * (N - 1) - (Wtrue > 0.01).sum()),
           "rows": []}

    def add(tag, Winf, seed=None):
        t0 = time.perf_counter()
        r = evaluate_dec8(Winf, Xtr, Xte, N)
        print(f"  N={N} {tag:10s} F={r['nfeat']:6.1f} lam*={r['lam']:.0e} "
              f"VPS={r['vps']:6.1f} [{r['q1']:.2f},{r['q3']:.2f}] "
              f"mean={r['vps_mean']:6.1f} zero_indeg={r['zero_indegree']} "
              f"({time.perf_counter() - t0:5.1f}s)", flush=True)
        res["rows"].append(dict(mode=tag, seed=seed,
                                edges=int((Winf > 0).sum()),
                                zero_indegree=r["zero_indegree"],
                                vps=round(r["vps"], 1),
                                q1=round(r["q1"], 2), q3=round(r["q3"], 2),
                                vps_mean=round(r["vps_mean"], 1)))

    add("scng", Wtrue)
    base = res["rows"][0]["vps"]
    for k in range(DRAWS):
        add("zcng", perturbed(Wtrue, "z", 2740 + k), 2740 + k)
        add("jcng", perturbed(Wtrue, "j", 2740 + k), 2740 + k)
    for key in ("zcng", "jcng"):
        vs = [r["vps"] for r in res["rows"] if r["mode"] == key]
        res[f"{key}_retention"] = [round(v / base, 4) for v in vs]
        res[f"{key}_vps_min"] = min(vs)
        res[f"{key}_vps_max"] = max(vs)
    return res


if __name__ == "__main__":
    out = {"protocol": "Dec-8 authoritative estimator: fit 10k/val 4k, "
                       "lambda 1e-1..1e-10 half-decades, selection and test "
                       "VPS without window scaling, 20 test starts, cap 600",
           "draws": DRAWS, "construction":
               "uniform 2 ordered pairs without replacement, +2 non-edges "
               "(ZCNG) / -2 true edges (JCNG), seeds 2740..2744"}
    out["7"] = run(7)
    out["10"] = run(10)
    json.dump(out, open(OUT, "w"), indent=1)
    c7 = out["7"]["rows"][0]
    c10 = out["10"]["rows"][0]
    print(f"\nselfcheck N=7 truth : {c7['vps']} [{c7['q1']},{c7['q3']}] "
          "(must be 371.5 [313.25,401.5])")
    print(f"selfcheck N=10 truth: {c10['vps']} [{c10['q1']},{c10['q3']}] "
          "(must be 340.0 [326.5,374.0])")
    assert abs(c7["vps"] - 371.5) < 0.06 and abs(c7["q1"] - 313.25) < 0.06
    assert abs(c10["vps"] - 340.0) < 0.06 and abs(c10["q1"] - 326.5) < 0.06
    print("wrote", OUT)
