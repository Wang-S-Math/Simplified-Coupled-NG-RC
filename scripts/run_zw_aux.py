# -*- coding: utf-8 -*-
"""r303 aux: experiments replacing the G_out-specific analyses in Sec 4.5.

1. N=50 first complete coverage under the Z&W ranking: graph at K_cov(-DE),
   closed-loop VPS (replaces "254.0 steps with 491 extra edges").
2. N=10 ranking robustness of -DE: +20% Gaussian noise on the training
   block; training block shortened to 2000 samples (replaces the G_out
   sentence "AUC fell to 0.55 / 0.56").
3. Screening penalty sensitivity of -DE at N=7: AUC on a log grid
   lambda=1e-6..1e-2 (replaces the G_out lambda paragraph).
4. AUC point + node-bootstrap CI of -DE at N=7/10 (Table XIX columns).
Writes out/zw_aux.json.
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
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)

from scngrc import exp
import run_zj_table_r274 as Z
import run_zw2025_repro as ZW
from run_infer import auc
from run_auc_bootstrap import node_bootstrap

OUT = os.path.join(_ROOT, "results", "zw_aux.json")
res = {}

# ---- 1. N=50 first coverage -----------------------------------------------
N = 50
W, Xtr, Xte = exp.load_repo(N)
S = -np.array(json.load(open(os.path.join(_ROOT, "results", "zw_scores.json")))
              [str(N)]["DE"], float)
pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
vals = np.array([S[i, j] for i, j in pairs])
order = np.argsort(-vals, kind="stable")
ranks = {tuple(pairs[t]): r + 1 for r, t in enumerate(order)}
k_cov = max(ranks[(i, j)] for (i, j) in pairs if W[i, j] > 0.01)
Wk = np.zeros((N, N))
for t in order[:k_cov]:
    i, j = pairs[t]
    Wk[i, j] = 1.0
r = Z.evaluate_dec8(Wk, Xtr, Xte, N)
tp = int(sum(1 for (i, j) in pairs if Wk[i, j] > 0 and W[i, j] > 0.01))
fp = int((Wk > 0).sum()) - tp
res["n50_kcov"] = dict(k_cov=k_cov, tp=tp, fp=fp,
                       vps=round(r["vps"], 1), q1=round(r["q1"], 1),
                       q3=round(r["q3"], 1),
                       zero_indegree=r["zero_indegree"])
print("N=50 Kcov:", res["n50_kcov"], flush=True)

# ---- 2. N=10 robustness ----------------------------------------------------
N = 10
W10, Xtr10, _ = exp.load_repo(N)
tr = Xtr10[:Z.N_TR]
rng = np.random.default_rng(11)


def de_matrix(trn):
    DE = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if j != i:
                DE[i, j] = ZW.train_mse(trn, i, j)
    return DE


mask = ~np.eye(N, dtype=bool)
lab = (W10 > 0.01)
t0 = time.perf_counter()
DE_n = de_matrix(tr * (1.0 + 0.2 * rng.standard_normal(tr.shape)))
a_noisy = auc(-DE_n[mask], lab[mask])
DE_s = de_matrix(tr[:2000])
a_short = auc(-DE_s[mask], lab[mask])
res["n10_robust"] = dict(auc_noise20=round(a_noisy, 3),
                         auc_2000=round(a_short, 3),
                         t=round(time.perf_counter() - t0, 1))
print("N=10 robustness:", res["n10_robust"], flush=True)

# ---- 3. lambda sensitivity at N=7 ------------------------------------------
N = 7
W7, Xtr7, _ = exp.load_repo(N)
tr7 = Xtr7[:Z.N_TR]
mask7 = ~np.eye(N, dtype=bool)
lab7 = (W7 > 0.01)
sweep = []
for p in range(-6, -1):
    lam = 10.0 ** p
    old = ZW.LAM_SCR
    ZW.LAM_SCR = lam
    DE7 = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if j != i:
                DE7[i, j] = ZW.train_mse(tr7, i, j)
    ZW.LAM_SCR = old
    sweep.append(dict(lam=lam, auc=round(auc(-DE7[mask7], lab7[mask7]), 3)))
res["n7_lambda"] = sweep
print("N=7 lambda:", sweep, flush=True)

# ---- 4. bootstrap CIs N=7/10 ------------------------------------------------
b = {}
for N in (7, 10):
    Sx = -np.array(json.load(open(os.path.join(_ROOT, "results", "zw_scores.json")))
                   [str(N)]["DE"], float)
    Wx = np.array(json.load(open(os.path.join(_ROOT, "results", "zw_scores.json")))
                  [str(N)].get("W", np.zeros((N, N)).tolist()), float) \
        if "W" in json.load(open(os.path.join(_ROOT, "results", "zw_scores.json")))[str(N)] \
        else exp.load_repo(N)[0]
    m = ~np.eye(N, dtype=bool)
    point = auc(Sx[m], (Wx > 0.01)[m])
    lo, hi, _ = node_bootstrap(Sx, Wx)
    b[str(N)] = dict(AUC=round(point, 3), lo=round(lo, 3), hi=round(hi, 3))
res["bootstrap"] = b
print("bootstrap:", b, flush=True)

json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT, flush=True)
