# -*- coding: utf-8 -*-
"""E9c : resolve the 340.0-vs-338.5 row of tab:solvers (ridge, T2, N=10).

The stored row quotes VPS = 340.0, computed as the median over the JOINT
multi-start rollout matrix at the selected penalty, and oracle = 338.5,
computed as the median over PER-START fresh rollouts at each start's own
best penalty.  Two rollout engines on an ill-conditioned Gram differ in
last digits, so the printed pair can read oracle < VPS, which contradicts
"per-start upper bound".  This script recomputes, at the SAME selected
penalty:
  vps_joint  : median over the joint rollout (the stored 340.0),
  vps_fresh  : median over per-start fresh rollouts (same engine as oracle),
  oracle_fresh : median over per-start fresh rollouts at each start's own
                 best grid value (the stored 338.5).
Whichever pair is reported in the table then comes from ONE engine.
Single-threaded pin matches the rest of the timing discipline.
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
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, json, time
import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp

D, K, Q0 = 3, 3, 100
N, MASK = 10, "scng"
N_TR, N_ROLL, N_ST = 10000, 600, 20
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]
OUT = os.path.join(_ROOT, "results")

W, Xtr, Xte = exp.load_repo(N)
cc = exp.cc_of(W)
tr, va = Xtr[:N_TR], Xtr[N_TR:]
vs = np.arange(200, len(va) - N_ROLL, 200)
ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_ST).astype(int)
tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
tt = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)

ds = exp.build_node_design(tr, cc, MASK, D, K)
Ys = [tr[Q0 + 1:, i * D:(i + 1) * D] for i in range(N)]
iil = [ds[i][1] for i in range(N)]
jjl = [ds[i][2] for i in range(N)]


def rollout(bk, starts, hist):
    return exp.rollout_multi(bk, (starts - 1), hist, N_ROLL, cc, iil, jjl, D, K,
                             masks=[MASK] * N)


t0 = time.perf_counter()
Gr, Br = [], []
for i in range(N):
    Gi, Bi = exp.gram_bank(ds[i][0][Q0:-1], Ys[i])
    Gr.append(Gi)
    Br.append(Bi)
banks = [[core.solve_from_gram(Gr[i], Br[i], lam) for i in range(N)]
         for lam in LAMS]
t_fit = time.perf_counter() - t0

curve = [(lam, float(np.mean(exp.vps_multi(rollout(b, vs, va), tv, 0.5))))
         for b, lam in zip(banks, LAMS)]
k = int(np.argmax([c[1] for c in curve]))
lam_sel = LAMS[k]

mat = np.stack([exp.vps_multi(rollout(b, ts, Xte), tt, 0.5) for b in banks])
vps_joint = float(np.median(mat[k]))
arg = mat.argmax(axis=0)

v_fresh = np.array([exp.vps_multi(rollout(banks[k], np.array([s]), Xte),
                                  tt[:, j:j + 1], 0.5)[0]
                    for j, s in enumerate(ts)])
o_fresh = np.array([exp.vps_multi(rollout(banks[int(arg[j])], np.array([s]), Xte),
                                  tt[:, j:j + 1], 0.5)[0]
                    for j, s in enumerate(ts)])

res = dict(lam_sel=float(lam_sel), k=k,
           vps_joint=vps_joint,
           vps_fresh=float(np.median(v_fresh)),
           vps_fresh_mean=float(np.mean(v_fresh)),
           vps_fresh_q1=float(np.percentile(v_fresh, 25)),
           vps_fresh_q3=float(np.percentile(v_fresh, 75)),
           oracle_fresh=float(np.median(o_fresh)),
           t_fit_single=float(t_fit),
           vps_joint_iqr=[float(np.percentile(mat[k], 25)),
                          float(np.percentile(mat[k], 75))])
print(json.dumps(res, indent=1), flush=True)
json.dump(res, open(f"{OUT}/solver_n10_consistency.json", "w"), indent=1)
print("wrote", f"{OUT}/solver_n10_consistency.json", flush=True)
