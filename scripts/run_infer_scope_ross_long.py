# -*- coding: utf-8 -*-
"""E8m : the Rössler row of the scope check without the rollout cap.

E8k rolled every horizon out to 2 000 steps and the Rössler records sat on
that cap (0.15-0.95 of starts reached it), so the fraction of the true-graph
horizon retained by the permissive library could not be quoted there -- the
one oscillator axis left without a readable number.

Table IX integrates 68 000 steps for the same reason.  Here the coupling
that ranks at chance (eps = 0.05, AUC 0.40-0.58 in E8k) is integrated
100 000 steps, subsampled by 2, and every horizon is rolled out to 6 000
steps with a 7 000-point validation block for the penalty sweep -- far past
any horizon the table reports, so a cap-bound median is visible as such and
not mistaken for a horizon.  Same integration seeds 0/1/2 as E8k, same
scoring block (X[10000:12000]) and lambda, so the AUCs must reproduce E8k;
they are recomputed as a cross-check.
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
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scngrc import core, exp
import run_infer_scope as S
from run_infer_scope_final import fit_score, true_cc, all_cc

OUT = f"{_ROOT}/results"
SEEDS = (0, 1, 2)
N_ROLL = 6000
EPS = 0.05


def rossler(seed):
    X = core.integrate(S.W0, eps=EPS, dt=0.01, nsteps=100000, kind="rossler",
                       dt_int=0.0025, transient=40.0, seed=seed)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::2]
    return X / np.ceil(X.max() + 1)


def one(W, X, seed):
    N_ = W.shape[0]
    m = ~np.eye(N_, dtype=bool)
    tr, va = X[:S.N_TR], X[S.N_TR:S.N_TR + S.N_VA]
    G = np.zeros((N_, N_))
    for i in range(N_):
        e0 = S.one_step_err(tr, va, i, [], S.LAM, 3)
        for j in range(N_):
            if i != j:
                G[i, j] = (e0 - S.one_step_err(tr, va, i, [j], S.LAM, 3)) / e0
    a = S.auc(G[m], (W > 0.01)[m])
    trn, van, ten = X[:10000], X[10000:17000], X[17000:]
    p_t = fit_score(trn, van, ten, true_cc(W), d=3, n_roll=N_ROLL)
    p_a = fit_score(trn, van, ten, all_cc(W), d=3, n_roll=N_ROLL)
    rec = dict(case=f"rossler_eps{EPS}_long", seed=seed, auc=a,
               vps_true=p_t["vps"], vps_all=p_a["vps"],
               cap_true=p_t["capped"], cap_all=p_a["capped"],
               ratio=p_a["vps"] / max(1e-9, p_t["vps"]), lam_t=p_t["lam"],
               lam_a=p_a["lam"])
    print(f"s{seed} AUC={a:5.3f}  VPS true={p_t['vps']:6.1f}"
          f"({p_t['capped']*100:3.0f}% capped, lam={p_t['lam']:.0e}) "
          f"all={p_a['vps']:6.1f}({p_a['capped']*100:3.0f}%) "
          f"ratio={rec['ratio']:.3f}", flush=True)
    return rec


if __name__ == "__main__":
    rows = []
    for sd in SEEDS:
        rows.append(one(S.W0, rossler(sd), sd))
        json.dump(rows, open(f"{OUT}/infer_scope_ross_long.json", "w"), indent=1)
    ra = [r["ratio"] for r in rows]
    print(f"\nAUC {min(r['auc'] for r in rows):.2f}-{max(r['auc'] for r in rows):.2f}"
          f"   ratio {min(ra):.2f}-{max(ra):.2f}   "
          f"capped true {max(r['cap_true'] for r in rows)*100:.0f}% "
          f"all {max(r['cap_all'] for r in rows)*100:.0f}%")
