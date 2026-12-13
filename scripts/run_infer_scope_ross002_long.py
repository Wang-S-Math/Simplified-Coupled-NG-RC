# -*- coding: utf-8 -*-
"""E8r : the R"osslner row of the scope table at eps = 0.02, off the cap.

E8k integrated 40 000 steps and rolled out to 2 000, at which both R"osslner
horizons sit on the cap; E8m removed the cap for the eps = 0.05 record only,
which is the row the scope table cites.  With the eps = 0.05 row withdrawn from
the table, the oscillator axis must not rest on a censored horizon, so the same
E8m protocol is applied to eps = 0.02: integrate 100 000 steps (subsampled by 2,
dt_eff = 0.02), score the criterion on X[10000:12000] at lambda = 1e-4 as in
point (i), report the coverage of the positive-score rule, and roll both
horizons out to 6 000 steps with the 7 000-point validation block the penalty
sweep needs.

The AUC is recomputed here on the longer record; it is printed next to E8k's
value for the same seed so the two records can be compared -- they are different
trajectories (40 000 vs 100 000 integration steps), not a protocol change, and
the table cites this run.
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
EPS = 0.02
E8K_AUC = {0: 0.7957559681697612, 1: 0.6047745358090185, 2: 0.5225464190981433}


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
    lab = (W > 0.01) & m
    tr, va = X[:S.N_TR], X[S.N_TR:S.N_TR + S.N_VA]
    G = np.zeros((N_, N_))
    for i in range(N_):
        e0 = S.one_step_err(tr, va, i, [], S.LAM, 3)
        for j in range(N_):
            if i != j:
                G[i, j] = (e0 - S.one_step_err(tr, va, i, [j], S.LAM, 3)) / e0
    a = S.auc(G[m], lab[m])
    cov = float((((G > 0) & m) & lab).sum() / max(1, lab.sum()))
    trn, van, ten = X[:10000], X[10000:17000], X[17000:]
    p_t = fit_score(trn, van, ten, true_cc(W), d=3, n_roll=N_ROLL)
    p_a = fit_score(trn, van, ten, all_cc(W), d=3, n_roll=N_ROLL)
    rec = dict(case=f"rossler_eps{EPS}_long", seed=seed, auc=a, auc_e8k=E8K_AUC[seed],
               cov_at_zero=cov, vps_true=p_t["vps"], vps_all=p_a["vps"],
               cap_true=p_t["capped"], cap_all=p_a["capped"],
               ratio=p_a["vps"] / max(1e-9, p_t["vps"]), lam_t=p_t["lam"],
               lam_a=p_a["lam"])
    print(f"s{seed} AUC={a:5.3f} (E8k {E8K_AUC[seed]:.3f}) cov={cov:4.2f}  "
          f"VPS true={p_t['vps']:6.1f}({p_t['capped']*100:3.0f}% capped, "
          f"lam={p_t['lam']:.0e}) all={p_a['vps']:6.1f}({p_a['capped']*100:3.0f}%) "
          f"ratio={rec['ratio']:.3f}", flush=True)
    return rec


if __name__ == "__main__":
    rows = []
    for sd in SEEDS:
        rows.append(one(S.W0, rossler(sd), sd))
        json.dump(rows, open(f"{OUT}/infer_scope_ross002_long.json", "w"), indent=1)
    ra = [r["ratio"] for r in rows]
    print(f"\nAUC {min(r['auc'] for r in rows):.2f}-{max(r['auc'] for r in rows):.2f}"
          f"   cov {min(r['cov_at_zero'] for r in rows):.2f}-"
          f"{max(r['cov_at_zero'] for r in rows):.2f}"
          f"   ratio {min(ra):.2f}-{max(ra):.2f}   "
          f"capped true {max(r['cap_true'] for r in rows)*100:.0f}% "
          f"all {max(r['cap_all'] for r in rows)*100:.0f}%")
