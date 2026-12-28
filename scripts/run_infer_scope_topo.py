# -*- coding: utf-8 -*-
"""E8l : the third axis of the scope question -- graphs other than the random one.

E8k settled the oscillator and coupling-law axes: outside the baseline the
ranking degrades while the permissive covering largely survives.  What was
never measured is the graph axis in the same terms -- run_infer_topo.py
scored the criterion on a Barabasi-Albert and a dense graph but stopped at
AUC and F1, so the covering question (does a permissive candidate set still
keep the horizon when the inferred graph is wrong on a non-random topology?)
had no number there.

This script reruns the two graphs of run_infer_topo.py (same generators, same
seeds) with the E8k harness: three integration seeds per graph, out-of-sample
AUC, the row-maximum rule at rho = 0.10 as an inference (edge counts against
the truth), and the three horizons that matter -- true graph, the graph the
rule infers, and the permissive all-candidate library -- rolled out to 2 000
steps.  The record is built exactly as in E8k (integrate 40 000, keep every
second sample, normalise) so the rows are comparable to the oscillator and
coupling tables.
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
from run_infer_topo import ba_network, dense_network

OUT = f"{_ROOT}/results"
SEEDS = (0, 1, 2)
N_ROLL = 2000
RHO = 0.10


def record(W, eps=0.30, seed=0, nsteps=40000):
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=nsteps, dt_int=0.005,
                       transient=40.0, seed=seed)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::2]
    return X / np.ceil(X[:10000].max() + 1)   # r420: fitting-block scalar


def cc_rho(G):
    """Row-maximum rule of Eq. (15): every row keeps every score within RHO of
    its own maximum -- so a source node is forced one edge whatever it says."""
    N_ = G.shape[0]
    out = []
    for i in range(N_):
        vals = [j for j in range(N_) if j != i]
        mx = max(G[i, j] for j in vals)
        out.append([j for j in vals if G[i, j] >= RHO * mx])
    return out


def row(W, tag, seed):
    N_ = W.shape[0]
    m = ~np.eye(N_, dtype=bool)
    lab = (W > 0.01) & m
    X = record(W, seed=seed)
    tr, va = X[:S.N_TR], X[S.N_TR:S.N_TR + S.N_VA]
    G = np.zeros((N_, N_))
    for i in range(N_):
        e0 = S.one_step_err(tr, va, i, [], S.LAM, 3)
        for j in range(N_):
            if i != j:
                G[i, j] = (e0 - S.one_step_err(tr, va, i, [j], S.LAM, 3)) / e0
    a = S.auc(G[m], (W > 0.01)[m])
    inf = cc_rho(G)
    truth = true_cc(W)
    fp = sum(len(set(inf[i]) - set(truth[i])) for i in range(N_))
    fn = sum(len(set(truth[i]) - set(inf[i])) for i in range(N_))
    trn, van, ten = X[:10000], X[10000:13000], X[13000:]
    p_t = fit_score(trn, van, ten, truth, d=3, n_roll=N_ROLL)
    p_i = fit_score(trn, van, ten, inf, d=3, n_roll=N_ROLL)
    p_a = fit_score(trn, van, ten, all_cc(W), d=3, n_roll=N_ROLL)
    rec = dict(case=tag, seed=seed, auc=a, rho_fp=int(fp), rho_fn=int(fn),
               edges_true=int(lab.sum()), edges_inferred=int(sum(map(len, inf))),
               vps_true=p_t["vps"], vps_infer=p_i["vps"], vps_all=p_a["vps"],
               cap_true=p_t["capped"], cap_infer=p_i["capped"],
               cap_all=p_a["capped"],
               ratio_infer=p_i["vps"] / max(1e-9, p_t["vps"]),
               ratio_all=p_a["vps"] / max(1e-9, p_t["vps"]))
    print(f"{tag:10s} s{seed} AUC={a:5.3f}  rho: FP={fp} FN={fn} "
          f"({rec['edges_inferred']}/{rec['edges_true']} edges)  "
          f"VPS true={p_t['vps']:6.1f}({p_t['capped']*100:3.0f}%) "
          f"infer={p_i['vps']:6.1f}({p_i['capped']*100:3.0f}%) "
          f"all={p_a['vps']:6.1f}({p_a['capped']*100:3.0f}%)  "
          f"ratios {rec['ratio_infer']:.2f} / {rec['ratio_all']:.2f}",
          flush=True)
    return rec


if __name__ == "__main__":
    rows = []
    graphs = (("ba7", ba_network(7)), ("ba10", ba_network(10)),
              ("dense7", dense_network(7)))
    for tag, W in graphs:
        for sd in SEEDS:
            rows.append(row(W, tag, sd))
            json.dump(rows, open(f"{OUT}/infer_scope_topo.json", "w"), indent=1)

    print("\n--- summary over seeds ---", flush=True)
    by = {}
    for r in rows:
        by.setdefault(r["case"], []).append(r)
    for k, v in by.items():
        print(f"{k:8s} AUC {min(x['auc'] for x in v):.2f}-"
              f"{max(x['auc'] for x in v):.2f}   "
              f"FP {min(x['rho_fp'] for x in v)}-{max(x['rho_fp'] for x in v)} "
              f"FN {min(x['rho_fn'] for x in v)}-{max(x['rho_fn'] for x in v)}   "
              f"ratio_infer {min(x['ratio_infer'] for x in v):.2f}-"
              f"{max(x['ratio_infer'] for x in v):.2f}   "
              f"ratio_all {min(x['ratio_all'] for x in v):.2f}-"
              f"{max(x['ratio_all'] for x in v):.2f}   "
              f"capped true {max(x['cap_true'] for x in v)*100:.0f}%")
