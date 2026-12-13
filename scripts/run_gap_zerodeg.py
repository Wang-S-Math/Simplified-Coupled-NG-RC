# -*- coding: utf-8 -*-
"""Gap 3: positive test of the inference criterion on *source* nodes.

The manuscript claims (Sec. IV.H, point (i)) that "for a node with no
in-neighbour every g_ij is negative (between -0.09 and -0.21), so that the
absolute threshold correctly returns an empty row where the row-maximum rule
forces one or two spurious edges".  That statement was produced on a
synthetic Barabasi-Albert network, not on a dataset the paper actually uses.

Here it is checked on the deposited records themselves: llzc20 has two nodes
with zero in-degree and llzc50 has four.  For every such node we compute the
out-of-sample score row g_i. and report
  * min / max of the row (is it negative everywhere?),
  * what an absolute threshold at the FPR<=5% level returns (empty row?),
  * what the row-maximum rule of Eq.(17) returns (how many forced edges?),
  * the same numbers for a control node that does have in-neighbours, so the
    reader can see the rule's behaviour is specific to sources.

Fit block = first 10 000 samples of the training record, validation block =
the next 3 000 (the split used by run_infer.py / TABLE XII).

Output: results/gap_zerodeg.json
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
LAM = 1e-4                      # the penalty every inference number in the paper uses
N_TR, N_VA = 10000, 3000


def design(tr, i, neigh):
    """(F, nfeat) of the SCNG library for node i with the given candidates."""
    cols = [np.roll(tr[:, i * D:(i + 1) * D], s, axis=0) for s in range(K)]
    for j in neigh:
        cols += [np.roll(tr[:, j * D:(j + 1) * D], s, axis=0) for s in range(K)]
    V = np.concatenate(cols, axis=1)
    m = len(neigh)
    ii, jj = core.index_pairs(m, D, K, "scng")
    return core.design(V, "scng", D, K, m), ii, jj


def err_pair(tr, va, i, neigh):
    """(out-of-sample, in-sample) one-step mean squared error, normalised."""
    m = len(neigh)
    Ftr, _, _ = design(tr, i, neigh)
    Fva, _, _ = design(va, i, neigh)
    ytr = tr[Q0 + 1:, i * D:(i + 1) * D][: Ftr.shape[0] - Q0 - 1]
    yva = va[Q0 + 1:, i * D:(i + 1) * D][: Fva.shape[0] - Q0 - 1]
    G, B = exp.gram_bank(Ftr[Q0:-1], ytr)
    w = core.solve_from_gram(G, B, LAM)
    e_out = float(np.mean(((Fva[Q0:-1] @ w.T - yva) / yva.std(0)) ** 2))
    e_in = float(np.mean(((Ftr[Q0:-1] @ w.T - ytr) / ytr.std(0)) ** 2))
    return e_out, e_in


def score_row(tr, va, i, N):
    """g_ij for all j != i, out of sample and in sample."""
    e0o, e0i = err_pair(tr, va, i, [])
    go = np.full(N, np.nan)
    gi = np.full(N, np.nan)
    for j in range(N):
        if j == i:
            continue
        e1o, e1i = err_pair(tr, va, i, [j])
        go[j] = (e0o - e1o) / e0o
        gi[j] = (e0i - e1i) / e0i
    return go, gi


def rowmax_edges(g, rho):
    g = np.where(np.isnan(g), -np.inf, g)
    return int(np.sum(g >= rho * max(g.max(), 1e-12)))


def main():
    res = {}
    for N in (20, 50):
        W, tr_all, te = exp.load_repo(N)
        lab = (W > 0.01)
        indeg = lab.sum(1)
        tr, va = tr_all[:N_TR], tr_all[N_TR:N_TR + N_VA]
        src = [i for i in range(N) if indeg[i] == 0]
        ctrl = [i for i in range(N) if indeg[i] >= 2][:2]
        print(f"=== N={N}: {int(lab.sum())} edges, zero-indegree nodes {src}",
              flush=True)
        rows = []
        t0 = time.perf_counter()
        for i in src + ctrl:
            go, gi = score_row(tr, va, i, N)
            r = dict(node=i, true_indegree=int(indeg[i]),
                     true_in=[int(j) for j in np.nonzero(lab[i])[0]],
                     g_out=[None if np.isnan(x) else float(x)
                            for x in go],
                     g_in=[None if np.isnan(x) else float(x) for x in gi])
            gg = go[~np.isnan(go)]
            r.update(g_out_min=float(gg.min()), g_out_max=float(gg.max()),
                     g_out_max_excl_self=float(np.nanmax(go)),
                     all_negative=bool((gg < 0).all()),
                     g_in_max=float(np.nanmax(gi)),
                     rowmax_forced_010=rowmax_edges(go, 0.10),
                     rowmax_forced_080=rowmax_edges(go, 0.80))
            rows.append(r)
            print(f"  node {i:2d} indeg={r['true_indegree']} "
                  f"g_out in [{r['g_out_min']:+.3f},{r['g_out_max']:+.3f}] "
                  f"all_negative={r['all_negative']} "
                  f"rowmax(rho=0.1) forces {r['rowmax_forced_010']} edges "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
        res[str(N)] = dict(edges=int(lab.sum()), zero_indegree=src,
                           control=ctrl, rows=rows,
                           lam=LAM, n_tr=N_TR, n_va=N_VA,
                           seconds=time.perf_counter() - t0)
        json.dump(res, open(f"{OUT}/gap_zerodeg.json", "w"), indent=1)
    print("wrote results/gap_zerodeg.json")


if __name__ == "__main__":
    main()
