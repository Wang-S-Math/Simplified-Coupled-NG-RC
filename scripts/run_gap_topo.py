# -*- coding: utf-8 -*-
"""Gap 6: two more graph families under the Table X / Fig. 17 protocol.

Table X and Fig. 17 currently hold three families: a fixed-in-degree random
directed graph (written "random, M = 2"), a Barabasi-Albert graph and a dense
random graph.  Note that the first is not Erdos-Renyi (its
degree is fixed by construction, so it cannot show what a *fluctuating* but
bounded mean degree does) and that no small-world lattice is represented,
which is the classical counterexample to "random is fine".

This script adds, under exactly the protocol of run_topo_full.py (same data
volume, same lambda rule with a validation rollout as long as the reported
horizon, same 3 000-step cap, 12 test starts, single-threaded BLAS):

  er2   Erdos-Renyi G(N, p) with p = 2/(N-1): mean in-degree 2 with Poisson
        fluctuations, so some nodes have 0 and some have 4-5 in-neighbours.
  ws    Watts-Strogatz small-world: ring lattice with two in-neighbours on each
        side, then 10% of the edges rewired.  Degree is bounded and
        *concentrated*; the point is to separate "bounded degree" from
        "random topology".

The two graphs are added to results/topo_full.json under the keys f"{N}_er2" and
f"{N}_ws", so the existing figure code can pick them up if the author decides
to extend the panel.  Nothing is written into the manuscript by this script.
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
import run_topo_full as tfull

OUT = os.path.join(_ROOT, "results")


def er_graph(N, mean_deg=2.0, seed=7):
    """Erdos-Renyi directed: every ordered pair present with p = mean_deg/(N-1)."""
    rng = np.random.default_rng(seed)
    p = mean_deg / (N - 1)
    W = (rng.random((N, N)) < p).astype(float)
    return W * (1 - np.eye(N))


def ws_graph(N, k=2, prew=0.1, seed=11):
    """Small-world variant of the Watts-Strogatz construction.

    Each node keeps its k nearest neighbours on each side of a ring; each
    directed edge is then re-anchored with probability `prew`: the target
    endpoint is kept and the source endpoint is re-anchored by drawing a new
    partner for the row (the `W[i, q] == 0` test is vacuous at that point
    because W is still all zeros, so the draw ranges over all nodes except
    the row itself and may pick an edge that is already present).  The final
    binary adjacency merges duplicate edges, so the graph has slightly fewer
    than 2*k*N edges in general (e.g. 27 for N = 7, k = 2, seed 11).  This is
    the construction behind the `N_ws` entries of results/topo_full.json;
    the manuscript describes it as a directed small-world variant.
    """
    rng = np.random.default_rng(seed)
    W = np.zeros((N, N))
    edges = []
    for i in range(N):
        for off in list(range(1, k + 1)) + list(range(-k, 0)):
            j = (i + off) % N
            if j != i:
                edges.append((i, j))
    for idx, (i, j) in enumerate(edges):
        if rng.random() < prew:
            cand = [q for q in range(N) if q != i and W[i, q] == 0]
            if cand:
                edges[idx] = (i, int(rng.choice(cand)))
    for i, j in edges:
        W[i, j] = 1.0
    return W * (1 - np.eye(N))


GEN = {"er2": er_graph, "ws": ws_graph}
_orig_make_W = tfull.make_W


def make_W(N, topo):
    if topo in GEN:
        return GEN[topo](N)
    return _orig_make_W(N, topo)


tfull.make_W = make_W

PLAN = [(N, topo) for topo in ("er2", "ws") for N in (7, 20, 50, 100)]


if __name__ == "__main__":
    path = f"{OUT}/topo_full.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    t0 = time.perf_counter()
    for N, topo in PLAN:
        if f"{N}_{topo}" in res:
            tfull.log(f"skip {N}_{topo}")
            continue
        tfull.cell(N, topo, res, path)
    tfull.log(f"done in {time.perf_counter() - t0:.0f}s")
