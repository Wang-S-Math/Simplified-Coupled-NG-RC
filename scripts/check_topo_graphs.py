"""Edge/in-degree audit of every graph the manuscript draws.

The two graph constructions in the paper differ and the captions state their
edge counts, so the numbers are worth pinning down as an artifact:

  * Table XIII ("tab:topo") dense block: the directed REGULAR graph of
    run_topo.dense_graph -- each node is assigned floor((N-1)/2) in-neighbours,
    hence E = N*floor((N-1)/2): 21, 180, 1200, 4900 at N = 7, 20, 50, 100.
  * Sec. IV.F scope rows ("tab:inferscope"): the Bernoulli(p=0.6) graph of
    run_infer_topo.dense_network at N = 7 with its archive seed -- a
    non-regular 25-edge graph -- and the seed-3 Barabasi-Albert graph
    (10 edges).

This driver imports both constructors unmodified, recomputes the statistics
and writes results/tab_topo_graph_check.json.  Run it to confirm the graph
make-up after any change to either constructor.
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import json

import numpy as np

from run_topo import dense_graph
from run_infer_topo import ba_network, dense_network


def stats(W):
    # paper convention: W[i, j] = 1 iff node j is an in-neighbour of node i,
    # so the per-node in-degree M_i is the row sum of row i
    mindeg = W.sum(axis=1)
    out = {"E": int(W.sum()),
           "indeg_min": int(mindeg.min()),
           "indeg_max": int(mindeg.max()),
           "indeg_mean": float(mindeg.mean())}
    return out


def main():
    res = {}
    # Table XIII dense block: regular floor((N-1)/2) in-degree graphs
    for N in (7, 20, 50, 100):
        res[f"dense_N{N}"] = stats(dense_graph(N))
    # Sec. IV.F scope rows: Bernoulli(0.6) dense at N=7 (archive seed) and BA(7)
    res["inferscope_dense_N7"] = stats(dense_network(7))
    ba = stats(ba_network(7))
    res["inferscope_ba_N7"] = {"E": ba["E"]}

    out = _os.path.join(_ROOT, "results", "tab_topo_graph_check.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for k, v in res.items():
        print("%-20s %s" % (k, v))
    print("wrote results/tab_topo_graph_check.json")


if __name__ == "__main__":
    main()
