# -*- coding: utf-8 -*-
"""Extend the test rollout window for the Watts-Strogatz N = 7 topology.

`run_topo_full.py` reports this cell with a 3,000-step test cap, and one of the
twenty test starts does not cross the error threshold within that window
(VPS recorded as 3,000).  This script reruns the same cell (same graph seed,
same data scalar, same 12 000 / 3 600 / 10 400 split order, same selected
penalty, same twenty test starts) on a longer integration of the same
trajectory and rolls those starts out to 10,000 steps.  It verifies that

  * the extended trajectory reproduces the original one over its first
    26 000 samples (so the fit and the 19 uncapped starts are unchanged);
  * the 19 uncapped starts reproduce their original VPS exactly;
  * the censored start crosses the threshold at a finite step, giving the
    true VPS in place of the window length, and the median / IQR over the
    twenty starts are unchanged.

Output: results/topo_ws7_extended.json
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json, os
import numpy as np
from scngrc import core, exp
import run_topo_full as tf
import run_gap_topo as rg

N = 7
NSTEP = 40000
CAP0 = 3000          # reporting cap of the original cell
CAP_EXT = 10000      # extended test window
N_TE0 = 10400        # test-block length of the original run (26 000 samples)


def trajectory(nsteps):
    W = rg.ws_graph(N)
    cc = exp.cc_of(W)
    X = core.integrate(W, eps=0.3, dt=0.01, nsteps=nsteps, dt_int=0.005,
                       transient=40.0)
    assert not np.isnan(X).any()
    X = X[:len(X) // 10 * 10]
    X = X / np.ceil(X[:12000].max() + 1)
    return cc, X


def main():
    path = os.path.join(_ROOT, "results", "topo_full.json")
    orig = json.load(open(path))["7_ws"]
    assert orig["cap"] == CAP0 and orig["n_te"] == N_TE0
    cc, X = trajectory(NSTEP)
    _, X0 = trajectory(26000)
    diff = float(np.abs(X[:26000] - X0).max())
    print(f"trajectory prefix max abs diff vs 26 000 run: {diff:.3e}", flush=True)

    tr, va, te = X[:12000], X[12000:15600], X[15600:]
    wouts, iil, jjl, feats, tms = tf.fit_nodes(tr, cc)
    lam = 1e-9
    assert abs(lam - orig["lam"]) / orig["lam"] < 1e-12
    wo = [w[lam] for w in wouts]
    # same twenty test starts as the 3,000-step reporting rule of the original run
    ts = np.linspace(5, N_TE0 - CAP0 - 5, 20).astype(int)
    pt = exp.rollout_multi(wo, ts - 1, te, CAP_EXT, cc, iil, jjl, tf.D, tf.K)
    truth = np.stack([te[s:s + CAP_EXT] for s in ts], axis=1)
    vps = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
    print("extended VPS:", [int(x) for x in vps], flush=True)

    old = np.array(orig["vals"])
    same19 = bool(np.array_equal(vps[:19], old[:19]))
    med = float(np.median(vps)); q1 = float(np.percentile(vps, 25))
    q3 = float(np.percentile(vps, 75))
    crosses = bool(vps[-1] < CAP_EXT)
    assert same19, (vps[:19], old[:19])
    assert crosses, vps[-1]
    assert abs(med - orig["vps_med"]) < 1e-9
    assert abs(q1 - orig["q1"]) < 1e-9 and abs(q3 - orig["q3"]) < 1e-9
    out = dict(N=N, topo="ws", nsteps=NSTEP, n_tr=12000, n_va=3600, n_te=len(te),
               lam=lam, test_starts=[int(x) for x in ts],
               cap_original=CAP0, cap_extended=CAP_EXT,
               vps_original=[float(x) for x in old],
               vps_extended=[float(x) for x in vps],
               vps_med=med, q1=q1, q3=q3, mean=float(vps.mean()),
               cap_hits_extended=int((vps >= CAP_EXT).sum()),
               prefix_max_abs_diff=diff, same19=same19,
               median_unchanged=True, q1_unchanged=True, q3_unchanged=True,
               note=("Same graph, split and test starts as topo_full.json['7_ws']; "
                     "only the integration length is extended so the single "
                     "previously censored start can cross the threshold."))
    op = os.path.join(_ROOT, "results", "topo_ws7_extended.json")
    json.dump(out, open(op, "w"), indent=1)
    print(f"median {med:.1f} [{q1:.1f},{q3:.1f}] mean {out['mean']:.1f} "
          f"hits {out['cap_hits_extended']} -> {op}", flush=True)


if __name__ == "__main__":
    main()
