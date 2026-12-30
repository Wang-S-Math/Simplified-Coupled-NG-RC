# -*- coding: utf-8 -*-
"""Watts-Strogatz small-world N = 7 topology at a 5000-step rollout cap.

Runs ``run_topo_full.py``'s protocol on the four-neighbour, 10%-rewired
small-world graph with CAP = VAL_ROLL = 5000, so no test start is censored
by the cap; reports the order parameter, feature counts, fitting time and
VPS mean / median / IQR over twelve starts.  Writes
results/topo_ws7_cap5000.json.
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

import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp
import run_topo_full as tf
import run_gap_topo as rg

CAP = 5000
if __name__ == "__main__":
    tf.CAP = CAP; tf.VAL_ROLL = CAP
    N = 7; topo = "ws"; nsteps = 26000
    W = rg.ws_graph(N)
    cc = exp.cc_of(W)
    X = core.integrate(W, eps=0.3, dt=0.01, nsteps=nsteps, dt_int=0.005, transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[:len(X)//10*10]; X = X / np.ceil(X[:12000].max() + 1)   # r420: fitting-block scalar
    r_op = tf.order_param(X)
    tr, va, te = X[:12000], X[12000:18000], X[18000:]
    print(f"X={X.shape} te={len(te)} r={r_op:.3f}", flush=True)
    wouts, iil, jjl, feats, (t_e,t_b,t_g,t_s,t_w) = tf.fit_nodes(tr, cc)
    lam, valv, curve = tf.select_lambda(wouts, iil, jjl, cc, va, scale=np.std(tr, axis=0))
    print(f"lambda*={lam:.1e} val={valv:.1f}", flush=True)
    wo = [w[lam] for w in wouts]
    ts = np.linspace(5, len(te)-CAP-5, 20).astype(int)   # r420: unified 20 test starts
    pt = exp.rollout_multi(wo, (ts - 1), te, CAP, cc, iil, jjl, tf.D, tf.K)
    truth = np.stack([te[s:s+CAP] for s in ts], axis=1)
    vps = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
    hit = int(np.sum(vps >= CAP))
    res = dict(N=N, topo=topo, nsteps=nsteps, M_mean=float(np.mean([len(c) for c in cc])),
               M_max=int(np.max([len(c) for c in cc])), F_mean=float(np.mean(feats)),
               F_max=int(np.max(feats)), t_fit=float(t_e+t_b+t_g+t_s), t_sweep=t_w,
               r=r_op, lam=float(lam), val=valv, lam_curve=curve,
               vps=float(vps.mean()), vps_med=float(np.median(vps)),
               q1=float(np.percentile(vps,25)), q3=float(np.percentile(vps,75)),
               vals=[float(x) for x in vps], cap=CAP, cap_hits=hit,
               n_tr=12000, n_va=6000, n_te=len(te))
    print(f"VPS mean={res['vps']:.1f} q=[{res['q1']:.0f},{res['q3']:.0f}] hits={hit}/12 vals={[int(x) for x in vps]}", flush=True)
    json.dump(res, open(os.path.join(_ROOT, "results", "topo_ws7_cap5000.json"),"w"), indent=1)
