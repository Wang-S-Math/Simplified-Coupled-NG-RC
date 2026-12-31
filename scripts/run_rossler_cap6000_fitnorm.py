# -*- coding: utf-8 -*-
"""Rossier ladder at a raised cap (6000 steps), FITTING-BLOCK rescaling.
Identical to run_rossler_cap6000.py except the input rescaling constant
ceil(max+1) is taken over the fitting block X[:10000] (not the whole record),
so no test-block value enters the scaling -- closes the last leakage exception.

Protocol identical to run_rossler_ladder2.py / run_topo_fill.py except:
  N_ROLL = 6000 (was 3000),
  validation = 8000 samples (was 4000), test = 16000 (was 20000),
  split tr/va/te = 10000/8000/16000 on the same 34000-sample record.
All nine libraries of Table XI are computed here for eps in {0.02, 0.05}.
The table reports the mean over the twelve test starts (`mean`; `vps` is the
same value, `median` is carried for reference).  BLAS threads are pinned to
one at the top of this driver, so the dump is reproducible bit-for-bit.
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
import os as __os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    __os.environ[_k] = "1"

import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp
from run_rossler_ladder2 import D, K, Q0
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # r420: unified 19-point grid
from run_topo_fill import cc_sets

N_ROLL = 6000
N_STARTS = 20   # r420: unified 20 test starts
N_VAL_STARTS = 3
EPS_LIST = [0.02, 0.05]
OUT = os.path.join(_ROOT, "results")

def run_eps(eps):
    W = core.random_digraph(7, 2, seed=5)
    cc = exp.cc_of(W)
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=68000, kind="rossler",
                       dt_int=0.0025, transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::2]
    X = X / np.ceil(X[:10000].max() + 1)   # FITTING-BLOCK rescaling
    tr, va, te = X[:10000], X[10000:18000], X[18000:]
    print(f"eps={eps}: tr={tr.shape} va={va.shape} te={te.shape}", flush=True)
    scale = np.std(tr, axis=0)
    ts = np.linspace(5, len(te) - N_ROLL - 5, N_STARTS).astype(int)   # r420: unified test starts
    vs = np.arange(200, len(va) - N_ROLL + 1, 200)   # r420: unified validation-start rule
    truth = np.stack([te[s:s + N_ROLL] for s in ts], axis=1)
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)

    variants = {
        "global": None, "ing": None, "self_lin": None, "scng": None,
        "full": None, "acng": None, "z": None, "j": None, "r": None,
    }
    pert = cc_sets(7, cc)
    for key in variants:
        t0 = time.perf_counter()
        if key == "global":
            F, ii, jj = exp.build_global_design(tr, D, K)
            G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, :])
            bank = exp.solve_all(G, B, LAMS, mode="eig")
            nf = float(G.shape[0])
            def rol(w, starts, src):
                return exp.rollout_global_multi(w, (starts - 1), src, N_ROLL, D, K)
        else:
            c = cc if key in ("ing", "self_lin", "scng", "full") else pert[key]
            mask = key if key in ("ing", "self_lin", "scng", "full") else "scng"
            ds = exp.build_node_design(tr, c, mask, D, K)
            bank, iil, jjl = [], [], []
            for i in range(7):
                Fi, ii, jj = ds[i]
                G, B = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
                bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
                iil.append(ii); jjl.append(jj)
            nf = float(np.mean([ds[i][0].shape[1] for i in range(7)]))
            def rol(w, starts, src):
                return exp.rollout_multi(w, (starts - 1), src, N_ROLL, c, iil, jjl,
                                         D, K, masks=[mask] * 7)
        best, bv = None, -1.0
        def w_at(lam):
            return bank[lam] if key == "global" else [b[lam] for b in bank]
        for lam_ in LAMS:
            pv = rol(w_at(lam_), vs, va)
            v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=scale)))
            if v > bv:
                bv, best = v, lam_
        pt = rol(w_at(best), ts, te)
        v = exp.vps_multi(pt, truth, 0.5, scale=scale)
        rec = dict(nfeat=nf, lam=best, val=bv, vps=float(np.mean(v)),
                   mean=float(np.mean(v)), median=float(np.median(v)),
                   q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                   vals=[float(x) for x in v])
        print(f"  eps={eps} {key:8s} F={nf:6.0f} lam={best:.0e} VPS={rec['vps']:7.1f} "
              f"[{rec['q1']:.0f},{rec['q3']:.0f}]  ({time.perf_counter()-t0:.1f}s)", flush=True)
        variants[key] = rec
    return dict(_lmax=0.0, _n_test=len(te), _cap=N_ROLL, **variants)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("0.02", "0.05"):
        eps = float(sys.argv[1])
        rec = run_eps(eps)
        tag = "%.2f" % eps
        json.dump({tag: rec}, open(os.path.join(OUT, f"rossler_cap6000_fitnorm_{tag}.json"), "w"), indent=1)
        print("wrote", f"rossler_cap6000_fitnorm_{tag}.json", flush=True)
    else:
        out = {}
        for eps in EPS_LIST:
            out["%.2f" % eps] = run_eps(eps)
            json.dump(out, open(os.path.join(OUT, "rossler_cap6000_fitnorm.json"), "w"), indent=1)
        print("done", flush=True)
