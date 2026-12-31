# -*- coding: utf-8 -*-
"""Unwrapped-phase negative control on the Kuramoto network, per library, OMP = 1.

AUXILIARY negative control: an earlier version of the manuscript quoted it in the
Kuramoto subsection (now Sec. IV.D); neither the current manuscript nor the
response letter quotes it any more.  Predicting the *unwrapped* phase with a
polynomial library is not an admissible test, and under it every local library
collapses to a horizon of a handful of steps, so the comparison in Table XI
would lose its meaning.  Earlier drafts gave
the collapse as three numbers without saying which library each belonged to, and
mixed quantities taken over the whole record with quantities taken over the
fitting block.  This driver recomputes the control end to end and dumps
everything the sentence needs, separately for the two windows:

  * phase span over the full record and over the fitting block (they differ:
    the design condition number and the largest quadratic feature are
    fitting-block quantities, the record span is not);
  * the largest absolute quadratic feature (fitting block and record) and the
    design condition number (fitting block, same slicing as
    run_kuramoto.raw_phase_control);
  * the closed-loop horizon of each library that participates in the control
    -- ing = ING-RC, self_lin = LCNG-RC, scng = SCNG-RC and full = CNG-RC (the
    complete local library) -- reported as median and mean over the test starts,
    with the interquartile range and the per-start values.  The earlier text
    quoted the medians of self_lin / scng / full (LCNG-RC 11.5, SCNG-RC 3.0,
    CNG-RC 5.0);
    ing (ING-RC, 10.0) is computed as the degree-zero reference point.

Protocol is verbatim run_kuramoto: fit on 10 000 samples, lambda selected on the
remaining 4 000 by validation rollouts as long as the reported horizon, median /
mean over 20 initial conditions inside the test block, 600-step cap, sampling
every 20 integration steps (Delta t = 0.02).  Two lambda-selection conventions
are computed so the reported numbers can be tied to the convention in use:

  sel_none  lambda selected with the validation-window normalisation
            (scale=None) and reported with the fitting-block scale
            S_fit = std(fit block) -- the earlier convention, which the
            auxiliary run_kuramoto_final.py still uses;
  sel_fit   both steps use the fitting-block scale -- the convention of
            run_kuramoto_mean.py, i.e. the one behind the published Table XI
            Kuramoto row, and as in the original run_kuramoto control.

The two agree to the reported precision here, which is why the control is
insensitive to the choice.  BLAS/OMP threads are pinned to 1 before numpy is
imported, so the runs are bit-reproducible.

Writes results/rawphase_control.json.  Nothing is written into the manuscript by
this script.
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

# Pin the BLAS thread count before numpy is imported (see the docstring); this
# must happen before the first numpy import anywhere in the process, which is
# why it sits here rather than further down.
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    _os.environ[_k] = "1"

import json

import numpy as np

from scngrc import core, exp
import run_kuramoto as RK

OUT = _os.path.join(_ROOT, "results", "rawphase_control.json")
KINDS = ("ing", "self_lin", "scng", "full")


def fit_raw(th, cc, kind, sel_scale="none"):
    """run_kuramoto.fit_eval with the predicted state reduced to d = 1.

    d = 1 means the unwrapped phase itself, which is exactly the inadmissible
    test the control is about.  `sel_scale` selects the lambda-scoring
    convention, "none" (window std) or "fit" (fitting-block std); the reported
    test statistic always uses the fitting-block scale S_fit.
    """
    X = th
    tr, va, te = X[:RK.NT], X[RK.NT:RK.NT + RK.NV], X[RK.NT + RK.NV:]
    vs = np.arange(200, len(va) - RK.CAP - 400, 200)
    tv = np.stack([va[s:s + RK.CAP] for s in vs], axis=1)
    ts = np.linspace(5, len(te) - RK.CAP - 5, RK.NST).astype(int)
    tt = np.stack([te[s:s + RK.CAP] for s in ts], axis=1)

    ds = exp.build_node_design(tr, cc, kind, 1, RK.K)
    bank, iil, jjl, Gs, Bs, nfs = [], [], [], [], [], []
    for i in range(RK.N):
        Fi, ii, jj = ds[i]
        G, B = exp.gram_bank(Fi[RK.Q0:-1], tr[RK.Q0 + 1:, i:i + 1])
        bank.append(exp.solve_all(G, B, RK.LAMS, mode="eig"))
        iil.append(ii); jjl.append(jj); Gs.append(G); Bs.append(B); nfs.append(Fi.shape[1])
    best, bv = None, -1.0
    scale_fit = np.std(tr, axis=0)
    sel = None if sel_scale == "none" else scale_fit
    for lam in RK.LAMS:
        wo = [b[lam] for b in bank]
        pv = exp.rollout_multi(wo, (vs - 1), va, RK.CAP, cc, iil, jjl, 1, RK.K,
                               masks=[kind] * RK.N)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=sel)))
        if v > bv:
            bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(RK.N)]
    pt = exp.rollout_multi(wo, (ts - 1), te, RK.CAP, cc, iil, jjl, 1, RK.K,
                           masks=[kind] * RK.N)
    v = exp.vps_multi(pt, tt, 0.5, scale=scale_fit)
    return dict(kind=kind, sel_scale=sel_scale, F=float(np.mean(nfs)), lam=float(best),
                med=float(np.median(v)), mean=float(np.mean(v)),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                vals=[float(x) for x in v])


if __name__ == "__main__":
    W, om = RK.net()
    cc = [[j for j in range(RK.N) if W[i, j] > 0] for i in range(RK.N)]
    th = RK.integrate(W, om, 16000, 20)          # Delta t = 0.02 effective sampling
    tr = th[:RK.NT]
    res = {"eps": RK.EPS, "every": 20, "cap": RK.CAP, "n_test": RK.NST,
           "span_record": [float(th.min()), float(th.max())],
           "span_fit": [float(tr.min()), float(tr.max())]}
    ds = exp.build_node_design(tr, cc, "scng", 1, RK.K)
    res["feature_max_fit"] = float(max(np.abs(ds[i][0]).max() for i in range(RK.N)))
    res["cond_fit"] = float(max(np.linalg.cond(ds[i][0][RK.Q0:-1]) for i in range(RK.N)))
    ds_rec = exp.build_node_design(th, cc, "scng", 1, RK.K)
    res["feature_max_record"] = float(max(np.abs(ds_rec[i][0]).max() for i in range(RK.N)))
    for sel in ("none", "fit"):
        res["sel_" + sel] = {}
        for kind in KINDS:
            r = fit_raw(th, cc, kind, sel_scale=sel)
            res["sel_" + sel][kind] = r
            print(f"sel={sel:4s} {kind:9s} F={r['F']:7.1f} lam*={r['lam']:.0e} "
                  f"med={r['med']:6.1f} mean={r['mean']:6.1f} "
                  f"IQR=[{r['q1']:.0f},{r['q3']:.0f}]", flush=True)
    print("span record", res["span_record"], "fit", res["span_fit"], flush=True)
    print("feature max fit %.3e record %.3e cond fit %.3e"
          % (res["feature_max_fit"], res["feature_max_record"], res["cond_fit"]),
          flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    print("written", OUT)
