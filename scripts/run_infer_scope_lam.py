# -*- coding: utf-8 -*-
"""E8j : is the AUC of the scope runs stable, or an artefact of one penalty?

Two confounds have to be excluded before a family AUC can be quoted:

  (1) The criterion is lambda-sensitive on the Lorenz baseline.  On THIS scan
      the baseline_repo record reads AUC 1.00 at 1e-4 and 1e-3 and 1e-6, 0.62 at
      1e-5 and 0.33 at 1e-2 -- non-monotone, not a one-sided falloff (an earlier
      manuscript note quoting "0.41 at 1e-6, 0.33 at 1e-3" could not be traced to
      any deposited run and was removed; see the r107 ledger).  A single-lambda
      AUC on a different system could therefore be a property of the penalty, so
      every case is scored over the same penalty range;
  (2) each record is normalised by ceil(max + 1), so two nearly identical runs
      whose maxima straddle an integer carry a different feature scale, and at
      a fixed lambda a different scale is a different effective penalty.  The
      diffusive family at the matched strength is the case in point: eps 1.115
      gives AUC 0.90, eps 1.1185 gives 0.55.  Re-scoring both over lambda shows
      whether that gap is dynamics or normalisation.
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

OUT = f"{_ROOT}/results"
LAMS = [10.0 ** e for e in (-2, -3, -4, -5, -6)]


def score_matrix(tr, va, W, d, lam):
    N_ = W.shape[0]
    G = np.zeros((N_, N_))
    for i in range(N_):
        e0 = S.one_step_err(tr, va, i, [], lam, d)
        for j in range(N_):
            if i != j:
                G[i, j] = (e0 - S.one_step_err(tr, va, i, [j], lam, d)) / e0
    return G


def case(tag, W, X, d, scale=None, extra=None):
    N_ = W.shape[0]
    m = ~np.eye(N_, dtype=bool)
    lab = (W > 0.01)[m]
    if scale is not None:
        X = X / scale
    tr, va = X[:S.N_TR], X[S.N_TR:S.N_TR + S.N_VA]
    rec = dict(case=tag, d=d, scale=float(np.ceil(X.max() + 1)),
               max=float(X.max()), **(extra or {}))
    line = f"{tag:22s} max={X.max():6.3f} "
    for lam in LAMS:
        G = score_matrix(tr, va, W, d, lam)
        a = S.auc(G[m], lab)
        rec[f"auc_{lam:.0e}"] = a
        line += f"{lam:.0e}:{a:5.3f} "
    print(line, flush=True)
    return rec


if __name__ == "__main__":
    rows = []
    print("--- penalty sensitivity of the scope cases ---", flush=True)
    rows.append(case("baseline_repo", S.W0, exp.load_repo(7)[1], 3,
                     extra=dict(axis="control", eps=0.30)))

    _, Xb = S.lorenz(eps=0.30)
    rows.append(case("diffuse_eps0.30", S.W0, Xb, 3, extra=dict(axis="strength",
                                                                eps=0.30)))
    for eps in (0.90, 1.115):
        _, X = S.lorenz(eps=eps)
        rows.append(case(f"diffuse_eps{eps}", S.W0, X, 3,
                         extra=dict(axis="strength", eps=eps)))

    # the matched-strength diffusive record, re-scored and also re-normalised on
    # a fixed scale to separate dynamics from the ceil(max+1) jump
    eps_m, Xm = S.lorenz(matched=0.2, nl=0)
    rows.append(case("fam_diffusive", S.W0, Xm, 3,
                     extra=dict(axis="coupling", family="diffusive", eps=eps_m)))
    rows.append(case("fam_diffusive_fx", S.W0, Xm, 3, scale=Xm.max() / 10.0,
                     extra=dict(axis="coupling", family="diffusive",
                                eps=eps_m, forced_scale=10.0)))

    for name, nl in (("quad_diffusive", 1), ("multiplicative", 4),
                     ("cubic", 6), ("saturating_tanh", 7)):
        eps, X = S.lorenz(matched=0.2, nl=nl)
        rows.append(case(f"fam_{name}", S.W0, X, 3,
                         extra=dict(axis="coupling", family=name, eps=eps)))

    for eps in (0.02, 0.05):
        rows.append(case(f"rossler_eps{eps}", S.W0, S.rossler(eps), 3,
                         extra=dict(axis="oscillator", kind="rossler", eps=eps)))

    Ek, rk = S.kuramoto(n_store=17000)
    rows.append(case("kuramoto", S.W0, Ek, 2,
                     extra=dict(axis="oscillator", kind="kuramoto", r=rk)))

    json.dump(rows, open(f"{OUT}/infer_scope_lam.json", "w"), indent=1)
    print("done")
