# -*- coding: utf-8 -*-
"""E8h : when the criterion stops ranking, does the predictor still work?

Sec. IV.F argues that prediction needs a candidate set that *covers* the true
in-edges, not a ranking that separates them, and measures the fraction of the
horizon retained by treating every node as a candidate (1.03, 0.94, 0.92, 0.73
at N = 7, 10, 20, 50 on the Lorenz network).  E8f finds cases where the ranking
fails --- the coupling families of Table VIII, the R"osslner network at the
stronger coupling, Kuramoto.  Those are exactly the cases where the argument
should pay off, so the same check is run on them: for each dataset, the
horizon under the true graph against the horizon with every node admitted, on
one protocol per row, plus the coverage that a threshold at the score's own
zero level achieves.

Cap: 600 steps, the cap of Table VIII, for every row here, since that is the
table these cases come from.  The mean is the reported statistic, as it is in
that table; the fraction of starts reaching the cap is reported alongside so a
cap-bound value is not read as a horizon.

`r` is the phase-coherence order parameter used in Table XI (Hilbert phase of
the x component), so a row here can be read against the synchronisation
diagnostics already in the paper; for Kuramoto it is the phase order
parameter of the phases themselves.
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
K, Q0 = 3, 100
N_ROLL, N_STARTS, LAM_PRED, CAP = 600, 20, 1e-8, 600


def vps_for(W, X, cc, d):
    tr, te = X[:S.N_TR], X[S.N_TR + S.N_VA:]
    ds = exp.build_node_design(tr, cc, "scng", d, K)
    wouts, iil, jjl = [], [], []
    for i in range(W.shape[0]):
        F, ii, jj = ds[i]
        G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, i * d:(i + 1) * d])
        wouts.append(core.solve_from_gram(G, B, LAM_PRED))
        iil.append(ii); jjl.append(jj)
    ts = np.linspace(2 * K + 2, len(te) - N_ROLL - 3, N_STARTS).astype(int)
    pt = exp.rollout_multi(wouts, ts, te, N_ROLL, cc, iil, jjl, d, K, cap=CAP)
    truth = np.stack([te[s + 1:s + 1 + N_ROLL] for s in ts], axis=1)
    v = exp.vps_multi(pt, truth, 0.5)
    return float(np.mean(v)), float(np.median(v)), float(np.mean(v >= CAP - 1))


def order_param(X, d=3):
    """The phase-coherence diagnostic of Table XI, applied to x_i."""
    from scipy.signal import hilbert
    x = X[:, 0::d]
    ph = np.angle(hilbert(x - x.mean(0), axis=0))
    return float(np.abs(np.exp(1j * ph).mean(axis=1)).mean())


def cc_of_list(cols):
    return [list(c) for c in cols]


def run(tag, W, X, d, extra=None, score_tag=None, r=None):
    m = ~np.eye(W.shape[0], dtype=bool)
    lab = (W > 0.01) & m
    true_cc = cc_of_list([np.nonzero(lab[i])[0] for i in range(W.shape[0])])
    all_cc = cc_of_list([np.nonzero(m[i])[0] for i in range(W.shape[0])])
    tv, tmed, tc = vps_for(W, X, true_cc, d)
    av, amed, ac = vps_for(W, X, all_cc, d)
    # coverage achieved by the score at its own zero level (no tuning)
    G = np.load(f"{OUT}/scopeG_{score_tag or tag}_lam1e-04.npy")
    pred = (G > 0) & m
    cov = float((pred & lab).sum() / max(1, lab.sum()))
    cov_cc = cc_of_list([np.nonzero(pred[i])[0] for i in range(W.shape[0])])
    cv, cmed, cc_ = vps_for(W, X, cov_cc, d)
    row = dict(case=tag, d=d, vps_true=tv, vps_true_med=tmed, vps_all=av,
               vps_all_med=amed, ratio=av / max(1e-9, tv),
               cap_true=tc, cap_all=ac, cov_at_zero=cov, vps_thresh=cv,
               cap_thresh=cc_, r=r if r is not None else order_param(X, d),
               n_edges=int(lab.sum()), n_all=int(m.sum()), **dict(extra or {}))
    print(f"{tag:24s} VPS true={tv:7.1f} (cap {tc*100:4.0f}%)  "
          f"all-cand={av:7.1f} (cap {ac*100:4.0f}%)  ratio={row['ratio']:.2f}  "
          f"cov@g>0={cov:.2f} -> VPS {cv:7.1f} (cap {cc_*100:.0f}%)  "
          f"r={row['r']:.2f}", flush=True)
    return row


if __name__ == "__main__":
    rows = []
    print("--- control: the paper's own coupling at the baseline strength ---",
          flush=True)
    _, X = S.lorenz(eps=0.30)
    rows.append(run("lorenz_eps0.30", S.W0, X, 3, score_tag="lorenz_eps0.3",
                    extra=dict(axis="control", eps=0.30)))

    print('--- Rossler network at the two couplings of Table IX ---', flush=True)
    for eps in (0.02, 0.05):
        rows.append(run(f"rossler_eps{eps}", S.W0, S.rossler(eps), 3,
                        extra=dict(axis="oscillator", kind="rossler", eps=eps)))

    print("--- coupling families of Table VIII (matched strength 0.2) ---", flush=True)
    for name, nl in (("diffusive", 0), ("quad_diffusive", 1), ("multiplicative", 4),
                     ("cubic", 6), ("saturating_tanh", 7)):
        eps, X = S.lorenz(matched=0.2, nl=nl)
        rows.append(run(f"fam_{name}", S.W0, X, 3,
                        extra=dict(axis="coupling", family=name, eps=eps)))

    print("--- Kuramoto, (sin,cos) coordinates, d = 2 ---", flush=True)
    Ek, r = S.kuramoto()
    rows.append(run("kuramoto", S.W0, Ek, 2, dict(axis="oscillator",
                                                  kind="kuramoto"), r=r))

    json.dump(rows, open(f"{OUT}/infer_scope_horizon.json", "w"), indent=1)
    print("done")
