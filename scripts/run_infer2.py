# -*- coding: utf-8 -*-
"""E8b : robustness of the inference score (noise / short data) and the
zero-in-degree case that the row-max rule of Eq.(15) cannot represent."""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp
from run_infer import one_step_err, auc, build_V

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100


def score_matrix(tr, va, N, lam=1e-4):
    G, Gi = np.zeros((N, N)), np.zeros((N, N))
    for i in range(N):
        e0o, e0i = one_step_err(tr, va, i, [], lam)
        for j in range(N):
            if i == j:
                continue
            e1o, e1i = one_step_err(tr, va, i, [j], lam)
            G[i, j] = (e0o - e1o) / e0o
            Gi[i, j] = (e0i - e1i) / e0i
    return G, Gi


def youden(G, W):
    lab = (W > 0.01)
    m = ~np.eye(len(W), dtype=bool)
    best = (None, -9)
    for rho in np.linspace(-0.05, 0.6, 66):
        p = (G >= rho) & m
        tp = (p & lab & m).sum(); fp = (p & ~lab & m).sum()
        fn = (~p & lab & m).sum(); tn = (~p & ~lab & m).sum()
        tpr = tp / max(1, tp + fn); fpr = fp / max(1, fp + tn)
        if tpr - fpr > best[1]:
            best = (dict(rho=float(rho), tp=int(tp), fp=int(fp), fn=int(fn),
                         tpr=float(tpr), fpr=float(fpr)), tpr - fpr)
    return best[0]


def noise_robust():
    W, Xtr, _ = exp.load_repo(10)
    rng = np.random.default_rng(5)
    sd = Xtr.std(0)
    rows = []
    for sig in (0.0, 0.02, 0.05, 0.10, 0.20):
        for n_tr in (10000, 2000):
            X = Xtr + rng.normal(0, 1, Xtr.shape) * sd * sig
            tr, va = X[:n_tr], X[n_tr:n_tr + 2000]
            G, Gi = score_matrix(tr, va, 10)
            m = ~np.eye(10, dtype=bool)
            a_o = auc(G[m], (W > 0.01)[m]); a_i = auc(Gi[m], (W > 0.01)[m])
            yo = youden(G, W)
            rows.append(dict(sig=sig, n_tr=n_tr, auc_out=a_o, auc_in=a_i, **yo))
            print(f"sig={sig:.2f} n_tr={n_tr:5d}  AUC_out={a_o:.3f} AUC_in={a_i:.3f}"
                  f"  @rho={yo['rho']:.2f} TP/FP/FN={yo['tp']}/{yo['fp']}/{yo['fn']}",
                  flush=True)
    return rows


def zero_indegree():
    """Node 5 gets no in-neighbour: Eq.(15) row-max forces at least one edge."""
    W0 = exp.load_repo(7)[0]
    W = W0.copy()
    W[5, :] = 0.0                     # node 5 has no incoming edge
    X = core.integrate(W, eps=0.3, dt=0.01, nsteps=25000, dt_int=0.005,
                       transient=40.0)
    X = X / np.ceil(np.max(X) + 1)
    tr, va = X[:12000], X[12000:15000]
    G, Gi = score_matrix(tr, va, 7)
    lab = W > 0.01
    m = ~np.eye(7, dtype=bool)
    a = auc(G[m], lab[m])
    print(f"zero-in-degree network: AUC={a:.3f}")
    print("  row 5 scores:", np.round(G[5], 3))
    print("  row 5 max:", round(G[5].max(), 4), " median of true-edge scores:",
          round(np.median(G[lab]), 4))
    # row-max rule
    rm = G / np.maximum(G.max(1, keepdims=True), 1e-12)
    pred_rm = (rm >= 0.1) & m
    print("  row-max rule -> node 5 gets", int(pred_rm[5].sum()), "edge(s);",
          "true in-degree 0")
    rho = 0.5 * float(np.median(G[lab]))
    pred_abs = (G >= rho) & m
    print(f"  absolute rho={rho:.3f} -> node 5 gets {int(pred_abs[5].sum())} edge(s); "
          f"overall TP/FP/FN = {int((pred_abs&lab&m).sum())}/"
          f"{int((pred_abs&~lab&m).sum())}/{int(((~pred_abs)&lab&m).sum())}")
    return dict(G=G.tolist(), W=W.tolist(), auc=a, rho=rho)


if __name__ == "__main__":
    res = {}
    res["noise"] = noise_robust()
    res["zero_indeg"] = zero_indegree()
    json.dump(res, open(f"{OUT}/infer_robust.json", "w"), indent=1)
    print("done")
