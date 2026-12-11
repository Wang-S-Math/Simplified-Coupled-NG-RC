# -*- coding: utf-8 -*-
"""Inference with the two pruning strategies, on Lorenz and on Rössler.

  SCNG     : candidates enter the feature space as *products* with the target
             variables (the manuscript's Eq. 15 score).
  self_lin : candidates enter only through their *linear* block, no cross terms.

The score is the same in both cases -- the relative reduction of the one-step
prediction error when candidate j is added -- so the comparison isolates the
feature space.  Reported: ROC-AUC over all N(N-1) ordered pairs, and the
confusion matrix at the Youden-optimal threshold.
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
import sys, os, json, time
import numpy as np
sys.path.insert(0, _ROOT)
from scngrc import core, exp
from run_infer import auc

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
MASKS = ["scng", "self_lin"]


def build_V(X, i, neigh, d=3, k=3):
    cols = [np.roll(X[:, i * d:(i + 1) * d], s, axis=0) for s in range(k)]
    for j in neigh:
        cols += [np.roll(X[:, j * d:(j + 1) * d], s, axis=0) for s in range(k)]
    return np.concatenate(cols, axis=1)


def one_step_err(tr, va, i, neigh, lam, mask):
    Vtr, Vva = build_V(tr, i, neigh), build_V(va, i, neigh)
    m = len(neigh)
    Ftr = core.design(Vtr, mask, D, K, m)
    Fva = core.design(Vva, mask, D, K, m)
    ytr = tr[Q0 + 1:, i * D:(i + 1) * D]
    yva = va[Q0 + 1:, i * D:(i + 1) * D]
    G, B = exp.gram_bank(Ftr[Q0:-1], ytr)
    w = core.solve_from_gram(G, B, lam)
    pr = Fva[Q0:-1] @ w.T
    sd = yva.std(0)
    return (float(np.mean(((pr - yva) / sd) ** 2)),
            float(np.mean(((Ftr[Q0:-1] @ w.T - ytr) / ytr.std(0)) ** 2)))


def score(tr, va, N, mask, lam=1e-4):
    G = np.zeros((N, N))
    for i in range(N):
        e0, _ = one_step_err(tr, va, i, [], lam, mask)
        for j in range(N):
            if i == j:
                continue
            e1, _ = one_step_err(tr, va, i, [j], lam, mask)
            G[i, j] = (e0 - e1) / e0
    return G


def youden(G, W):
    lab = (W > 0.01)
    m = ~np.eye(len(W), dtype=bool)
    best = (None, -9)
    for rho in np.linspace(-0.05, 0.9, 96):
        p = (G >= rho) & m
        tp = int((p & lab & m).sum()); fp = int((p & ~lab & m).sum())
        fn = int((~p & lab & m).sum()); tn = int((~p & ~lab & m).sum())
        tpr = tp / max(1, tp + fn); fpr = fp / max(1, fp + tn)
        if tpr - fpr > best[1]:
            prec = tp / max(1, tp + fp); rec = tpr
            f1 = 2 * prec * rec / max(1e-12, prec + rec)
            best = (dict(rho=float(rho), TP=tp, FP=fp, FN=fn, F1=f1), tpr - fpr)
    return best[0]


def load_rossler(eps=0.03, seed=5):
    W = core.random_digraph(7, 2, seed=seed)
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=70000, kind="rossler",
                       dt_int=0.0025, transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::2]
    X = X / np.ceil(X.max() + 1)
    return W, X[:10000], X[10000:13000]


CASES = [("Lorenz N=7", lambda: exp.load_repo(7)),
         ("Lorenz N=10", lambda: exp.load_repo(10)),
         ("Rössler N=7, eps=0.03", load_rossler)]


if __name__ == "__main__":
    rows = []
    for name, loader in CASES:
        W, Xtr, _ = loader()
        N = W.shape[0]
        m = ~np.eye(N, dtype=bool)
        lab = (W > 0.01)[m]
        for mask in MASKS:
            tr, va = Xtr[:10000], Xtr[10000:13000]
            t0 = time.perf_counter()
            G = score(tr, va, N, mask)
            dt = time.perf_counter() - t0
            a = auc(G[m], lab)
            yo = youden(G, W)
            # effective feature count when one candidate is present
            nf = core.design(np.zeros((1, 2 * D * K)), mask, D, K, 1).shape[1]
            rows.append(dict(system=name, mask=mask, N=N, auc=a, nfeat=nf,
                             cost=dt, **yo))
            print(f"{name:22s} {mask:9s} F(self+1)={nf:4d}  AUC={a:.3f}  "
                  f"@rho={yo['rho']:.2f}: TP/FP/FN={yo['TP']}/{yo['FP']}/{yo['FN']} "
                  f"F1={yo['F1']:.2f}  ({dt:.1f}s)", flush=True)
    json.dump(rows, open(f"{OUT}/infer_compare.json", "w"), indent=1)
    print("done")
