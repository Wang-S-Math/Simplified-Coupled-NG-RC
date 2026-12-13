# -*- coding: utf-8 -*-
"""Item 3: does the inference criterion survive on non-random topologies?

Barabasi-Albert (m = 2, hubs) and a dense network (M = N-1), same data
volume, same out-of-sample criterion, ROC-AUC and best-F1 reported.
"""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import json
import sys
import time

import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp
from run_infer import one_step_err

D, K, Q0 = 3, 3, 100
LAM = 1e-4


def ba_network(N, m=2, seed=3):
    """Barabasi-Albert preferential attachment, directed."""
    rng = np.random.default_rng(seed)
    W = np.zeros((N, N))
    targets = list(range(m))
    for i in range(m, N):
        deg = W.sum(0) + W.sum(1) + 1.0
        p = deg / deg.sum()
        chosen = rng.choice(N, size=m, replace=False, p=p)
        for j in chosen:
            W[i, j] = 1.0
    return W * (1 - np.eye(N))


def dense_network(N, p=0.6, seed=4):
    rng = np.random.default_rng(seed)
    W = (rng.random((N, N)) < p).astype(float)
    return W * (1 - np.eye(N))


def score_matrix(tr, va, N, lam=LAM):
    G = np.zeros((N, N))
    for i in range(N):
        e0, _ = one_step_err(tr, va, i, [], lam)
        for j in range(N):
            if i == j:
                continue
            e1, _ = one_step_err(tr, va, i, [j], lam)
            G[i, j] = (e0 - e1) / e0
    return G


def auc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos, neg = label, ~label
    return (ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum())


def best_f1(G, W):
    m = ~np.eye(len(W), dtype=bool)
    lab = (W > 0.01)[m]
    s = G[m]
    best = None
    for th in np.unique(s):
        p = s >= th
        tp = int((p & lab).sum()); fp = int((p & ~lab).sum()); fn = int((~p & lab).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if best is None or f1 > best[0]:
            best = (f1, th, tp, fp, fn)
    return best


def run(kind, N=7, eps=0.3, nsteps=30000):
    if kind == "ba10":
        N = 10
    W = ba_network(N) if kind.startswith("ba") else dense_network(N)
    deg = W.sum(1).astype(int)
    t0 = time.perf_counter()
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=nsteps, dt_int=0.005,
                       transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X / np.ceil(X.max() + 1)
    tr, va = X[:10000], X[10000:13000]
    G = score_matrix(tr, va, N)
    m = ~np.eye(N, dtype=bool)
    a = auc(G[m], (W > 0.01)[m])
    f1, th, tp, fp, fn = best_f1(G, W)
    return dict(kind=kind, N=N, eps=eps, in_degree=deg.tolist(),
                mean_deg=float(deg.mean()), max_deg=int(deg.max()),
                edges=int((W > 0.01).sum()), auc=float(a), f1=float(f1),
                tp=tp, fp=fp, fn=fn, t=time.perf_counter() - t0)


if __name__ == "__main__":
    rows = []
    for kind in ("ba", "dense", "ba10"):
        r = run(kind)
        rows.append(r)
        print(f"{kind:5s} N={r['N']}  in-deg mean {r['mean_deg']:.2f} max {r['max_deg']}  "
              f"edges {r['edges']}  AUC={r['auc']:.3f}  F1={r['f1']:.2f} "
              f"(TP/FP/FN={r['tp']}/{r['fp']}/{r['fn']})  {r['t']:.0f}s", flush=True)
        json.dump(rows, open(os.path.join(_ROOT, "results", "infer_topo.json"), "w"), indent=1)
    print("done")
