# -*- coding: utf-8 -*-
"""Validation: reproduce the baseline numbers of ref.40 with the new code."""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import sys, time, json
import numpy as np
sys.path.insert(0, _ROOT)
from scngrc import core

REPO = _ROOT


def load(N):
    d = np.load(f"{REPO}/data/llzc{N}.npz")
    W = d["arr_0"]
    X = d["arr_1"][::2]                     # every second observation
    tr = X[1000:15000]
    te = X[15000:20000]
    suo = np.ceil(np.max(tr) + 1)
    return W, tr / suo, te / suo


def cc_of(W, thr=0.01):
    return [list(np.nonzero(W[i] > thr)[0]) for i in range(W.shape[0])]


def run(N, mask, lams, n_ic=20, n_roll=1000, seed=0):
    W, Xtr, Xte = load(N)
    cc = cc_of(W)
    d, k = 3, 3
    Lg_tr = core.make_lagged(Xtr, d, k)
    Lg_te = core.make_lagged(Xte, d, k)
    T = len(Xtr)
    q0 = 100
    res = {}
    for i in range(N):
        V = np.concatenate([Lg_tr[:, i * d * k:(i + 1) * d * k]] +
                           [Lg_tr[:, j * d * k:(j + 1) * d * k] for j in cc[i]], axis=1)
        F = core.design(V, mask if mask != "ing" else "ing", d, k, len(cc[i]))
        Y = Xtr[q0 + 1:, i * d:(i + 1) * d]
        Ff = F[q0:-1]
        G, B = core.gram(Ff, Y)
        res[i] = dict(G=G, B=B, cc=cc[i])
    out = {}
    for lam in lams:
        wouts, ii, jj = [], [], []
        for i in range(N):
            w = core.solve_from_gram(res[i]["G"], res[i]["B"], lam)
            wouts.append(w)
            ii.append(core.index_pairs(len(cc[i]), d, k, "self" if mask == "ing" else mask)[0])
            jj.append(core.index_pairs(len(cc[i]), d, k, "self" if mask == "ing" else mask)[1])
        v = []
        rng = np.random.default_rng(seed)
        starts = np.linspace(2, len(Xte) - n_roll - 2, n_ic).astype(int) if n_ic > 1 else [0]
        for s in starts:
            hist = np.stack([Xte[s - q] for q in range(k)])
            pred = core.rollout(wouts, hist, n_roll, cc, ii, jj, d, k, masks=[mask]*N)
            v.append(core.vps(pred, Xte[s + 1:s + 1 + n_roll], 0.5))
        out[lam] = (np.mean(v), np.std(v), v)
    return out


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    lams = [10 ** p for p in np.arange(-1.0, -9.5, -0.5)]
    for mask in ["ing", "scng", "local_nn", "full", "self_lin"]:
        t0 = time.time()
        r = run(N, mask, lams)
        best = max(r.items(), key=lambda kv: kv[1][0])
        nf = core.n_feat("ing", 0, 3, 3) if mask == "ing" else core.n_feat(mask, int(np.mean([len(c) for c in cc_of(load(N)[0])]).round()), 3, 3)
        print(f"N={N} {mask:9s} nfeat~{nf}"
              f"  best lam={best[0]:.1e} VPS={best[1][0]:.1f}+-{best[1][1]:.1f}  ({time.time()-t0:.1f}s)")
        print("    ", {f"{k:.0e}": round(v[0], 1) for k, v in r.items()})
