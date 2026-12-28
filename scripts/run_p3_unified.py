# -*- coding: utf-8 -*-
"""A2 (last clause): does the cubic-feature gain of Table II survive a
train/validation/test split?

Same data, same everything, only the polynomial degree changes.  Feature
layout is identical to scngrc.core (node blocks, lag-major inside each block),
so the p=2 numbers must reproduce the ladder experiment.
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
from itertools import combinations_with_replacement

import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp

D, K, Q0 = 3, 3, 100
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # r420: 19-point grid
N_ROLL = 600
N_ST = 20


def monomials(L, Ls, deg):
    idx = np.array(list(combinations_with_replacement(range(L), deg)))
    return idx


def make_idx(L, Ls, deg, mask):
    """Index arrays for monomials of total degree 2..deg."""
    blocks = np.arange(L) // Ls
    out = []
    for g in range(2, deg + 1):
        idx = monomials(L, Ls, g)
        b = blocks[idx]
        if mask == "scng":
            keep = (b == 0).any(axis=1)
        elif mask == "self_lin":
            keep = (b == 0).all(axis=1)
        elif mask == "full":
            keep = np.ones(len(idx), bool)
        else:
            raise ValueError(mask)
        out.append(idx[keep])
    return out


def design(V, idxs):
    cols = [V]
    for idx in idxs:
        q = V[:, idx[:, 0]].copy()
        for c in range(1, idx.shape[1]):
            q *= V[:, idx[:, c]]
        cols.append(q)
    cols.append(np.ones((V.shape[0], 1)))
    return np.concatenate(cols, axis=1)


def row_feat(v, idxs):
    cols = [v]
    for idx in idxs:
        q = v[idx[:, 0]].copy()
        for c in range(1, idx.shape[1]):
            q *= v[idx[:, c]]
        cols.append(q)
    return np.concatenate(cols + [np.ones(1)])


def rollout(w, starts, src, n_steps, cc, idxs_list, d=D, k=K, cap=1e4):
    R = len(starts)
    N = len(cc)
    H = np.stack([src[starts - s] for s in range(k)], axis=1)      # (R,k,N*d)
    out = np.empty((n_steps, R, N * d))
    for t in range(n_steps):
        nxt = np.empty((R, N * d))
        for i in range(N):
            nodes = [i] + cc[i]
            # block-major layout: node block first, its k lags inside, exactly
            # as scngrc.core.local_matrix / make_lagged produce it
            V = np.concatenate([H[:, s, d * node:d * (node + 1)]
                                for node in nodes for s in range(k)], axis=1)
            idxs = idxs_list[i]
            F = np.empty((R, V.shape[1] + sum(len(x) for x in idxs) + 1))
            F[:, :V.shape[1]] = V
            c0 = V.shape[1]
            for idx in idxs:
                q = V[:, idx[:, 0]].copy()
                for c in range(1, idx.shape[1]):
                    q *= V[:, idx[:, c]]
                F[:, c0:c0 + q.shape[1]] = q
                c0 += q.shape[1]
            F[:, -1] = 1.0
            nxt[:, i * d:(i + 1) * d] = F @ w[i]
        out[t] = nxt
        H = np.concatenate([nxt[:, None, :], H[:, :-1, :]], axis=1)
    return out


def solve_all(G, B, lams):
    ev, Q = np.linalg.eigh(G)
    out = {}
    for lam in lams:
        out[lam] = (Q * (1.0 / (ev + lam))) @ (Q.T @ B)
    return out


def run(N=7, deg=2, mask="scng"):
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    tr, va, te = Xtr[:10000], Xtr[10000:14000], Xte
    Lg = {tag: core.make_lagged(X, D, K) for tag, X in
          (("tr", tr), ("va", va), ("te", te))}
    V = {tag: core.local_matrix(Lg[tag], cc, D, K) for tag in Lg}

    bank, nf, idxs_list = [], [], []
    for i in range(N):
        Ls = D * K
        L = V["tr"][i].shape[1]
        idl = make_idx(L, Ls, deg, mask)
        idxs_list.append(idl)
        F = design(V["tr"][i], idl)
        G = F[Q0:-1].T @ F[Q0:-1]
        B = F[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
        bank.append(solve_all(G, B, LAMS))
        nf.append(F.shape[1])
        del F, G, B
    # lambda on the validation set, with the same horizon as the test
    vs = np.arange(200, len(va) - 400, 200)   # r420: same 17 validation starts as the baseline
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        wo = [b[lam] for b in bank]
        pv = rollout(wo, vs, va, N_ROLL, cc, idxs_list)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, lam
    ts = np.linspace(5, len(te) - N_ROLL - 5, N_ST).astype(int)   # r420: same 20 test starts as the baseline
    tt = np.stack([te[s:s + N_ROLL] for s in ts], axis=1)
    pt = rollout([b[best] for b in bank], ts, te, N_ROLL, cc, idxs_list)
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    sd = tt.reshape(-1, tt.shape[-1]).std(0)
    err = np.sqrt(np.mean(((pt - tt) / sd) ** 2, axis=2)).mean(1)
    return dict(N=N, deg=deg, mask=mask, nfeat=int(np.mean(nf)), lam=best,
                val=float(bv), vps=float(np.median(v)), mean=float(v.mean()),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                nrmse_1=float(err[:50].mean()), nrmse_2=float(err[:350].mean()))


if __name__ == "__main__":
    out = []
    for mask, deg in [("scng", 2), ("scng", 3), ("full", 2), ("full", 3)]:
        r = run(7, deg, mask)
        out.append(r)
        print(f"mask={mask:5s} deg={deg}  F={r['nfeat']:5d}  lam*={r['lam']:.1e}  "
              f"val={r['val']:6.1f}  med={r['vps']:6.1f} mean={r['mean']:6.1f} "
              f"[{r['q1']:.0f},{r['q3']:.0f}]  nrmse(t<1)={r['nrmse_1']:.4f} "
              f"nrmse(t<7)={r['nrmse_2']:.4f}", flush=True)
        json.dump(out, open(os.path.join(_ROOT, "results", "p3_unified.json"), "w"), indent=1)
    print("done")
