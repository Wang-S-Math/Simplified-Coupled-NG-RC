# -*- coding: utf-8 -*-
"""Experiment helpers: batched rollouts, ladder of feature sets, protocol."""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scngrc import core


# --------------------------------------------------------------- data load
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_repo(N, root=None):
    root = root or REPO
    d = np.load(f"{root}/data/llzc{N}.npz")
    W = d["arr_0"]
    X = d["arr_1"][::2]
    tr, te = X[1000:15000], X[15000:20000]
    suo = np.ceil(np.max(tr[:10000]) + 1)   # r420: fitting-block scalar
    return W, tr / suo, te / suo


def cc_of(W, thr=0.01):
    return [list(np.nonzero(W[i] > thr)[0]) for i in range(W.shape[0])]


# --------------------------------------------------------------- design
def build_node_design(X, cc, mask, d=3, k=3, node=None):
    Lg = core.make_lagged(X, d, k)
    nodes = range(len(cc)) if node is None else [node]
    out = {}
    for i in nodes:
        idx = [i] + cc[i] if mask != "ing" else [i]
        V = np.concatenate([Lg[:, j * d * k:(j + 1) * d * k] for j in idx], axis=1)
        F = core.design(V, mask, d, k, len(idx) - 1)
        ii, jj = core.index_pairs(len(idx) - 1, d, k, "self" if mask == "ing" else mask)
        out[i] = (F, ii, jj)
    return out


def full_pairs(L):
    return np.triu_indices(L, 0)


def build_global_design(X, d=3, k=3):
    """NG-RC: all monomials deg<=2 of [x(t), x(t-1), x(t-2)] of the whole network."""
    Lg = np.concatenate([np.roll(X, s, axis=0) for s in range(k)], axis=1)  # lag-major
    ii, jj = full_pairs(Lg.shape[1])
    F = np.empty((Lg.shape[0], Lg.shape[1] + len(ii) + 1))
    F[:, :Lg.shape[1]] = Lg
    for a in range(0, len(ii), 32):
        b = min(a + 32, len(ii))
        F[:, Lg.shape[1] + a: Lg.shape[1] + b] = Lg[:, ii[a:b]] * Lg[:, jj[a:b]]
    F[:, -1] = 1.0
    return F, ii, jj


# --------------------------------------------------------------- rollout
def rollout_multi(wouts, starts, hist_src, n_steps, cc, ii_list, jj_list,
                  d=3, k=3, cap=1e4, masks=None):
    """Vectorised closed-loop rollout for many initial conditions.

    starts : (R,) index into hist_src of the *current* state
    hist_src : (T, N*d) trajectory the histories are read from

    Predicted coordinates are fed back directly without any state-space
    projection (in particular, no unit-circle renormalisation for Kuramoto).
    """
    R = len(starts)
    N = len(cc)
    masks = masks or ["scng"] * N
    H = np.stack([hist_src[starts - s] for s in range(k)], axis=1)   # (R,k,N*d)
    out = np.empty((n_steps, R, N * d))
    alive = np.ones(R, bool)
    for t in range(n_steps):
        Ht = H.reshape(R, k, N, d)
        nxt = np.empty((R, N * d))
        for i in range(N):
            nodes = [i] if masks[i] == "ing" else [i] + cc[i]
            V = Ht[:, :, nodes, :].transpose(0, 2, 1, 3).reshape(R, -1)
            F = np.empty((R, V.shape[1] + len(ii_list[i]) + 1))
            F[:, :V.shape[1]] = V
            F[:, V.shape[1]:-1] = V[:, ii_list[i]] * V[:, jj_list[i]]
            F[:, -1] = 1.0
            nxt[:, i * d:(i + 1) * d] = F @ wouts[i].T
        bad = (~np.isfinite(nxt)).any(1) | (np.abs(nxt) > cap).any(1)
        nxt[bad] = cap
        out[t] = nxt
        H[:, 1:] = H[:, :-1]
        H[:, 0] = nxt
    return out


def rollout_global_multi(w, starts, hist_src, n_steps, d=3, k=3, cap=1e4):
    R = len(starts)
    N = hist_src.shape[1] // d
    H = np.stack([hist_src[starts - s] for s in range(k)], axis=1)   # (R,k,N*d)
    L = k * N * d
    ii, jj = full_pairs(L)
    out = np.empty((n_steps, R, N * d))
    for t in range(n_steps):
        V = H.reshape(R, L)
        F = np.empty((R, L + len(ii) + 1))
        F[:, :L] = V
        F[:, L:-1] = V[:, ii] * V[:, jj]
        F[:, -1] = 1.0
        nxt = F @ w.T
        bad = (~np.isfinite(nxt)).any(1) | (np.abs(nxt) > cap).any(1)
        nxt[bad] = cap
        out[t] = nxt
        H[:, 1:] = H[:, :-1]
        H[:, 0] = nxt
    return out


def vps_multi(pred, truth, delta=0.5, scale=None):
    """pred (n,R,D), truth (n,R,D) -> VPS per realisation (vectorised)."""
    sd = np.std(truth.reshape(-1, truth.shape[-1]), axis=0) if scale is None else scale
    err = (pred - truth) / sd
    rmse = np.sqrt(np.mean(err ** 2, axis=-1))          # (n,R)
    bad = (~np.isfinite(rmse)) | (rmse > delta)
    first = np.where(bad.any(0), bad.argmax(0), len(rmse))
    return first


def vps_curves(pred, truth, scale=None):
    sd = np.std(truth.reshape(-1, truth.shape[-1]), axis=0) if scale is None else scale
    err = (pred - truth) / sd
    return np.sqrt(np.mean(err ** 2, axis=-1))          # (n,R)


# --------------------------------------------------------------- ridge bank
def gram_bank(F, Y):
    return F.T @ F, F.T @ Y


def solve_all(G, B, lams, mode="chol"):
    """Return {lam: W}.  mode='eig' for small F, 'chol' otherwise."""
    if mode == "eig":
        vals, vecs = np.linalg.eigh(G)
        out = {}
        for lam in lams:
            out[lam] = (vecs @ ((vecs.T @ B) / (vals + lam)[:, None])).T
        return out
    out = {}
    for lam in lams:
        out[lam] = core.solve_from_gram(G, B, lam)
    return out
