# -*- coding: utf-8 -*-
"""Table IX, complete: every topology x every size, one protocol, one cap.

Why this script exists
----------------------
`run_topo.py` timed the fit for 10 cells but rolled out only when N <= 20, and
`run_topo_vps.py` then added four of the missing cells under a reporting cap of
500 steps.  That cap was binding: lifting it to 3000 for dense N = 20 gives
per-start horizons of 576 / 1281 / 2071 / 1270 / 2642 / 1294, so the two "500"
entries in the table were truncations rather than measurements.  The grid was
not rectangular either (no BA at N = 100, no dense at N = 7 or 50), so the
figure could not show the horizon against N.

Defects of that earlier pass which this script removes
  * cap of 500 steps, hit by dense and by one BA cell;
  * validation rollout of 300 steps, shorter than the reported horizon, which
    made every lambda tie at the validation cap on the dense graphs and picked
    the penalty essentially at random (Sec. IV of the manuscript explicitly
    requires the validation rollout to be as long as the reported horizon);
  * node designs built one at a time with exp.build_node_design, which
    recomputes the shared lagged embedding inside every call and therefore
    charges O(N^2) work to a column that is meant to be O(N).

Protocol (single-threaded, as the manuscript states)
  * data      : eps = 0.30, dt = 0.01, dt_int = 0.005, transient 40,
                nsteps 26 000 (24 000 at N = 100), rescaled by ceil(max + 1)
  * split     : 12 000 train / 3 600 validation / remainder test
  * library   : SCNG, d = 3, k = 3, warm-up q0 = 100
  * t_fit     : lagged embedding + per-node design + Gram accumulation + one
                ridge solve at lambda = 1e-8 -- the definition of run_topo.py,
                so the column is comparable with the values already printed;
                t_sweep reports the extra cost of the full 17-penalty sweep
  * selection : closed-loop validation rollout of 3 000 steps (= the reporting
                cap) over 4 windows; ties broken toward the largest lambda
  * report    : 12 test starts, cap 3 000 steps, mean, median, [q1, q3],
                cap_hits

Memory: designs are built one node at a time (425 MB for dense N = 100) while
the lagged embedding, which is shared, is computed once.

Output: results/topo_full.json  (incremental; completed cells are skipped)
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

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp, pipe
from run_topo import ba_graph, dense_graph

D, K, Q0 = 3, 3, 100
LAMS = pipe.LAMS
LAM_TIMED = 1e-8      # the single penalty timed inside t_fit
CAP = 3000            # reporting cap for the test rollouts
VAL_ROLL = CAP        # validation rollout, equal to the reported horizon
N_VAL_WIN = 4
N_STARTS = 20   # r420: unified 20 test starts
N_TRAIN, N_VALID = 12000, 3600
OUT = os.path.join(_ROOT, "results")

PLAN = [(N, topo) for topo in ("er", "ba", "dense") for N in (7, 20, 50, 100)]


def log(*a):
    print(*a, flush=True)


def order_param(X, d=D):
    """Kuramoto-type order parameter: average over nodes first, then time."""
    from scipy.signal import hilbert
    x = X[:, 0::d]
    ph = np.angle(hilbert(x - x.mean(0), axis=0))
    return float(np.abs(np.exp(1j * ph).mean(axis=1)).mean())


def make_W(N, topo):
    if topo == "er":
        return core.random_digraph(N, 2, seed=17)
    if topo == "ba":
        return ba_graph(N, 1, seed=3)
    if topo == "dense":
        return dense_graph(N, 0.5, seed=3)
    raise ValueError(topo)


def make_data(N, topo, nsteps):
    W = make_W(N, topo)
    cc = exp.cc_of(W)
    X = core.integrate(W, eps=0.3, dt=0.01, nsteps=nsteps, dt_int=0.005,
                       transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[:len(X) // 10 * 10]
    X = X / np.ceil(X[:N_TRAIN].max() + 1)   # r420: fitting-block scalar
    return cc, X


def fit_nodes(Xtr, cc):
    """Per-node ridge fit with the shared lagged embedding hoisted out.

    Returns weights for every lambda, the index pairs, the feature counts and
    four timings: embedding, design, Gram, solve, sweep.
    """
    N = len(cc)
    t0 = time.perf_counter()
    Lg = core.make_lagged(Xtr, D, K)
    t_emb = time.perf_counter() - t0

    wouts, iil, jjl, feats = [], [], [], []
    t_b = t_g = t_s = t_w = 0.0
    for i in range(N):
        idx = [i] + cc[i]
        t0 = time.perf_counter()
        V = np.concatenate([Lg[:, j * D * K:(j + 1) * D * K] for j in idx], axis=1)
        ii, jj = core.index_pairs(len(idx) - 1, D, K, "scng")
        F = core.design(V, "scng", D, K, len(idx) - 1)
        t_b += time.perf_counter() - t0
        t0 = time.perf_counter()
        G, B = exp.gram_bank(F[Q0:-1], Xtr[Q0 + 1:, i * D:(i + 1) * D])
        t_g += time.perf_counter() - t0
        t0 = time.perf_counter()
        core.solve_from_gram(G, B, LAM_TIMED)
        t_s += time.perf_counter() - t0
        t0 = time.perf_counter()
        vals, vecs = np.linalg.eigh(G)
        wouts.append({lam: (vecs @ ((vecs.T @ B) / (vals + lam)[:, None])).T
                      for lam in LAMS})
        t_w += time.perf_counter() - t0
        iil.append(ii)
        jjl.append(jj)
        feats.append(F.shape[1])
        del F, V, G, B, vals, vecs
        if i % 25 == 0:
            log(f"      node {i:3d}/{N} F={feats[-1]:5d} "
                f"t_fit {t_emb + t_b + t_g + t_s:8.1f}s sweep {t_w:8.1f}s")
    return wouts, iil, jjl, feats, (t_emb, t_b, t_g, t_s, t_w)


def select_lambda(wouts, iil, jjl, cc, va, scale=None):
    """Closed-loop validation rollout at the reported length; largest lambda wins ties."""
    nv = VAL_ROLL
    vv = np.arange(200, len(va) - nv + 1, 200)   # r420: unified validation-start rule
    tv = np.stack([va[s:s + nv] for s in vv], axis=1)
    table = []
    for lam in LAMS:
        wo = [w[lam] for w in wouts]
        pv = exp.rollout_multi(wo, (vv - 1), va, nv, cc, iil, jjl, D, K)
        table.append((float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=scale))), lam))
        log(f"      lam={lam:.1e} valVPS={table[-1][0]:8.1f}")
    best = max(v for v, _ in table)
    lam = max(l for v, l in table if v >= best - 1e-12)
    return lam, best, {f"{l:.1e}": v for v, l in table}


def cell(N, topo, res, path):
    key = f"{N}_{topo}"
    nsteps = 24000 if N == 100 else 26000
    t0 = time.perf_counter()
    cc, X = make_data(N, topo, nsteps)
    deg = np.array([len(c) for c in cc])
    r_op = order_param(X)
    n_tr, n_va = N_TRAIN, min(N_VALID, len(X) - N_TRAIN - CAP - 10)
    tr, va, te = X[:n_tr], X[n_tr:n_tr + n_va], X[n_tr + n_va:]
    log(f"[{key}] X={X.shape} n_tr={n_tr} n_va={n_va} n_te={len(te)} "
        f"Mbar={deg.mean():.2f}(max {deg.max()}) r={r_op:.3f} "
        f"({time.perf_counter() - t0:.0f}s)")

    wouts, iil, jjl, feats, (t_e, t_b, t_g, t_s, t_w) = fit_nodes(tr, cc)
    t_fit = t_e + t_b + t_g + t_s
    log(f"[{key}] t_fit embed={t_e:.2f} build={t_b:.2f} gram={t_g:.2f} "
        f"solve={t_s:.2f} => {t_fit:.2f}s  sweep={t_w:.2f}s "
        f"({time.perf_counter() - t0:.0f}s)")

    lam, valv, curve = select_lambda(wouts, iil, jjl, cc, va, scale=np.std(tr, axis=0))
    log(f"[{key}] lambda*={lam:.1e} valVPS={valv:.0f} "
        f"({time.perf_counter() - t0:.0f}s)")
    wo = [w[lam] for w in wouts]

    ts = np.linspace(5, len(te) - CAP - 5, N_STARTS).astype(int)   # r420: unified test starts
    pt = exp.rollout_multi(wo, (ts - 1), te, CAP, cc, iil, jjl, D, K)
    truth = np.stack([te[s:s + CAP] for s in ts], axis=1)
    vps = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
    hit = int(np.sum(vps >= CAP))
    log(f"[{key}] VPS={[int(x) for x in vps]} mean={vps.mean():.0f} "
        f"med={np.median(vps):.0f} caphits={hit}/{N_STARTS} "
        f"total {time.perf_counter() - t0:.0f}s")

    res[key] = dict(N=N, topo=topo, nsteps=nsteps,
                    M_mean=float(deg.mean()), M_max=int(deg.max()),
                    F_mean=float(np.mean(feats)), F_max=int(np.max(feats)),
                    t_embed=t_e, t_build=t_b, t_gram=t_g, t_solve=t_s,
                    t_fit=t_fit, t_sweep=t_w,
                    r=r_op, lam=float(lam), val=valv, lam_curve=curve,
                    vps=float(vps.mean()), vps_med=float(np.median(vps)),
                    q1=float(np.percentile(vps, 25)),
                    q3=float(np.percentile(vps, 75)),
                    vals=[float(x) for x in vps], cap=CAP, cap_hits=hit,
                    n_tr=n_tr, n_va=n_va, n_te=len(te))
    json.dump(res, open(path, "w"), indent=1)
    del X, tr, va, te, wouts


if __name__ == "__main__":
    path = f"{OUT}/topo_full.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    for N, topo in PLAN:
        if f"{N}_{topo}" in res:
            log(f"skip {N}_{topo}")
            continue
        cell(N, topo, res, path)
    log("done")
