# -*- coding: utf-8 -*-
"""Item 2 : heterogeneous topologies and the degree dependence of the cost.

Two questions from Reviewer 3:
  (a) does the method work on other topologies (ER / scale-free)?
  (b) is the O(N) claim really "O(N) at bounded degree"?  We measure the fit
      time at fixed mean in-degree and at in-degree proportional to N.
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp, pipe

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
LAMS = pipe.LAMS


def ba_graph(N, m=1, seed=0):
    """Barabási-Albert, then both orientations of every undirected edge."""
    rng = np.random.default_rng(seed)
    edges = []
    targets = list(range(m + 1))
    for i in range(m + 1):
        for j in range(i):
            edges.append((i, j))
    repeated = []
    for i in range(m + 1, N):
        repeated.extend(edges)
        repeated.extend(edges)                  # preferential attachment
        deg = np.array([sum(1 for e in repeated if i2 in e) for i2 in range(i)])
        p = deg / deg.sum() if deg.sum() > 0 else np.ones(i) / i
        chosen = rng.choice(i, size=m, replace=False, p=p)
        for c in chosen:
            edges.append((i, int(c)))
    W = np.zeros((N, N))
    for a, b in edges:
        W[a, b] = 1.0
        W[b, a] = 1.0
    return W


def dense_graph(N, frac=0.5, seed=0):
    rng = np.random.default_rng(seed)
    W = np.zeros((N, N))
    for i in range(N):
        k = max(1, int(frac * (N - 1)))
        cand = [j for j in range(N) if j != i]
        W[i, rng.choice(cand, size=k, replace=False)] = 1.0
    return W


def fit_time(X, cc, mask="scng"):
    t0 = time.perf_counter()
    ds = exp.build_node_design(X, cc, mask, D, K)
    tb = time.perf_counter() - t0
    tg = ts = 0.0
    nf = []
    for i in range(len(cc)):
        F, ii, jj = ds[i]
        t0 = time.perf_counter()
        G, B = exp.gram_bank(F[Q0:-1], X[Q0 + 1:, i * D:(i + 1) * D])
        tg += time.perf_counter() - t0
        t0 = time.perf_counter()
        core.solve_from_gram(G, B, 1e-8)
        ts += time.perf_counter() - t0
        nf.append(G.shape[0])
    return tb, tg, ts, float(np.mean(nf)), int(np.max(nf))


def case(N, topo, nsteps=26000, roll=None):
    if topo == "er":
        W = core.random_digraph(N, 2, seed=17)[0] if False else core.random_digraph(N, 2, seed=17)
    elif topo == "ba":
        W = ba_graph(N, 1, seed=3)
    elif topo == "dense":
        W = dense_graph(N, 0.5, seed=3)
    cc = exp.cc_of(W)
    deg = np.array([len(c) for c in cc])
    t0 = time.perf_counter()
    X = core.integrate(W, eps=0.3, dt=0.01, nsteps=nsteps, dt_int=0.005, transient=40.0)
    t_int = time.perf_counter() - t0
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[:len(X) // 10 * 10]
    X = X / np.ceil(X.max() + 1)
    n_tr = min(12000, int(0.6 * len(X)))
    tb, tg, ts, fmean, fmax = fit_time(X[:n_tr], cc)
    row = dict(N=N, topo=topo, t_integr=t_int, t_build=tb, t_gram=tg, t_solve=ts,
               t_fit=tb + tg + ts, F_mean=fmean, F_max=fmax,
               deg_mean=float(deg.mean()), deg_max=int(deg.max()),
               deg_median=float(np.median(deg)))
    if roll is not None and X.shape[1] <= 150:
        r = pipe.evaluate(X, cc, "scng", D, K, n_tr=n_tr,
                          n_va=min(3000, len(X) - n_tr - 1),
                          n_roll=roll, n_starts=6)
        row.update(vps=r["vps"], q1=r["q1"], q3=r["q3"])
    return row


if __name__ == "__main__":
    rows = []
    plan = [(7, "er"), (20, "er"), (50, "er"), (7, "ba"), (20, "ba"), (50, "ba"),
            (7, "dense"), (20, "dense")]
    for N, topo in plan:
        r = case(N, topo, roll=500 if N <= 20 else None)
        rows.append(r)
        print(f"N={N:3d} {topo:5s} deg={r['deg_mean']:.2f}(max {r['deg_max']:2d}) "
              f"F={r['F_mean']:6.0f}(max {r['F_max']:4d}) "
              f"fit={r['t_fit']*1e3:8.1f} ms "
              + (f"VPS={r.get('vps',float('nan')):6.1f}" if 'vps' in r else ""),
              flush=True)
        json.dump(rows, open(f"{OUT}/topo.json", "w"), indent=1)
    # cost scaling at fixed vs growing degree (no rollouts needed)
    for N in (100,):
        for topo in ("er", "dense"):
            r = case(N, topo, nsteps=24000)
            rows.append(r)
            print(f"N={N:3d} {topo:5s} deg={r['deg_mean']:.2f}(max {r['deg_max']:2d}) "
                  f"F={r['F_mean']:7.0f} fit={r['t_fit']:8.2f} s", flush=True)
            json.dump(rows, open(f"{OUT}/topo.json", "w"), indent=1)
    print("done")
