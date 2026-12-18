"""Which graph should the Kuramoto experiments sit on?

Measures the whole Table XI axis (tier T0-T3 plus topology) and the
synchronisation / rank-degeneracy diagnostics on BOTH the uniform
in-degree-2 graph of ``run_kuramoto.net`` and the repository graph W0, under
the published Table XI protocol, so that the graph choice rests on data:
does the tier ordering, the ~5x margin over the global readout, and the
partial-synchronisation rank pattern survive on each graph?  The
identity-pruned variant of Sec. IV.D.2 is recomputed too.  Writes
results/kuramoto_graph.json.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scngrc import core, exp
import run_kuramoto as RK

OUT = f"{_ROOT}/results/kuramoto_graph.json"
N, D, K, Q0 = RK.N, RK.D, RK.K, RK.Q0
NST, CAP = RK.NST, RK.CAP
BANK = RK.LAMS
EPS, DT_INT = RK.EPS, RK.DT_INT


def integrate(W, om, n_store, every=20, x0_seed=11, burn=2000):
    x = np.random.default_rng(x0_seed).uniform(0, 2 * np.pi, N)

    def rhs(y):
        d = y[None, :] - y[:, None]
        return om + EPS * (W * np.sin(d)).sum(1)

    def step(y):
        k1 = rhs(y); k2 = rhs(y + .5 * DT_INT * k1)
        k3 = rhs(y + .5 * DT_INT * k2); k4 = rhs(y + DT_INT * k3)
        return y + DT_INT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    for _ in range(burn):
        x = step(x)
    th = np.empty((n_store, N))
    for t in range(n_store):
        for _ in range(every):
            x = step(x)
        th[t] = x
    return th


def embed(th):
    out = np.empty((th.shape[0], 2 * N))
    out[:, 0::2] = np.sin(th); out[:, 1::2] = np.cos(th)
    return out


def order_param(th):
    return float(np.abs(np.exp(1j * th).mean(1)).mean())


def lock_stats(th):
    """Std of pairwise phase difference: locked pairs vs free pairs."""
    sds = []
    for i in range(N):
        for j in range(i + 1, N):
            d = np.angle(np.exp(1j * (th[:, i] - th[:, j])))
            sds.append((i, j, float(np.std(d))))
    sds.sort(key=lambda t: t[2])
    return sds


def design_rank(X, cc, kind):
    """Numerical rank of the T2 design per node (rcond as in the paper)."""
    tr = X[:RK.NT]
    ds = exp.build_node_design(tr, cc, kind, D, K)
    rk = []
    for i in range(N):
        Fi = ds[i][0][Q0:-1]
        s = np.linalg.svd(Fi, compute_uv=False)
        rk.append(int((s > s[0] * 1e-10).sum()))
    return rk, [float(ds[i][0].shape[1]) for i in range(N)]


def run(X, ccl, kind, s_tr=None):
    tr, va, te = X[:RK.NT], X[RK.NT:RK.NT + RK.NV], X[RK.NT + RK.NV:]
    vs = np.arange(200, len(va) - CAP - 400, 200)
    tv = np.stack([va[s:s + CAP] for s in vs], axis=1)
    ts = np.linspace(5, len(te) - CAP - 5, NST).astype(int)
    tt = np.stack([te[s:s + CAP] for s in ts], axis=1)
    ds = exp.build_node_design(tr, ccl, kind, D, K)
    banks, iil, jjl, Gs, Bs, nfa = [], [], [], [], [], []
    for i in range(N):
        Fi, ii, jj = ds[i]
        G, B = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
        banks.append(exp.solve_all(G, B, BANK, mode="eig"))
        iil.append(ii); jjl.append(jj); Gs.append(G); Bs.append(B)
        nfa.append(Fi.shape[1])
        del Fi, G, B
    best, bv = None, -1.0
    for lam in BANK:
        pv = exp.rollout_multi([b[lam] for b in banks], vs, va, CAP, ccl,
                               iil, jjl, D, K, masks=[kind] * N)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=s_tr)))
        if v > bv:
            bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
    pt = exp.rollout_multi(wo, ts, te, CAP, ccl, iil, jjl, D, K,
                           masks=[kind] * N)
    vr = exp.vps_multi(pt, tt, 0.5, scale=s_tr)
    return dict(F=float(np.mean(nfa)), lam=float(best),
                med=float(np.median(vr)), mean=float(vr.mean()),
                q1=float(np.percentile(vr, 25)), q3=float(np.percentile(vr, 75)))


def run_global(X, s_tr=None):
    tr, va, te = X[:RK.NT], X[RK.NT:RK.NT + RK.NV], X[RK.NT + RK.NV:]
    vs = np.arange(200, len(va) - CAP - 400, 200)
    tv = np.stack([va[s:s + CAP] for s in vs], axis=1)
    ts = np.linspace(5, len(te) - CAP - 5, NST).astype(int)
    tt = np.stack([te[s:s + CAP] for s in ts], axis=1)
    F, ii, jj = exp.build_global_design(tr, D, K)
    G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:])
    bank = exp.solve_all(G, B, BANK, mode="eig")
    best, bv = None, -1.0
    for lam in BANK:
        pv = exp.rollout_global_multi(bank[lam], vs, va, CAP, D, K)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=s_tr)))
        if v > bv:
            bv, best = v, lam
    pt = exp.rollout_global_multi(bank[best], ts, te, CAP, D, K)
    vr = exp.vps_multi(pt, tt, 0.5, scale=s_tr)
    return dict(F=float(F.shape[1]), lam=float(best),
                med=float(np.median(vr)), mean=float(vr.mean()),
                q1=float(np.percentile(vr, 25)), q3=float(np.percentile(vr, 75)))


def cc_sets(cc, seed=42):
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(N) for j in cc[i]]
    free = [(i, j) for i in range(N) for j in range(N)
            if j != i and j not in cc[i]]
    out = {"acng": [[j for j in range(N) if j != i] for i in range(N)]}
    c = [list(x) for x in cc]
    for k in rng.choice(len(free), min(2, len(free)), replace=False):
        c[free[k][0]].append(free[k][1])
    out["z"] = c
    c = [list(x) for x in cc]
    for k in rng.choice(len(edges), min(2, len(edges)), replace=False):
        c[edges[k][0]].remove(edges[k][1])
    out["j"] = c
    c = [[] for _ in range(N)]
    for k in rng.choice(len(free), min(len(edges), len(free)), replace=False):
        c[free[k][0]].append(free[k][1])
    out["r"] = c
    return out


def main():
    W_u, om_u = RK.net()
    W_0 = exp.load_repo(N)[0]
    om_0 = RK.OMEGA0 + np.random.default_rng(7).normal(0.0, RK.OMEGA_SD, N)
    graphs = {"uniform": (W_u, om_u), "W0": (W_0, om_0)}
    out = {}
    for gname, (W, om) in graphs.items():
        cc = [[j for j in range(N) if W[i, j] > 0] for i in range(N)]
        th = integrate(W, om, 16000)
        X = embed(th)
        s_tr = np.std(X[:RK.NT], axis=0)
        cs = cc_sets(cc)
        rk, ncols = design_rank(X, cc, "scng")
        g = {"indeg": [len(c) for c in cc],
             "r_order": order_param(th),
             "lock_sd_3smallest": [round(t[2], 3) for t in lock_stats(th)[:3]],
             "lock_sd_largest": round(lock_stats(th)[-1][2], 1),
             "T2_rank_per_node": rk, "T2_ncols": ncols, "rows": {}}
        for kind in ("ing", "self_lin", "scng", "full"):
            t0 = time.perf_counter()
            g["rows"][kind] = run(X, cc, kind, s_tr)
            g["rows"][kind]["secs"] = round(time.perf_counter() - t0, 1)
        g["rows"]["global"] = run_global(X, s_tr)
        for nm, ccl in (("z_plus2", cs["z"]), ("j_minus2", cs["j"]),
                        ("acng_all", cs["acng"]), ("r_scrambled", cs["r"])):
            g["rows"][nm] = run(X, ccl, "scng", s_tr)
        json.dump(out, open(OUT, "w"), indent=1)
        print(f"\n==== {gname}  indeg {g['indeg']}  r={g['r_order']:.3f} "
              f"lock_sd={g['lock_sd_3smallest']} rank={rk}", flush=True)
        base = g["rows"]["scng"]["med"]
        for k in ("global", "ing", "self_lin", "scng", "full",
                  "z_plus2", "j_minus2", "acng_all", "r_scrambled"):
            r = g["rows"][k]
            print(f"  {k:12s} F={r['F']:6.0f} lam*={r['lam']:.0e} "
                  f"med={r['med']:7.1f} [{r['q1']:.0f},{r['q3']:.0f}] "
                  f"vs SCNG {r['med']/base:5.2f}", flush=True)
        json.dump(out, open(OUT, "w"), indent=1)
    print("\nsaved", OUT, flush=True)


if __name__ == "__main__":
    main()
