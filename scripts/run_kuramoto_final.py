"""AUXILIARY driver: topology-axis retention ratios on the Kuramoto network.

This driver is NOT the source of the published Table XI entries.  It keeps the
earlier lambda-selection convention -- validation rollouts scored with the
validation-window standard deviation (scale=None) -- while reporting fit-block
scale medians, so its self-check constants (SCNG 253.0 / 107.0 and ING 73.0 /
21.0 at dt = 0.02 / 0.05, ACNG 90.0, RCNG 63.0) belong to that earlier
convention and differ slightly from the published Table XI values (SCNG 254.5 /
106.0), which come from run_kuramoto_mean.py -> results/kuramoto_mean.json.
Use it only to compare the retention of the perturbed graphs against the SCNG
reference inside one record; to reproduce the table, run run_kuramoto_mean.py.
Writes results/kuramoto_final.json.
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

OUT = f"{_ROOT}/results/kuramoto_final.json"
N, D, K, Q0 = RK.N, RK.D, RK.K, RK.Q0
NST, CAP = RK.NST, RK.CAP
BANK = RK.LAMS
EPS, DT_INT = RK.EPS, RK.DT_INT


def integrate(W, om, n_store, every, x0_seed=11, burn=2000):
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


def run(X, ccl, kind):
    """fit_eval convention: window-std selection, window-std reporting."""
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
        pv = exp.rollout_multi([b[lam] for b in banks], (vs - 1), va, CAP, ccl,
                               iil, jjl, D, K, masks=[kind] * N)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5)))
        if v > bv:
            bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
    pt = exp.rollout_multi(wo, (ts - 1), te, CAP, ccl, iil, jjl, D, K,
                           masks=[kind] * N)
    vt = exp.vps_multi(pt, tt, 0.5)
    vr = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    # Published Table XI convention: median and IQR are the FIT-BLOCK scale
    # (trainS) numbers -- testS would print 244.5/69.0 where the table has
    # 253.0/73.0, and 74.0/12.0 where it has 107.0/21.0.
    return dict(F=float(np.mean(nfa)), lam=float(best),
                med=float(np.median(vr)), q1=float(np.percentile(vr, 25)),
                q3=float(np.percentile(vr, 75)), mean=float(vr.mean()),
                testS_med=float(np.median(vt)))


def main():
    W, om = RK.net()
    cc = [[j for j in range(N) if W[i, j] > 0] for i in range(N)]
    cs = cc_sets(cc)
    cases = [("scng", cc, "scng"), ("acng", cs["acng"], "scng"),
             ("zcng", cs["z"], "scng"), ("jcng", cs["j"], "scng"),
             ("rcng", cs["r"], "scng"), ("ing", cc, "ing")]
    out = {}
    for every, tag in ((20, "dt0.02"), (50, "dt0.05")):
        th = integrate(W, om, 16000, every)
        X = embed(th)
        out[tag] = {}
        for name, ccl, kind in cases:
            t0 = time.perf_counter()
            r = run(X, ccl, kind)
            r["secs"] = round(time.perf_counter() - t0, 1)
            out[tag][name] = r
            json.dump(out, open(OUT, "w"), indent=1)
            print(f"{tag} {name:9s} F={r['F']:6.0f} lam*={r['lam']:.0e} "
                  f"med={r['med']:7.1f} [{r['q1']:.0f},{r['q3']:.0f}] "
                  f"(testS {r['testS_med']:.1f})", flush=True)
    sc = {"dt0.02": {"scng": 253.0, "ing": 73.0, "acng": 90.0, "rcng": 63.0},
          "dt0.05": {"scng": 107.0, "ing": 21.0}}
    bad = []
    for tag in sc:
        for k, want in sc[tag].items():
            got = out[tag][k]["med"]
            if abs(got - want) > 0.51:
                bad.append((tag, k, want, got))
    print("\nselfchecks:", "ALL OK" if not bad else bad, flush=True)
    base = {"dt0.02": 253.0, "dt0.05": 107.0}
    for tag in out:
        print(f"--- {tag} retention vs SCNG-RC true ---", flush=True)
        for k in ("zcng", "jcng", "acng", "rcng", "ing"):
            print(f"  {k:9s} {out[tag][k]['med']:7.1f}  "
                  f"{out[tag][k]['med']/base[tag]:5.1%}", flush=True)
    out["selfchecks"] = "OK" if not bad else str(bad)
    json.dump(out, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
