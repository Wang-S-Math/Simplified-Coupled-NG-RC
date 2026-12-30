# -*- coding: utf-8 -*-
"""Recompute the VPS(lambda) panels under the baseline protocol for every N.

Baseline protocol (Sec. III.B of the manuscript): fitting block 10 000 samples,
remaining 4 000 validation samples, half-decade lambda grid 10^{-1}..10^{-10}
(19 points), twenty evenly spaced test starts, 600-step rollouts, error
normalised by the fitting-block std, median and interquartile range over the
starts.  Eight methods; for ZCNG/JCNG/RCNG, the medians and quartiles over
twenty test starts are computed separately for each of three independent
topology perturbations and then averaged across the perturbations.

Outputs out/redraw_vps_<N>_protocol.json with the same schema as
redraw_vps_20_protocol.json.
Usage: python redraw_protocol.py 7 10 50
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

import json, os, sys, time
import numpy as np
from scngrc import core, exp
import redraw_all as R

N_TR = 10000
N_ROLL = 600
N_START = 20
LAMS = 10 ** np.arange(-1, -10.01, -0.5)
OUT = os.path.join(_ROOT, "results")
ORDER8 = ["NG-RC", "ING-RC", "SCNG-RC", "ACNG-RC", "ZCNG-RC", "JCNG-RC", "RCNG-RC", "CNG-RC"]
Q0 = R.Q0
D, K = R.D, R.K


def stats(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), mean=float(np.mean(v)),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                mn=float(v.min()), mx=float(v.max()))


def global_primal(N, tr, Xte, n_roll):
    ts = np.linspace(5, len(Xte) - n_roll - 5, N_START).astype(int)
    sd = np.std(tr, axis=0)
    Lg = np.concatenate([np.roll(tr, s, axis=0) for s in range(K)], axis=1)
    ii, jj = np.triu_indices(Lg.shape[1], 0)
    F = np.hstack([Lg, Lg[:, ii] * Lg[:, jj], np.ones((len(Lg), 1))])
    A = F[Q0:-1]
    Y = tr[Q0 + 1:, :]
    G, B = A.T @ A, A.T @ Y
    truth = np.stack([Xte[s:s + n_roll] for s in ts], axis=1)
    res = dict(kind="global", nfeat=float(F.shape[1]))
    out = {k: [] for k in ("vps", "vps_mean", "q1", "q3", "vps_min", "vps_max")}
    dist = []
    for lam in LAMS:
        w = core.solve_from_gram(G, B, lam)
        pred = exp.rollout_global_multi(w, (ts - 1), Xte, n_roll, D, K)
        v = exp.vps_multi(pred, truth, 0.5, scale=sd)
        dist.append(v.tolist()); st = stats(v)
        out["vps"].append(st["median"]); out["vps_mean"].append(st["mean"])
        out["q1"].append(st["q1"]); out["q3"].append(st["q3"])
        out["vps_min"].append(st["mn"]); out["vps_max"].append(st["mx"])
    res.update(out); res["dist"] = dist
    return res


def global_dual50(tr, Xte, n_roll):
    ts = np.linspace(5, len(Xte) - n_roll - 5, N_START).astype(int)
    sd = np.std(tr, axis=0)
    n_x = tr.shape[1]
    L = n_x * K
    iu = np.triu_indices(L, 0)
    Fdim = L + len(iu[0]) + 1
    n = len(tr) - Q0 - 1
    R_rows = np.concatenate([np.roll(tr, s, axis=0) for s in range(K)], axis=1)[Q0:-1]
    U = tr[Q0 + 1:]
    blk = 4000
    M = np.zeros((n, n))
    for a in range(0, len(iu[0]), blk):
        b = min(a + blk, len(iu[0]))
        Rb = R_rows[:, iu[0][a:b]] * R_rows[:, iu[1][a:b]]
        M += Rb @ Rb.T
        del Rb
    M += R_rows @ R_rows.T
    M += 1.0
    truth = np.stack([Xte[s:s + n_roll] for s in ts], axis=1)
    res = dict(kind="global", nfeat=float(Fdim))
    out = {k: [] for k in ("vps", "vps_mean", "q1", "q3", "vps_min", "vps_max")}
    dist = []
    for lam in LAMS:
        t0 = time.perf_counter()
        A = np.linalg.solve(M + lam * np.eye(n), U)
        Wt = np.empty((Fdim, n_x))
        for a in range(0, len(iu[0]), blk):
            b = min(a + blk, len(iu[0]))
            Rb = R_rows[:, iu[0][a:b]] * R_rows[:, iu[1][a:b]]
            Wt[L + a:L + b] = Rb.T @ A
            del Rb
        Wt[:L] = R_rows.T @ A
        Wt[-1] = A.sum(0)
        W = Wt.T
        pred = exp.rollout_global_multi(W, (ts - 1), Xte, n_roll, D, K)
        v = exp.vps_multi(pred, truth, 0.5, scale=sd)
        dist.append(v.tolist()); st = stats(v)
        out["vps"].append(st["median"]); out["vps_mean"].append(st["mean"])
        out["q1"].append(st["q1"]); out["q3"].append(st["q3"])
        out["vps_min"].append(st["mn"]); out["vps_max"].append(st["mx"])
        print(f"      lam=1e{np.log10(lam):5.1f} med={st['median']:6.1f} ({time.perf_counter()-t0:5.1f}s)", flush=True)
        del A, Wt, W
    res.update(out); res["dist"] = dist
    return res


def local_nodewise(N, tr, Xte, cc, kind, n_roll):
    ts = np.linspace(5, len(Xte) - n_roll - 5, N_START).astype(int)
    sd = np.std(tr, axis=0)
    Lg = core.make_lagged(tr, D, K)
    Gs, Bs, iil, jjl, feats = [], [], [], [], []
    for i in range(N):
        idx = [i] if kind == "ing" else [i] + cc[i]
        V = np.concatenate([Lg[:, j * D * K:(j + 1) * D * K] for j in idx], axis=1)
        Fi = core.design(V, kind, D, K, len(idx) - 1)
        ii, jj = core.index_pairs(len(idx) - 1, D, K, "self" if kind == "ing" else kind)
        A = Fi[Q0:-1]
        Gs.append(A.T @ A)
        Bs.append(A.T @ tr[Q0 + 1:, i * D:(i + 1) * D])
        iil.append(ii); jjl.append(jj); feats.append(Fi.shape[1])
        del Fi, A, V
    truth = np.stack([Xte[s:s + n_roll] for s in ts], axis=1)
    res = dict(kind=kind, nfeat=float(np.mean(feats)))
    out = {k: [] for k in ("vps", "vps_mean", "q1", "q3", "vps_min", "vps_max")}
    dist = []
    for lam in LAMS:
        wouts = [core.solve_from_gram(Gs[i], Bs[i], lam) for i in range(N)]
        pred = exp.rollout_multi(wouts, (ts - 1), Xte, n_roll, cc, iil, jjl, D, K, masks=[kind] * N)
        v = exp.vps_multi(pred, truth, 0.5, scale=sd)
        dist.append(v.tolist()); st = stats(v)
        out["vps"].append(st["median"]); out["vps_mean"].append(st["mean"])
        out["q1"].append(st["q1"]); out["q3"].append(st["q3"])
        out["vps_min"].append(st["mn"]); out["vps_max"].append(st["mx"])
    res.update(out); res["dist"] = dist
    return res


def run_size(N):
    outpath = f"{OUT}/redraw_vps_{N}_protocol.json"
    store = json.load(open(outpath)) if os.path.exists(outpath) else {}
    _, Xtr, Xte, _ = R.variants(N)
    for m in ORDER8:
        if m in store:
            print(f"  {N} {m}: cached", flush=True); continue
        draws = R.N_DRAW if m in ("ZCNG-RC", "JCNG-RC", "RCNG-RC") else 1
        runs = []
        for d in range(draws):
            _, Xtr_d, Xte_d, spec_all = R.variants(N, draw=d)
            tr = Xtr_d[:N_TR]
            t0 = time.perf_counter()
            spec = spec_all[m]
            if spec["kind"] == "global":
                if N >= 50:
                    r = global_dual50(tr, Xte_d, N_ROLL)
                else:
                    r = global_primal(N, tr, Xte_d, N_ROLL)
            else:
                r = local_nodewise(N, tr, Xte_d, spec["cc"], spec["kind"], N_ROLL)
            runs.append(r)
            print(f"  {N:3d} {m:8s} draw {d+1}/{draws} F={r['nfeat']:7.0f} "
                  f"peak_med={max(r['vps']):5.1f} peak_mean={max(r['vps_mean']):5.1f} "
                  f"({time.perf_counter()-t0:5.1f} s)", flush=True)
        acc = {k: (list(v) if isinstance(v, list) else v) for k, v in runs[0].items()}
        if len(runs) > 1:
            for k in ("vps", "vps_mean", "q1", "q3", "vps_min", "vps_max"):
                acc[k] = list(np.mean([np.asarray(r[k], float) for r in runs], axis=0))
        store[m] = acc
        json.dump(store, open(outpath, "w"), indent=1)
    print(f"== N={N} written", outpath, flush=True)


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [7]
    for N in sizes:
        t0 = time.perf_counter()
        run_size(N)
        print(f"== N={N} finished in {time.perf_counter()-t0:.0f} s", flush=True)
