# -*- coding: utf-8 -*-
"""Recompute the N=20 panel of the VPS figure under the baseline (ladder) protocol.

Fitting block 10 000 samples (Xtr[:10000]), validation block the remainder,
19-point penalty grid, 20 evenly spaced test starts and a 600-step rollout,
exactly as run_ladder.py.  Records the start-wise distribution per penalty so
that the median, mean and interquartile range can all be quoted.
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

N = 20
N_TR = 10000
N_ROLL = 600
N_START = 20
LAMS = 10 ** np.arange(-1, -10.01, -0.5)      # 19 points, same as run_ladder.py
OUT = os.path.join(_ROOT, "results")
METHODS = ["NG-RC", "ING-RC", "SCNG-RC", "ACNG-RC", "ZCNG-RC", "JCNG-RC", "RCNG-RC", "CNG-RC"]


def stats(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), mean=float(np.mean(v)),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                mn=float(v.min()), mx=float(v.max()))


def one(N, Xtr, Xte, spec, n_roll):
    kind, cc = spec["kind"], spec["cc"]
    tr = Xtr[:N_TR]
    te = Xte
    ts = np.linspace(5, len(te) - n_roll - 5, N_START).astype(int)
    q0 = R.Q0
    D, K = R.D, R.K
    res = dict(kind=kind, nfeat=0.0, vps=[], q1=[], q3=[], vps_mean=[], vps_min=[], vps_max=[],
               med=[], mean=[])
    # distribution records per lambda
    dist = []
    if kind == "global":
        Lg = np.concatenate([np.roll(tr, s, axis=0) for s in range(K)], axis=1)
        ii, jj = np.triu_indices(Lg.shape[1], 0)
        F = np.hstack([Lg, Lg[:, ii] * Lg[:, jj], np.ones((len(Lg), 1))])
        res["nfeat"] = float(F.shape[1])
        A = F[q0:-1]
        Y = tr[q0 + 1:, :]
        G, B = A.T @ A, A.T @ Y
        for lam in LAMS:
            w = core.solve_from_gram(G, B, lam)
            pred = exp.rollout_global_multi(w, ts, te, n_roll, D, K)
            truth = np.stack([te[s:s + n_roll] for s in ts], axis=1)
            v = exp.vps_multi(pred, truth, 0.5, scale=np.std(tr, axis=0))
            dist.append(v.tolist())
            st = stats(v)
            res["vps"].append(st["median"]); res["vps_mean"].append(st["mean"])
            res["q1"].append(st["q1"]); res["q3"].append(st["q3"])
            res["vps_min"].append(st["mn"]); res["vps_max"].append(st["mx"])
        res["dist"] = dist
        return res

    ds = exp.build_node_design(tr, cc, kind, D, K)
    res["nfeat"] = float(np.mean([ds[i][0].shape[1] for i in range(N)]))
    iil = [ds[i][1] for i in range(N)]
    jjl = [ds[i][2] for i in range(N)]
    Gs, Bs = [], []
    for i in range(N):
        Fi = ds[i][0]
        Gs.append(Fi[q0:-1].T @ Fi[q0:-1])
        Bs.append(Fi[q0:-1].T @ tr[q0 + 1:, i * D:(i + 1) * D])
    for lam in LAMS:
        wouts = [core.solve_from_gram(Gs[i], Bs[i], lam) for i in range(N)]
        pred = exp.rollout_multi(wouts, ts, te, n_roll, cc, iil, jjl, D, K, masks=[kind] * N)
        truth = np.stack([te[s:s + n_roll] for s in ts], axis=1)
        v = exp.vps_multi(pred, truth, 0.5, scale=np.std(tr, axis=0))
        dist.append(v.tolist())
        st = stats(v)
        res["vps"].append(st["median"]); res["vps_mean"].append(st["mean"])
        res["q1"].append(st["q1"]); res["q3"].append(st["q3"])
        res["vps_min"].append(st["mn"]); res["vps_max"].append(st["mx"])
    res["dist"] = dist
    return res


def main():
    W, Xtr, Xte, _ = R.variants(N)
    store = {}
    # store ladder-equivalent mean per lambda for cross-check
    for m in METHODS:
        draws = R.N_DRAW if m in ("ZCNG-RC", "JCNG-RC", "RCNG-RC") else 1
        runs = []
        for d in range(draws):
            _, Xtr_d, Xte_d, spec_all = R.variants(N, draw=d)
            t = time.perf_counter()
            r = one(N, Xtr_d, Xte_d, spec_all[m], N_ROLL)
            runs.append(r)
            print(f"  {m:8s} draw {d+1}/{draws} F={r['nfeat']:7.0f} "
                  f"peak_med={max(r['vps']):5.0f} peak_mean={max(r['vps_mean']):5.0f} "
                  f"({time.perf_counter()-t:5.1f} s)", flush=True)
        acc = {k: (list(v) if isinstance(v, list) else v) for k, v in runs[0].items()}
        if len(runs) > 1:
            for k in ("vps", "vps_mean", "q1", "q3", "vps_min", "vps_max"):
                acc[k] = list(np.mean([np.asarray(r[k], float) for r in runs], axis=0))
        store[m] = acc
        json.dump(store, open(f"{OUT}/redraw_vps_20_protocol.json", "w"), indent=1)
    json.dump(store, open(f"{OUT}/redraw_vps_20_protocol.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
