# -*- coding: utf-8 -*-
"""r311: closed-loop top-K sweeps for the two baseline rankings whose forecasting
columns were dashed in Table XVIII (PCMCI and LASSO-Granger).

Mirrors run_sweep_zw.py / run_infer_sweep_vps.py / run_infer_sweep_n20.py:
same evaluate_dec8, same bookkeeping, same grids:
  N=7,10 : K = 1 .. N(N-1)  (exhaustive)
  N=20   : K = 10,20,...,380 (coarser grid) + exact K_cov if not on the grid.

Score matrices: base_best.json (N=7,10; the unified configuration rows of the
table) and r311_base20.json (N=20, same configurations, run_r311_base20.py).

Parallelism: evaluate_dec8 is a pure function (no RNG, no shared state), each
K is evaluated by exactly the same code path; workers pin BLAS threads to one
before numpy loads, so results are identical to a sequential run.

Usage: python run_r311_sweep_baselines.py <N> [pcmci,lasso] [workers]
Writes/merges out/r311_sweep_baselines.json (resumable: skips K already done).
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

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import hashlib
import json
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from scngrc import exp
import run_zj_table_r274 as Z

OUT = os.path.join(_ROOT, "results")
GRID20 = list(range(10, 381, 10))

# r472: cache key must cover the evaluation protocol, not only the score
# matrix.  Any change to the alignment, normalisation, starts, rollout
# window or penalty grid invalidates cached rows.
EVAL_PROTO = dict(
    estimator="run_zj_table_r274.evaluate_dec8",
    alignment="rollout starts-1 (r468)",
    norm="fitting-block component std S",
    n_tr=int(Z.N_TR), n_roll=int(Z.N_ROLL), n_st=int(Z.N_ST),
    val_starts="arange(200, len(va)-400, 200)",
    test_starts="linspace(5, len(te)-N_ROLL-5, 20)",
    lams=[float(x) for x in Z.LAMS],
)
PROTO_SIG = hashlib.sha256(
    json.dumps(EVAL_PROTO, sort_keys=True).encode()).hexdigest()[:16]


def outpath_of(N):
    return os.path.join(OUT, f"r311_sweep_baselines_N{N}.json")

_G = {}


def load_scores(N):
    if N == 20:
        d = json.load(open(os.path.join(OUT, "r311_base20.json")))
        return {m: np.array(d[m]["S"], float) for m in ("pcmci", "lasso")}
    d = json.load(open(os.path.join(OUT, "base_best.json")))
    return {m: np.array(d[str(N)][m]["S"], float) for m in ("pcmci", "lasso")}


def one_eval(Wk, W, Xtr, Xte, N, K, thr):
    pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
    n_true = int((W > 0.01).sum())
    t0 = time.perf_counter()
    r = Z.evaluate_dec8(Wk, Xtr, Xte, N)
    tp = int(sum(1 for (i, j) in pairs if Wk[i, j] > 0 and W[i, j] > 0.01))
    fp = int((Wk > 0).sum()) - tp
    fn = n_true - tp
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return dict(K=K, thr=thr, tp=tp, fp=fp, fn=fn, f1=round(f1, 4),
                lam=float(r["lam"]), val=round(float(r["val"]), 3),
                vps=round(float(r["vps"]), 3), q1=round(float(r["q1"]), 3),
                q3=round(float(r["q3"]), 3), vps_mean=round(float(r["vps_mean"]), 3),
                nfeat=round(float(r["nfeat"]), 2),
                zero_indegree=int(r["zero_indegree"]),
                t=round(time.perf_counter() - t0, 2))


def _init(N, method):
    """Worker initializer: load the record + ranking once per process."""
    W, Xtr, Xte = exp.load_repo(N)
    S = load_scores(N)[method]
    pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
    vals = np.array([S[i, j] for i, j in pairs])
    order = np.argsort(-vals, kind="stable")
    _G.update(N=N, method=method, W=W, Xtr=Xtr, Xte=Xte, pairs=pairs,
              vals=vals, order=order)


def _work(K):
    N = _G["N"]
    pairs, order, vals = _G["pairs"], _G["order"], _G["vals"]
    Wk = np.zeros((N, N))
    for t in order[:K]:
        i, j = pairs[t]
        Wk[i, j] = 1.0
    return one_eval(Wk, _G["W"], _G["Xtr"], _G["Xte"], N, K,
                    float(vals[order[K - 1]]))


def run(N, methods, workers):
    W, Xtr, Xte = exp.load_repo(N)
    pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
    grid = list(range(1, N * (N - 1) + 1)) if N < 20 else GRID20
    n_true = int((W > 0.01).sum())
    OUTPATH = outpath_of(N)
    allres = json.load(open(OUTPATH)) if os.path.exists(OUTPATH) else {}
    for m in methods:
        S = load_scores(N)[m]
        vals = np.array([S[i, j] for i, j in pairs])
        order = np.argsort(-vals, kind="stable")
        ranks = {tuple(pairs[t]): r + 1 for r, t in enumerate(order)}
        k_cov = max(ranks[(i, j)] for (i, j) in pairs if W[i, j] > 0.01)
        sig = hashlib.sha256(np.ascontiguousarray(S).tobytes()).hexdigest()[:16]
        d = allres.get(str(N), {}).get(m, {})
        rows = d.get("rows", [])
        if rows and d.get("score_sig") != sig:
            print(f"  N={N} {m}: score matrix changed "
                  f"({d.get('score_sig')} -> {sig}); discarding cached rows", flush=True)
            rows = []
            allres.setdefault(str(N), {}).pop(m, None)   # r472: drop old kcov_eval too
            d = {}
        elif rows and d.get("proto_sig") not in (None, PROTO_SIG):
            print(f"  N={N} {m}: evaluation protocol changed "
                  f"({d.get('proto_sig')} -> {PROTO_SIG}); discarding cached rows", flush=True)
            rows = []
            allres.setdefault(str(N), {}).pop(m, None)
            d = {}
        done = {r["K"] for r in rows}
        todo = [K for K in grid if K not in done]
        print(f"=== N={N} {m}: k_cov={k_cov} n_true={n_true} grid={len(grid)} "
              f"done={len(done)} todo={len(todo)} workers={workers}", flush=True)

        def save():
            rows.sort(key=lambda r: r["K"])
            allres.setdefault(str(N), {})[m] = dict(
                rows=rows, k_cov=k_cov, score_sig=sig,
                proto_sig=PROTO_SIG,
                kcov_eval=allres.get(str(N), {}).get(m, {}).get("kcov_eval"),
                grid=grid, n_true=n_true)
            json.dump(allres, open(OUTPATH, "w"), indent=1)

        if todo:
            if workers > 1:
                from concurrent.futures import ProcessPoolExecutor, as_completed
                with ProcessPoolExecutor(max_workers=workers,
                                         initializer=_init,
                                         initargs=(N, m)) as ex:
                    futs = {ex.submit(_work, K): K for K in todo}
                    for fu in as_completed(futs):
                        row = fu.result()
                        rows.append(row)
                        save()
                        print(f"  N={N} {m:6s} K={row['K']:3d} val={row['val']:7.2f} "
                              f"vps={row['vps']:6.1f} fn={row['fn']:2d} fp={row['fp']:3d} "
                              f"({row['t']:.1f}s)", flush=True)
            else:
                _init(N, m)
                for K in todo:
                    row = _work(K)
                    rows.append(row)
                    save()
                    print(f"  N={N} {m:6s} K={row['K']:3d} val={row['val']:7.2f} "
                          f"vps={row['vps']:6.1f} fn={row['fn']:2d} fp={row['fp']:3d} "
                          f"({row['t']:.1f}s)", flush=True)
        save()
        # exact K_cov evaluation if it is not on the grid
        kc = allres[str(N)][m].get("kcov_eval")
        if k_cov not in grid and kc is None:
            Wk = np.zeros((N, N))
            for t in order[:k_cov]:
                i, j = pairs[t]
                Wk[i, j] = 1.0
            kc = one_eval(Wk, W, Xtr, Xte, N, k_cov, float(vals[order[k_cov - 1]]))
            allres[str(N)][m]["kcov_eval"] = kc
            json.dump(allres, open(OUTPATH, "w"), indent=1)
            print(f"  N={N} {m:6s} Kcov={k_cov} val={kc['val']:.2f} "
                  f"vps={kc['vps']:.1f} ({kc['t']:.1f}s)", flush=True)
    print(f"DONE N={N} {methods}", flush=True)


if __name__ == "__main__":
    N = int(sys.argv[1])
    methods = sys.argv[2].split(",") if len(sys.argv) > 2 else ["pcmci", "lasso"]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    run(N, methods, workers)
