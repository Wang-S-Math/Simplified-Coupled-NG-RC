# -*- coding: utf-8 -*-
"""r303: faithful reproduction of Zhang & Wang 2025 (PRE 112, 054226)
topology-inference route on the SCNG-RC model.

Their recipe (Steps 1-5, Methods 1-4), mapped term by term:
  * Step 1-4: for every ordered pair (i,j) fit a one-step predictor of node i
    from its own delayed states + the delayed states of candidate j (T2
    library, scng mask, screening penalty lambda=1e-4 as in our Sec 4.5) and
    record the IN-SAMPLE training error DeltaE_{i,j} on the fit block
    (t = Q0+1 .. end of the 10k training window).  NO self-baseline
    subtraction, NO variance normalisation: raw summed-square error, as in
    their Eq. for DeltaE_{i,j}.
  * Step 5 / Methods (applied row-wise on DeltaE_{i,j}):
      M1  keep j if DeltaE < row mean
      M2  keep j if DeltaE < (row max + row min)/2
      M3  keep j if DeltaE / row max < E_e,  E_e = 0.95
      M4  surrogate threshold: FFT phase-randomised surrogates of each driver
          channel (5 realisations), refit every pair against the surrogate,
          pool all surrogate errors, threshold = mean - 10*std, keep j if
          DeltaE_real < threshold.
  * Each selected graph is evaluated with the authoritative Dec-8 closed-loop
    estimator (run_zj_table_r274.evaluate_dec8: fit 10k / val 4k, lambda
    1e-1..1e-10 by validation rollout, test VPS median over 20 starts, cap
    600, no window scaling) plus TP/FP/FN/F1 vs the true adjacency.
Self-checks (protocol integrity): N=7 truth VPS 371.5, N=10 truth 340.0.

Usage (project interpreter, single BLAS thread):
  python run_zw2025_repro.py [N ...]      # default: 7 10 20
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
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from scngrc import core, exp
import run_zj_table_r274 as Z

OUT = os.path.join(_ROOT, "results", "zw2025_repro.json")
D, K, Q0 = 3, 3, 100
LAM_SCR = 1e-4          # screening penalty, same as Sec. 4.5
N_SURR = 5              # surrogate realisations for M4
E_E = 0.95              # M3 default
SEED = 2025


def train_mse(tr, i, j, Xj=None):
    """In-sample summed-square one-step MSE of node i with candidate driver j.

    Xj: optional surrogate driver block (len(tr), D); None = real states of j.
    """
    cols = [np.roll(tr[:, i * D:(i + 1) * D], s, axis=0) for s in range(K)]
    drv = tr[:, j * D:(j + 1) * D] if Xj is None else Xj
    cols += [np.roll(drv, s, axis=0) for s in range(K)]
    V = np.concatenate(cols, axis=1)
    F = core.design(V, "scng", D, K, 1)
    y = tr[Q0 + 1:, i * D:(i + 1) * D]
    G, B = exp.gram_bank(F[Q0:-1], y)
    w = core.solve_from_gram(G, B, LAM_SCR)
    r = F[Q0:-1] @ w.T - y
    return float(np.mean(np.sum(r * r, axis=1)))   # raw, Z&W style


def surrogate_block(X, rng):
    """FFT phase randomisation per channel (power spectrum preserved)."""
    Fs = np.fft.rfft(X, axis=0)
    mag = np.abs(Fs)
    ph = np.exp(2j * np.pi * rng.random(mag.shape))
    ph[0] = 1.0
    Zs = np.fft.irfft(mag * ph, n=X.shape[0], axis=0)
    return Zs


def scores(tr, rng):
    """DeltaE matrix (raw in-sample) + pooled surrogate error list."""
    n = tr.shape[1] // D
    DE = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if j != i:
                DE[i, j] = train_mse(tr, i, j)
    surr = []
    t0 = time.perf_counter()
    for rep in range(N_SURR):
        S = [surrogate_block(tr[:, j * D:(j + 1) * D], rng) for j in range(n)]
        for i in range(n):
            for j in range(n):
                if j != i:
                    surr.append(train_mse(tr, i, j, Xj=S[j]))
    print(f"    surrogate pass {time.perf_counter() - t0:5.1f}s "
          f"({N_SURR * n * (n - 1)} fits)", flush=True)
    return DE, surr


def rowmask(DE, method):
    n = DE.shape[0]
    keep = np.zeros_like(DE, dtype=bool)
    for i in range(n):
        row = np.array([DE[i, j] if j != i else np.inf for j in range(n)])
        fin = row[np.isfinite(row)]
        if method == "M1":
            thr = fin.mean()
        elif method == "M2":
            thr = 0.5 * (fin.max() + fin.min())
        elif method == "M3":
            thr = E_E * fin.max()
        else:
            raise ValueError(method)
        keep[i] = row < thr
        keep[i, i] = False
    return keep


def evaluate_graph(Wk, W, Xtr, Xte, N, tag, res):
    pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
    tp = int(sum(1 for (i, j) in pairs if Wk[i, j] > 0 and W[i, j] > 0.01))
    fp = int((Wk > 0).sum()) - tp
    fn = int((W > 0.01).sum()) - tp
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    t0 = time.perf_counter()
    r = Z.evaluate_dec8(Wk, Xtr, Xte, N)
    row = dict(method=tag, edges=int((Wk > 0).sum()), tp=tp, fp=fp, fn=fn,
               f1=round(f1, 3), zero_indegree=r["zero_indegree"],
               vps=round(r["vps"], 1), q1=round(r["q1"], 1),
               q3=round(r["q3"], 1), vps_mean=round(r["vps_mean"], 1),
               t_eval=round(time.perf_counter() - t0, 1))
    res["rows"].append(row)
    print(f"  N={N} {tag:4s} E={row['edges']:4d} TP/E={tp}/{tp + fn} "
          f"FP={fp:4d} F1={f1:5.3f} VPS={row['vps']:6.1f} "
          f"[{row['q1']},{row['q3']}] zid={row['zero_indegree']} "
          f"({row['t_eval']}s)", flush=True)


def auc(s, lab):
    s = np.asarray(s, float).ravel()
    lab = np.asarray(lab, bool).ravel()
    pos, neg = s[lab], s[~lab]
    return float((np.sum(pos[:, None] > neg[None, :])
                  + 0.5 * np.sum(pos[:, None] == neg[None, :]))
                 / (len(pos) * len(neg)))


def run(N):
    W, Xtr, Xte = exp.load_repo(N)
    tr = Xtr[:Z.N_TR]
    rng = np.random.default_rng(SEED)
    res = {"true_edges": int((W > 0.01).sum()), "rows": []}

    truth = Z.evaluate_dec8(W, Xtr, Xte, N)
    res["rows"].append(dict(method="truth", edges=res["true_edges"], tp=-1,
                            fp=-1, fn=-1, f1=1.0,
                            zero_indegree=truth["zero_indegree"],
                            vps=round(truth["vps"], 1),
                            q1=round(truth["q1"], 1),
                            q3=round(truth["q3"], 1),
                            vps_mean=round(truth["vps_mean"], 1)))
    print(f"  N={N} truth VPS={truth['vps']:6.1f}", flush=True)

    t0 = time.perf_counter()
    DE, surr = scores(tr, rng)
    res["t_screen"] = round(time.perf_counter() - t0, 1)
    mask = ~np.eye(N, dtype=bool)
    res["auc_minusDE"] = round(auc(-DE[mask], (W > 0.01)[mask]), 3)
    print(f"  N={N} scoring done ({res['t_screen']}s), "
          f"AUC(-DE)={res['auc_minusDE']}", flush=True)

    for m in ("M1", "M2", "M3"):
        Wk = rowmask(DE, m).astype(float)
        evaluate_graph(Wk, W, Xtr, Xte, N, m, res)

    s = np.asarray(surr)
    thr4 = float(s.mean() - 10.0 * s.std())
    res["m4_threshold"] = thr4
    res["m4_surr_mean"] = float(s.mean())
    res["m4_surr_std"] = float(s.std())
    Wk = ((DE < thr4) & mask).astype(float)
    print(f"  M4 threshold={thr4:.6g} (surr mean={s.mean():.6g} "
          f"std={s.std():.6g})", flush=True)
    evaluate_graph(Wk, W, Xtr, Xte, N, "M4", res)

    # fair variant: surrogate calibration kept, multiplier relaxed to 1
    # (the x10 factor is tuned to their RC error distribution; here the
    # surrogate spread is ~18% of its mean so mean-10std < 0 -> empty graph)
    thr4b = float(s.mean() - s.std())
    res["m4b_threshold"] = thr4b
    Wk = ((DE < thr4b) & mask).astype(float)
    print(f"  M4b threshold={thr4b:.6g}", flush=True)
    evaluate_graph(Wk, W, Xtr, Xte, N, "M4b", res)
    return res


if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[1:]] or [7, 10, 20]
    out = {"protocol": "Z&W 2025 Steps1-5/M1-4 on SCNG-RC predictor: raw "
                       "in-sample DeltaE (T2 scng, lam 1e-4), row-wise "
                       "thresholds; M4 = FFT phase-randomised surrogates x5, "
                       "thr = mean-10std; graphs evaluated with the "
                       "authoritative Dec-8 closed-loop estimator"}
    if os.path.exists(OUT):
        out.update(json.load(open(OUT)))
    out["sizes"] = sorted(set(out.get("sizes", [])) | set(Ns))
    for N in Ns:
        print(f"=== N={N}", flush=True)
        out[str(N)] = run(N)
        json.dump(out, open(OUT, "w"), indent=1)
        print(f"wrote {OUT}", flush=True)
    print("ALL DONE", flush=True)
