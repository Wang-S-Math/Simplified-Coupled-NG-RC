# -*- coding: utf-8 -*-
"""r305: improved Granger-inspired score.

Same T2 fit as the faithful reproduction (scng library, screening penalty
lambda = 1e-4, fitted on the 10k training block), but the score is computed
in two directions:

  * DE_val : one-step residual measured on the VALIDATION block
             (Xtr[10000:14000], the same block evaluate_dec8 uses for
             lambda selection), never the test block.  Removes the
             in-sample optimism of the raw training error.
  * row-centred variants : s_rc = -(log DE - rowmean(log DE)) which
             remove the target-node scale confound that dominates the
             global ranking of the raw score.

Score variants stored (all from the SAME fits, no extra training cost):
  de_raw   : s = -DE_val                    (out-of-sample raw)
  de_raw_rc: s = -(log DE_val - rowmean)    (out-of-sample row-centred)
  in_raw_rc: s = -(log DE_in  - rowmean)    (in-sample row-centred)
DE_in is recomputed here and self-checked against out/zw_scores.json.

For every variant: training/val-block AUC + node-bootstrap CI, the M1
row-mean rule (applied to DE_val and DE_in respectively) and the
retrospective ROC point (FPR <= 5%), each closed-loop evaluated with the
authoritative Dec-8 estimator.

Usage: python run_zw_improved.py [N ...]     # default 7 10 20 50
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
from run_infer import auc
from run_base_table import operating_point
from run_auc_bootstrap import node_bootstrap

OUT = os.path.join(_ROOT, "results", "zw_scores_val.json")
REF = os.path.join(_ROOT, "results", "zw_scores.json")
D, K, Q0 = 3, 3, 100
LAM_SCR = 1e-4


def fit_pair(tr, va, i, j):
    """Fit T2 predictor of node i driven by j on tr; return (in, val) MSE.

    Fit block bookkeeping is identical to run_zw2025_repro.train_mse.
    The validation residual uses the same lagged design built from the
    validation rows (one-step, states observed), Q0 warm-up dropped.
    """
    def design(X):
        cols = [np.roll(X[:, i * D:(i + 1) * D], s, axis=0) for s in range(K)]
        cols += [np.roll(X[:, j * D:(j + 1) * D], s, axis=0) for s in range(K)]
        V = np.concatenate(cols, axis=1)
        return core.design(V, "scng", D, K, 1)

    Ft = design(tr)
    y = tr[Q0 + 1:, i * D:(i + 1) * D]
    G, B = exp.gram_bank(Ft[Q0:-1], y)
    w = core.solve_from_gram(G, B, LAM_SCR)
    rin = Ft[Q0:-1] @ w.T - y
    mse_in = float(np.mean(np.sum(rin * rin, axis=1)))

    Fv = design(va)
    yv = va[Q0 + 1:, i * D:(i + 1) * D]
    rv = Fv[Q0:-1] @ w.T - yv
    mse_val = float(np.mean(np.sum(rv * rv, axis=1)))
    return mse_in, mse_val


def row_centre(DE, mask):
    """-(log score minus off-diagonal row mean); diagonal set to 0.

    Log is taken off-diagonal only (the zero diagonal would be -inf).
    """
    n = DE.shape[0]
    L = np.zeros_like(DE)
    L[mask] = np.log(DE[mask])
    rc = np.zeros_like(DE)
    for i in range(n):
        rc[i] = -(L[i] - np.mean(L[i][mask[i]]))
    np.fill_diagonal(rc, 0.0)
    return rc


def rowmask(DE):
    """M1 as in the faithful reproduction: keep DE_ij < arithmetic row mean."""
    n = DE.shape[0]
    keep = np.zeros_like(DE, dtype=bool)
    for i in range(n):
        row = np.array([DE[i, j] if j != i else np.inf for j in range(n)])
        fin = row[np.isfinite(row)]
        keep[i] = row < fin.mean()
        keep[i, i] = False
    return keep


def graph_eval(Wk, W, Xtr, Xte, N):
    pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
    tp = int(sum(1 for (i, j) in pairs if Wk[i, j] > 0 and W[i, j] > 0.01))
    fp = int((Wk > 0).sum()) - tp
    fn = int((W > 0.01).sum()) - tp
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    r = Z.evaluate_dec8(Wk, Xtr, Xte, N)
    return dict(tp=tp, fp=fp, fn=fn, f1=round(f1, 3),
                edges=int((Wk > 0).sum()), zero_indegree=r["zero_indegree"],
                vps=round(r["vps"], 1), q1=round(r["q1"], 1),
                q3=round(r["q3"], 1))


def run(N):
    W, Xtr, Xte = exp.load_repo(N)
    tr, va = Xtr[:Z.N_TR], Xtr[Z.N_TR:]
    n = N
    mask = ~np.eye(n, dtype=bool)
    lab = (W > 0.01)

    t0 = time.perf_counter()
    DE_in = np.zeros((n, n))
    DE_val = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if j != i:
                DE_in[i, j], DE_val[i, j] = fit_pair(tr, va, i, j)
    t = time.perf_counter() - t0
    print(f"N={N}: paired fits {t:.1f}s", flush=True)

    # self-check against the archived in-sample scores (same protocol)
    ref = json.load(open(REF))[str(N)]
    dmax = float(np.max(np.abs(DE_in - np.array(ref["DE"], float))[mask]))
    print(f"  in-sample self-check max|diff| vs zw_scores: {dmax:.3e}",
          flush=True)

    res = {"t_screen": round(t, 1), "in_selfcheck_maxdiff": dmax,
           "DE_val": DE_val.tolist(), "DE_in": DE_in.tolist()}

    variants = {
        "de_raw":    -DE_val,
        "de_raw_rc": row_centre(DE_val, mask),
        "in_raw_rc": row_centre(DE_in, mask),
    }
    for name, S in variants.items():
        a = auc(S[mask], lab[mask])
        lo, hi, _ = node_bootstrap(S, W)
        (tp5, fp5, fn5, cov, thr), n_pos, n_neg = operating_point(S, W)
        Wk5 = ((S >= thr) & mask).astype(float)
        r5 = graph_eval(Wk5, W, Xtr, Xte, N)
        res[name] = {"AUC": round(a, 3),
                     "CI": [round(lo, 3), round(hi, 3)],
                     "ROC5": dict(cov=round(cov, 3), thr=float(thr),
                                  **r5)}
        print(f"  {name}: AUC={a:.3f} CI[{lo:.3f},{hi:.3f}] "
              f"ROC5 tp={tp5}/{n_pos} fp={fp5} thr={thr:.3g} "
              f"VPS={r5['vps']}", flush=True)

    # M1 row-mean rule on the new (validation) error matrix
    Wk = rowmask(DE_val).astype(float)
    res["M1_val"] = graph_eval(Wk, W, Xtr, Xte, N)
    print(f"  M1_val: E={res['M1_val']['edges']} "
          f"TP={res['M1_val']['tp']} FP={res['M1_val']['fp']} "
          f"F1={res['M1_val']['f1']} VPS={res['M1_val']['vps']}", flush=True)
    return res


if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[1:]] or [7, 10, 20, 50]
    out = {"protocol": "improved Granger-inspired score: same T2 scng fit "
                       "(lam 1e-4, 10k training block), score on validation "
                       "block Xtr[10000:14000] (never test); row-centred "
                       "variants subtract the row mean of log DE; AUC/CIs "
                       "from node bootstrap; ROC5 retrospective FPR<=5%; all "
                       "graphs via evaluate_dec8 (Dec-8 authoritative)",
           "variants": ["de_raw", "de_raw_rc", "in_raw_rc", "M1_val"]}
    if os.path.exists(OUT):
        out.update(json.load(open(OUT)))
    for N in Ns:
        print(f"=== N={N}", flush=True)
        out[str(N)] = run(N)
        json.dump(out, open(OUT, "w"), indent=1)
        print(f"wrote {OUT}", flush=True)
    print("ALL DONE", flush=True)
