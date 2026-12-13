# -*- coding: utf-8 -*-
"""E9a : SINDy (STLSQ) as a TOPOLOGY-INFERENCE baseline for tab:basecomp.

Why
---
Reviewer 3 named SINDy explicitly ("PCMCI, transfer entropy, SINDy/LASSO").
Table XV so far has PCMCI, transfer entropy and LASSO-Granger; the OMP row of
Table VI is a READOUT SOLVER on the prediction task and is not a substitute.
This script runs the real thing: sparse identification of the node dynamics
with sequentially thresholded least squares (STLSQ, the standard SINDy
optimizer), then builds a directed edge score from the sparse coefficient
blocks, exactly parallel to how the LASSO-Granger row scores coefficient mass.

Protocol (all choices fixed and reportable)
  * fit block  : Xtr[:10000]                    (same block as the baselines)
  * selection  : Xtr[10000:12000] (2000 rows)   (same block as lasso_v's)
  * derivative : second-order central difference, dt = 0.02 (fixed)
  * dictionary : [1, x(t)] + all quadratic monomials of the CURRENT state of
                 all N nodes  (N=7: 1+21+231=253; N=10: 1+30+465=496)
  * optimizer  : STLSQ -- least squares on all columns, then sweep a support
                 threshold tau over a log grid, refit least squares on
                 |xi| > tau, keep the tau minimising the DERIVATIVE mean
                 squared error on the selection block, refit once on the
                 final support
  * edge score : s_ij = Frobenius L2 norm of the sub-block of Xi_i holding
                 every retained coefficient whose monomial touches node j
  * scoring    : AUC over ordered pairs against W > 0.01; the operating point
                 is the same FPR <= 5% rule of point (iv); wall clock is
                 single-threaded (pinned before numpy loads)
Writes results/sindy_infer.json with the score matrices (for the bootstrap CI
script) and the per-size metrics.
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
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, json, time
import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp

D, K, Q0 = 3, 3, 100
DT = 0.02
N_TR, N_VA = 10000, 2000
TAUS = 10.0 ** np.arange(0.0, -6.01, -0.25)
OUT = os.path.join(_ROOT, "results")


def auc(s, lab):
    pos, neg = s[lab], s[~lab]
    return float((np.sum(pos[:, None] > neg[None, :])
                  + 0.5 * np.sum(pos[:, None] == neg[None, :]))
                 / (len(pos) * len(neg)))


def operating_point(S, W, alpha=0.05):
    """Same rule as run_base_table.py: most permissive threshold with the
    false-positive rate within alpha of the non-edges."""
    N = S.shape[0]
    m = ~np.eye(N, dtype=bool)
    lab = (W > 0.01) & m
    s = S[m]
    y = lab[m]
    n_neg, n_pos = int((~y).sum()), int(y.sum())
    allow = int(np.floor(alpha * n_neg))
    order = np.argsort(-s, kind="mergesort")
    best = None
    for k in range(len(s)):
        fp = int((~y[order[:k + 1]]).sum())
        if fp > allow:
            break
        tp = int((y[order[:k + 1]]).sum())
        best = (tp, fp, n_pos - tp, tp / n_pos, float(s[order[k]]))
    if best is None:
        best = (0, 0, n_pos, 0.0, float(s[order[0]]) + 1.0)
    return best, n_pos, n_neg


def dictionary(X):
    """[1, x] + all degree-2 monomials x_a*x_b (a <= b).  Returns Theta and a
    boolean touch matrix (n_cols, N): a column touches node j if any variable
    in it belongs to node j (a pair x_a x_b with a in node j and b in node k
    touches BOTH, exactly the index set I(j) of the L2 block score)."""
    n, L = X.shape
    ii, jj = np.triu_indices(L, 0)
    Th = np.empty((n, 1 + L + len(ii)))
    Th[:, 0] = 1.0
    Th[:, 1:1 + L] = X
    Th[:, 1 + L:] = X[:, ii] * X[:, jj]
    Nn = L // D
    touch = np.zeros((1 + L + len(ii), Nn), bool)
    # TWO advanced indices (row array + column array) so numpy pairs them
    # elementwise.  With ONE advanced index beside a basic slice numpy
    # broadcasts the pair as an outer combination and sets every column of
    # the block, which made every touch row [True]*Nn (column sums 252/495
    # instead of 63/121) and every off-diagonal edge score identical.
    touch[np.arange(1, 1 + L), np.arange(L) // D] = True
    rows = np.arange(1 + L, 1 + L + len(ii))
    touch[np.concatenate([rows, rows]),
          np.concatenate([ii // D, jj // D])] = True
    # one column per node: D linear + every quadratic monomial whose pair
    # touches one of the node's D variables  =  D + [C(L+1,2) - C(L-D+1,2)]
    per_node = D + (L * (L + 1) - (L - D) * (L - D + 1)) // 2
    assert (touch.sum(0) == per_node).all(), touch.sum(0)
    return Th, touch


def stlsq(Th, Yd, Thv, Ydv):
    """STLSQ on one target block: LS fit, sweep tau on |coef|, refit on the
    support, keep the tau with the smallest validation MSE.  Returns the
    final coefficient matrix (p, m) and the selected tau."""
    coef, *_ = np.linalg.lstsq(Th, Yd, rcond=None)
    best = (np.inf, None, TAUS[0])
    for tau in TAUS:
        supp = np.abs(coef) > tau              # (p, m), per-column supports
        c2 = np.zeros_like(coef)               # exactly PySINDy STLSQ: refit
        for c in range(coef.shape[1]):         # least squares on each support
            sc = supp[:, c]
            if sc.any():
                c2[sc, c] = np.linalg.lstsq(Th[:, sc], Yd[:, c], rcond=None)[0]
        mse = float(np.mean(((Thv @ c2) - Ydv) ** 2))
        if mse < best[0]:
            best = (mse, c2, float(tau))
    return best[1], best[2], best[0]


def run(N):
    W, Xtr, _ = exp.load_repo(N)
    tr, va = Xtr[:N_TR], Xtr[N_TR:N_TR + N_VA]

    # second-order central difference on both blocks (drop 1 row each end)
    Dtr = (tr[2:] - tr[:-2]) / (2.0 * DT)
    Dva = (va[2:] - va[:-2]) / (2.0 * DT)

    Th, touch = dictionary(tr[1:-1])
    Thv, _ = dictionary(va[1:-1])

    S = np.zeros((N, N))
    taus = []
    t0 = time.perf_counter()
    for i in range(N):
        Yd = Dtr[:, i * D:(i + 1) * D]
        Ydv = Dva[:, i * D:(i + 1) * D]
        Xi, tau, mse = stlsq(Th, Yd, Thv, Ydv)
        taus.append(tau)
        for j in range(N):
            if j == i:
                continue
            blk = touch[:, j]
            S[i, j] = float(np.linalg.norm(Xi[blk]))
    cost = time.perf_counter() - t0

    m = ~np.eye(N, dtype=bool)
    lab = (W > 0.01)[m]
    a = auc(S[m], lab)
    (tp, fp, fn, cov, thr), n_pos, n_neg = operating_point(S, W)
    row = dict(AUC=a, t=cost, TP=int(tp), FP=int(fp), FN=int(fn),
               cov=float(cov), theta=float(thr), n_pos=int(n_pos),
               n_neg=int(n_neg), taus=[float(x) for x in taus],
               ndict=int(Th.shape[1]), nfit_rows=int(Th.shape[0]),
               nsel_rows=int(Thv.shape[0]))
    print(f"N={N}: SINDy-STLSQ AUC={a:.3f}  t={cost:.1f}s  "
          f"cov={tp}/{n_pos} miss={fn} theta={thr:.4g}  "
          f"taus={[f'{x:.2g}' for x in taus]}", flush=True)
    return S, row


if __name__ == "__main__":
    res = {}
    for N in (7, 10):
        S, row = run(N)
        row["S"] = S.tolist()
        res[str(N)] = row
    json.dump(res, open(f"{OUT}/sindy_infer.json", "w"), indent=1)
    print("wrote", f"{OUT}/sindy_infer.json", flush=True)
