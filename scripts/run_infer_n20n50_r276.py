# -*- coding: utf-8 -*-
"""Inference table (Table~tab:inferfpr protocol) extended to N = 20 and N = 50.

The scoring matrix for these sizes already exists: run_infer20.py drove
run_infer.infer() -- byte-identical criterion to the N = 7 / N = 10 records --
and archived W / G_in / G_out in results/infer_extra.json.  What was never
done is to push those candidate graphs through the unified estimator of
run_infer_table_unified.evaluate() so that their VPS is directly comparable
with the N = 7 / N = 10 rows of the table (fit 10 000, validate on the rest,
lambda grid 1e-1..1e-10 in half-decades chosen by validation rollout, re-solve
with solve_from_gram, 20 test starts linspace(5, len(Xte)-600-5, 20), median
[q1, q3] under a 600-step cap).

This driver does exactly that and nothing else.  It imports the estimator,
fpr_threshold and counts from run_infer_table_unified verbatim, so the only
thing that changes is the network size and where the score matrix is read from.
For each size it reports the three rows that are comparable across the table:

    * ground-truth reference         (structure = Wtrue)
    * out-of-sample rowmax rho=0.10  (the deployable row-relative rule)
    * out-of-sample abs FPR <= 5%    (post-hoc ROC reference, needs labels)

Usage
-----
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        python run_infer_n20n50_r276.py            # both sizes
    ... run_infer_n20n50_r276.py 20                # one size
"""
from __future__ import annotations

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
from scngrc import exp
import run_infer_table_unified as T   # verbatim estimator / thresholds

OUT = os.path.join(_ROOT, "results")
EXTRA = json.load(open(f"{OUT}/infer_extra.json"))


def run(N, rowmax_rho=0.10, fpr_max=0.05):
    Wtrue, Xtr, Xte = exp.load_repo(N)
    G_out = np.array(EXTRA[str(N)]["G_out"])   # out-of-sample g_ij (fixed lambda)
    assert np.array_equal((np.array(EXTRA[str(N)]["W"]) > 0.01), (Wtrue > 0.01)), \
        f"infer_extra W != load_repo W for N={N}"
    n_true = int((Wtrue > 0.01).sum())
    print(f"=== N={N}  true edges {n_true}  "
          f"ordered pairs {N*(N-1)}  non-edges {N*(N-1)-n_true}", flush=True)
    rows = []

    def add(tag, Wpred, meta):
        t0 = time.perf_counter()
        r = T.evaluate(Wpred, Xtr, Xte, N)
        print(f"  {tag:36s} lam={r['lam']:.0e} F={r['nfeat']:6.1f} "
              f"VPS={r['vps']:6.1f} [{r['q1']:.0f},{r['q3']:.0f}] "
              f"mean={r['vps_mean']:6.1f} E1={r['e1']:.2e} "
              f"zero-in={r['zero_indegree']} "
              f"({time.perf_counter() - t0:6.1f}s)", flush=True)
        rows.append(dict(rule=tag, **meta, **r))

    # ground-truth reference
    add("truth", Wtrue, dict(edges=n_true, fp=0, fn=0, f1=1.0))

    # out-of-sample row-relative rule at rho (the deployable row)
    c = T.counts(G_out, Wtrue, "rowmax", rowmax_rho)
    add(f"out-of-sample rowmax rho={rowmax_rho}", c["pred"].astype(float),
        {k: v for k, v in c.items() if k != "pred"})

    # out-of-sample absolute threshold at empirical FPR <= fpr_max (post-hoc)
    th = T.fpr_threshold(G_out, Wtrue, fpr_max)
    c = T.counts(G_out, Wtrue, "abs", th)
    add(f"out-of-sample abs rho={th:.4f} (FPR<={fpr_max})",
        c["pred"].astype(float),
        {k: v for k, v in c.items() if k != "pred"}
        | dict(fpr_max=fpr_max,
               fpr=round(c["fp"] / max(1, N * (N - 1) - n_true), 4)))

    return rows


if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[1:]] or [20, 50]
    res = {"protocol": dict(
        n_fit=T.N_TR, n_roll=T.N_ROLL, n_starts=T.N_ST, cap=T.N_ROLL,
        val_starts="arange(200, len(va)-400, 200)",
        test_starts="linspace(5, len(Xte)-600-5, 20)",
        lam_grid=[float(x) for x in T.LAMS],
        score="infer_extra.json G_out (run_infer.infer, fixed lambda=1e-4)",
        estimator="run_infer_table_unified.evaluate (verbatim)")}
    for N in Ns:
        res[str(N)] = run(N)
    out = f"{OUT}/infer_table_n20n50.json"
    json.dump(res, open(out, "w"), indent=1)
    print("\nwrote", out)
