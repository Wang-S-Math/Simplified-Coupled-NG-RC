# -*- coding: utf-8 -*-
"""In-sample screening on the sparse N=20 / N=50 baselines, with lenient and
cover-all thresholds (r278).

Background
----------
Table~tab:inferlarge (r276) screened N=20 / N=50 with the *out-of-sample*
score G_out (the deployable rule).  On those sparse graphs
(density 0.147 / 0.062) the out-of-sample AUC drops to 0.88 / 0.84, so the
operating points keep only ~43/56 and ~108/151 true edges and the resulting
VPS is far below the ground-truth reference (51 vs 320, 45 vs 269).

The in-sample score G_in ranks the same pairs far better (AUC_in = 0.998 /
0.996).  This driver asks: if we accept a *lenient* absolute threshold on
G_in -- up to and including the threshold that covers every true edge -- does
the recovered graph predict better, i.e. does VPS rise toward the reference?

It changes ONLY the score matrix (G_in instead of G_out) and the threshold
rule (lenient / cover-all); the estimator is run_infer_table_unified.evaluate
verbatim (fit 10 000, validate on the rest, lambda grid 1e-1..1e-10 half-decades
by validation rollout, solve_from_gram, 20 test starts, 600-step cap, median
[q1,q3]).  Rows reported per size:

    * ground-truth reference                (structure = Wtrue)
    * in-sample abs FPR <= 0.05 / 0.15 / 0.25  (post-hoc, uses labels)
    * in-sample cover-all                   (threshold = weakest true edge; FN=0)

For context the out-of-sample rowmax rho=0.10 VPS from r276 is written into the
JSON meta but not recomputed here.

Usage
-----
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
        python run_infer_insample_r278.py          # both sizes
    ... run_infer_insample_r278.py 20              # one size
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


def run(N, fprs=(0.05, 0.15, 0.25)):
    Wtrue, Xtr, Xte = exp.load_repo(N)
    G_in = np.array(EXTRA[str(N)]["G_in"])   # in-sample g_ij (fixed lambda)
    assert np.array_equal((np.array(EXTRA[str(N)]["W"]) > 0.01), (Wtrue > 0.01)), \
        f"infer_extra W != load_repo W for N={N}"
    mask = ~np.eye(N, dtype=bool)
    pos = (Wtrue > 0.01) & mask
    neg = ~(Wtrue > 0.01) & mask
    n_true = int(pos.sum())
    n_neg = int(neg.sum())
    dens = n_true / (N * (N - 1))
    print(f"=== N={N}  true edges {n_true}  density {dens:.3f}  "
          f"non-edges {n_neg}  AUC_in={EXTRA[str(N)]['AUC_in']:.3f}  "
          f"AUC_out={EXTRA[str(N)]['AUC_out']:.3f}", flush=True)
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

    # in-sample absolute threshold at empirical FPR <= fpr (post-hoc, labels)
    for fmax in fprs:
        th = T.fpr_threshold(G_in, Wtrue, fmax)
        c = T.counts(G_in, Wtrue, "abs", th)
        add(f"in-sample abs rho={th:.4f} (FPR<={fmax})", c["pred"].astype(float),
            {k: v for k, v in c.items() if k != "pred"}
            | dict(fpr_max=fmax,
                   fpr=round(c["fp"] / max(1, n_neg), 4)))

    # in-sample cover-all: threshold = weakest true-edge score (FN = 0 by
    # construction); this is the most lenient rule that still keeps the graph
    # finite -- every true edge is present, recall is 1.0.
    th_all = float(G_in[pos].min())
    c = T.counts(G_in, Wtrue, "abs", th_all)
    add(f"in-sample cover-all rho={th_all:.4f}", c["pred"].astype(float),
        {k: v for k, v in c.items() if k != "pred"}
        | dict(fpr=round(c["fp"] / max(1, n_neg), 4), recall=1.0))

    return rows


if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[1:]] or [20, 50]
    res = {"protocol": dict(
        n_fit=T.N_TR, n_roll=T.N_ROLL, n_starts=T.N_ST, cap=T.N_ROLL,
        val_starts="arange(200, len(va)-400, 200)",
        test_starts="linspace(5, len(Xte)-600-5, 20)",
        lam_grid=[float(x) for x in T.LAMS],
        score="infer_extra.json G_in (run_infer.infer, fixed lambda=1e-4, in-sample)",
        estimator="run_infer_table_unified.evaluate (verbatim)"),
        "note": ("in-sample screening; AUC_in 0.998/0.996 vs AUC_out 0.883/0.842; "
                 "cover-all = threshold at weakest true edge (recall 1.0)")}
    for N in Ns:
        res[str(N)] = run(N)
    out = f"{OUT}/infer_table_insample.json"
    json.dump(res, open(out, "w"), indent=1)
    print("\nwrote", out)
