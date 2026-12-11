# -*- coding: utf-8 -*-
"""Gap 1 / W-2 (heavy half): recompute the inference tables honestly.

What run_infer_table.py already produced (out/infer_table.json) is the honest
counterpart of TABLES XIII/XIV: same estimator, same protocol as TABLE IV
(fit 10 000, lambda on validation rollouts as long as the horizon, median over
20 test starts, 600-step cap), for the in-sample row-maximum rules of the two
tables and for the two calibrated out-of-sample rules.

TABLES XIII/XIV themselves, however, still report the *released script*:
lambda selected on the test block, which is why they print 446 and 353 where
the honest protocol prints 347 and 336.  Whether to swap them is an author
decision -- it moves FIG 19/20's captions with it -- so this script only
formats the comparison so the decision can be made from one block of numbers.

Usage:  python summarize_gap_infer.py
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

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def main():
    d = json.load(open(os.path.join(OUT, "infer_table.json")))
    for N in ("7", "10"):
        print(f"\n=== N = {N} " + "=" * 66)
        print(f"{'rule':<46s}{'edges':>6s}{'TP':>4s}{'FP':>4s}{'FN':>4s}"
              f"{'F1':>7s}{'VPS':>8s}  {'IQR':>12s}")
        rows = d[N]
        # run_infer_table.py writes them in this order: ground truth, the three
        # in-sample row-maximum rules, the out-of-sample absolute rule, then a
        # single out-of-sample row-maximum row (see run() in that script).
        labels = ["ground truth"]
        labels += [f"in-sample rowmax rho={r['rho']}" for r in rows[1:4]]
        labels += [f"out-of-sample abs theta={rows[4]['rho']}"
                   f" (FPR={rows[4]['fpr']:.3f})"]
        labels += [f"out-of-sample rowmax rho={rows[5]['rho']}"]
        for r, rule in zip(rows, labels):
            print(f"{rule:<46s}{r.get('edges', 0):>6d}"
                  f"{r.get('tp', r.get('edges', 0)):>4d}"
                  f"{r.get('fp', 0):>4d}{r.get('fn', 0):>4d}"
                  f"{r.get('f1', 1.0):>7.3f}{r['vps']:>8.1f}"
                  f"  [{r['q1']:.0f},{r['q3']:.0f}]")
    print("\nReference, as currently printed in the manuscript:")
    print("  TABLE XIII (N=7):  rho=0.10 edges 13 F1 1.00 VPS 446 |"
          " rho=0.05 F1 0.90 | rho=0.01 F1 0.58")
    print("  TABLE XIV  (N=10): truth VPS 353 | rho=0.80 F1 0.98 VPS 86 |"
          " rho=0.10 F1 0.94 VPS 365 | rho=0.08 F1 0.79 VPS 363")


if __name__ == "__main__":
    main()
