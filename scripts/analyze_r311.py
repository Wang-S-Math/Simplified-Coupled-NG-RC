# -*- coding: utf-8 -*-
"""r311: summarise the PCMCI / LASSO-Granger sweeps into Table XVIII cells.

Rules identical to the published rows (analyze_infer_sweep.py):
  K*   = argmax val over the sweep grid, tie -> smaller K
  K_cov= first K with fn==0 (== rank of the last true edge in the full ranking)
  VPS at K_cov = the grid row at K_cov, or the exact kcov_eval if K_cov is not
  on the N=20 grid.
Prints the LaTeX cell fragments and stores out/r311_summary.json.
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
import json
import os
from decimal import Decimal, ROUND_HALF_UP

OUT = os.path.join(_ROOT, "results")


def f1(x):
    return str(Decimal(repr(float(x))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


res = {}
for N in (7, 10, 20):
    p = os.path.join(OUT, f"r311_sweep_baselines_N{N}.json")
    if not os.path.exists(p):
        print(f"N={N}: not ready")
        continue
    d = json.load(open(p))[str(N)]
    res[str(N)] = {}
    for m in ("pcmci", "lasso"):
        if m not in d or not d[m].get("rows"):
            continue
        v = d[m]
        rows = v["rows"]
        full = N * (N - 1)
        if len(rows) < full and N < 20:
            print(f"N={N} {m}: incomplete {len(rows)}/{full}")
            continue
        star = max(rows, key=lambda r: (r["val"], -r["K"]))
        k_cov = v["k_cov"]
        cov = next((r for r in rows if r["K"] == k_cov), None)
        if cov is None:
            cov = v.get("kcov_eval")
        if cov is None:
            print(f"N={N} {m}: cov missing")
            continue
        res[str(N)][m] = dict(K_star=star["K"], fp_star=star["fp"], fn_star=star["fn"],
                              f1_star=star["f1"], val_star=star["val"],
                              vps_star=star["vps"], q1_star=star["q1"],
                              q3_star=star["q3"], K_cov=k_cov,
                              vps_cov=cov["vps"], q1_cov=cov["q1"], q3_cov=cov["q3"],
                              fn_cov=cov["fn"])
        # LaTeX cell fragments (style of the existing rows: 1 decimal, .0 kept)
        s = res[str(N)][m]
        dag = "$^{\\dagger}$" if star["K"] == full else ""
        print(f"N={N:2d} {m:6s} K*={star['K']:3d}{dag} FP={star['fp']:3d} F1={star['f1']:.3f} "
              f"VPS={f1(star['vps'])} [{f1(star['q1'])},{f1(star['q3'])}] "
              f"Kcov={k_cov} VPS={f1(cov['vps'])} [{f1(cov['q1'])},{f1(cov['q3'])}] "
              f"fn*={star['fn']} fncov={cov['fn']}")

json.dump(res, open(os.path.join(OUT, "r311_summary.json"), "w"), indent=1)
print("wrote r311_summary.json")
