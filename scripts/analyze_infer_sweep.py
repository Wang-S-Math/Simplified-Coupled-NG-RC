# -*- coding: utf-8 -*-
"""Summarise infer_sweep_vps.json for the manuscript table/figure (r297)."""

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

OUT = os.path.join(_ROOT, "results")
d = json.load(open(os.path.join(OUT, "infer_sweep_vps.json")))

summary = {}
for N in ("7", "10"):
    s = {"truth": d[N]["truth"]}
    for m in ("criterion", "te", "sindy"):
        rows = d[N][m]
        star = max(rows, key=lambda r: (r["val"], -r["K"]))  # argmax val, tie -> smaller K
        cover = next((r for r in rows if r["fn"] == 0), None)
        bestv = max(rows, key=lambda r: (r["vps"], -r["K"]))
        s[m] = dict(
            K_star=star["K"], thr_star=star["thr"], fp_star=star["fp"],
            fn_star=star["fn"], f1_star=star["f1"], val_star=star["val"],
            vps_star=star["vps"], q1_star=star["q1"], q3_star=star["q3"],
            K_cover=None if cover is None else cover["K"],
            fp_cover=None if cover is None else cover["fp"],
            f1_cover=None if cover is None else cover["f1"],
            vps_cover=None if cover is None else cover["vps"],
            q1_cover=None if cover is None else cover["q1"],
            q3_cover=None if cover is None else cover["q3"],
            K_bestv=bestv["K"], vps_bestv=bestv["vps"])
    summary[N] = s

json.dump(summary, open(os.path.join(OUT, "infer_sweep_summary.json"), "w"), indent=1)
for N in ("7", "10"):
    s = summary[N]
    print("=== N=%s truth VPS=%.1f [%.2f,%.2f]" % (N, s["truth"]["vps"], s["truth"]["q1"], s["truth"]["q3"]))
    for m in ("criterion", "te", "sindy"):
        a = s[m]
        print("%-9s K*=%2d thr=%+.4f FP=%2d FN=%2d F1=%.2f val=%.1f test=%.1f [%.0f,%.0f] | cover K=%s FP=%s F1=%s test=%s"
              % (m, a["K_star"], a["thr_star"], a["fp_star"], a["fn_star"], a["f1_star"],
                 a["val_star"], a["vps_star"], a["q1_star"], a["q3_star"],
                 a["K_cover"], a["fp_cover"], a["f1_cover"], a["vps_cover"]))
