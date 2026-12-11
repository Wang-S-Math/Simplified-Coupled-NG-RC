# -*- coding: utf-8 -*-
"""Figure: where the aggressive ablation (self-quadratic + linear neighbours)
breaks.  RMSE at fixed horizons, three feature sets, two regimes."""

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
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open(f"{_ROOT}/results/ablation_curves.json"))
H = [20, 50, 100, 200]
SETS = [("full", "#0072B2", "o", "full local polynomial"),
        ("scng", "#D55E00", "^", "SCNG-RC (proposed)"),
        ("self_lin", "#CC79A7", "v", "self-quad + linear neighbours")]
CASES = [("quad eps=1.0", r"nonlinear coupling, $\varepsilon=1$"),
         ("GammaI eps=0.3 dt=0.05", r"$\Gamma=I$, $\varepsilon=0.3$, $\Delta t=0.05$"),
         ("linear eps=0.3 dt=0.02", r"linear $\Gamma_{21}$, $\varepsilon=0.3$, $\Delta t=0.02$")]
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "legend.fontsize": 6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.dpi": 300})
fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.55), sharey=False)
for ax, (key, title) in zip(axes, CASES):
    v = d[key]
    for m, col, mk, lab in SETS:
        ax.plot(H, [v[m]["err"][str(h)] for h in H], "-", marker=mk, ms=3.4,
                color=col, lw=1.2, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(H); ax.set_xticklabels([str(h) for h in H])
    ax.set_xlabel("prediction horizon (steps)")
    ax.set_title(title, fontsize=7)
    ax.text(0.03, 0.96, "VPS %.0f / %.0f / %.0f" % tuple(v[m]["vps"] for m in ("full", "scng", "self_lin")),
            transform=ax.transAxes, fontsize=5.8, va="top", ha="left",
            color="#333333")
axes[0].set_ylabel("normalised RMSE")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.10, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"{_ROOT}/figures/ablation_boundary.{ext}",
                )
print("ok")
