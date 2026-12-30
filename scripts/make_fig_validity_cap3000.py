# -*- coding: utf-8 -*-
"""Fig. 17 (validity boundary) from the 3000-step-cap sweep.

Reads results/epssweep_cap3000.json -- coupling strength x sampling
interval for four feature sets -- and draws a 2x2 panel with independent
y axes, so the quadratic closure's degradation with sampling interval and
its growth with coupling strength are both visible.  Writes
figures/fig17_validity.pdf.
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

import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_ROOT, "results")
FIG = os.path.join(_ROOT, "figures")
rows = json.load(open(os.path.join(OUT, "epssweep_cap3000.json")))

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 8,
    "axes.titlesize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.linewidth": 0.6, "lines.linewidth": 1.0,
    "lines.markersize": 3.2, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "figure.dpi": 200, "savefig.dpi": 600,
    "pdf.fonttype": 42, "legend.frameon": False, "legend.handlelength": 1.6,
})
BLUE, ORANGE, MAGENTA = "#0072B2", "#D55E00", "#CC79A7"
TIER = {"full": (BLUE, "<", "-", "CNG-RC ($T_3$)"),
        "scng": (ORANGE, "^", "-", "SCNG-RC ($T_2$)"),
        "self_lin": (MAGENTA, "v", "--", "LCNG-RC ($T_1$)")}

def pick(eps, dt, mask):
    return [q for q in rows if abs(q["eps"]-eps)<1e-9 and abs(q["dt"]-dt)<1e-9 and q["mask"]==mask][0]

eps = [0.03, 0.10, 0.30, 0.60, 1.00, 2.00]
dts = [0.01, 0.02, 0.05, 0.10]
fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.0))
axes = axes.ravel()
for ax, dt in zip(axes, dts):
    for m, (col, mk, ls, lab) in TIER.items():
        r = [pick(e, dt, m) for e in eps]
        y = [q["vps_med"] for q in r]
        ax.plot(eps, y, color=col, marker=mk, ls=ls, ms=3.4, lw=1.0, label=lab)
        if m == "scng":
            lo = [q["q1"] for q in r]; hi = [q["q3"] for q in r]
            ax.fill_between(eps, lo, hi, color=col, alpha=0.16, lw=0)
    ax.set_xscale("log")
    ax.set_xlim(0.025, 2.4)
    ax.set_xticks([0.03, 0.1, 0.3, 1.0, 2.0])
    ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "2"])
    ax.set_title(rf"$\Delta t = {dt:.2f}$", pad=3)
    ax.set_xlabel(r"$\varepsilon$")
    top = max(pick(e, dt, m)["q3"] for e in eps for m in TIER)
    ax.set_ylim(-0.04*top, top*1.08)
for ax in axes[::2]:
    ax.set_ylabel("VPS (steps)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.015),
           columnspacing=1.5, handletextpad=0.5)
fig.tight_layout(rect=(0, 0, 1, 0.955), w_pad=1.2, h_pad=1.0)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, f"fig17_validity.{ext}"), bbox_inches="tight", pad_inches=0.015)
plt.close(fig)
print("wrote fig17_validity")
