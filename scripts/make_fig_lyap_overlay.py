# -*- coding: utf-8 -*-
"""Candidate overlay figure: learned closed-loop spectrum vs true spectrum.

Renders fig20 as three panels: (a) true spectra at three couplings (unchanged),
(b) leading exponents vs coupling (unchanged), (c) NEW learned-vs-true overlay
at eps=0.3 with a broken ordinate (leading group / -14 tail group).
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
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 6.2, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.dpi": 200, "savefig.dpi": 600, "pdf.fonttype": 42,
    "legend.frameon": False, "legend.handlelength": 1.6,
})
BLUE, ORANGE, GREY, BLACK = "#0072B2", "#D55E00", "#7F7F7F", "#000000"

ks = json.load(open(os.path.join(OUT, "ks.json")))["lyap"]
lm = json.load(open(os.path.join(OUT, "lyap_model.json")))
true = np.array(lm["true"]["spectrum"])
M = np.array([r["n12000"] for r in lm["runs"]])
med, lo, hi = np.median(M, 0), M.min(0), M.max(0)
idx = np.arange(1, 22)

fig = plt.figure(figsize=(6.9, 2.25))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.0, 1.25], wspace=0.30)

# (a) true spectra, three couplings - unchanged
ax = fig.add_subplot(gs[0, 0])
cols = {0.0: (BLACK, "D", "-"), 0.3: (ORANGE, "^", "-"), 2.0: (BLUE, "<", "--")}
for eps, (col, mk, ls) in cols.items():
    r = [q for q in ks if abs(q["eps"] - eps) < 1e-9][0]
    sp = np.array(r["spectrum"])
    ax.plot(idx, sp, color=col, marker=mk, ls=ls, ms=2.6, lw=0.9,
            label=rf"$\varepsilon = {eps:.1f}$")
ax.axhline(0, color="#999999", lw=0.6)
ax.set_xlabel("exponent index $i$")
ax.set_ylabel(r"$\lambda_i$")
ax.set_ylim(-16.5, 2.2)
ax.set_xticks([5, 10, 15, 20]); ax.set_xticks(np.arange(1, 22), minor=True)
ax.set_xlim(0.5, 21.5)
ax.tick_params(axis="x", which="minor", length=1.5)
ax.legend(loc="lower left", fontsize=6.2, handletextpad=0.5)
ax.set_title("(a) true system, $N=7$", pad=3, fontsize=7)

# (b) leading exponents vs coupling - unchanged
ax = fig.add_subplot(gs[0, 1])
eps = [q["eps"] for q in ks]
ax.plot(eps, [q["lmax"] for q in ks], color=ORANGE, marker="^", ms=3.6, lw=1.0,
        label=r"$\lambda_{\max}$")
ax.plot(eps, [q["l2"] for q in ks], color="#56B4E9", marker="s", ms=3.2, lw=1.0,
        ls="--", label=r"$\lambda_2$")
ax.axhline(0.906, color="#999999", lw=0.6, ls=(0, (4, 3)), label="isolated Lorenz")
ax.set_xscale("symlog", linthresh=0.1)
ax.set_xlabel(r"coupling $\varepsilon$")
ax.set_ylabel("exponent")
ax.set_ylim(0, 1.12)
ax.legend(loc="lower left", fontsize=6.2, handletextpad=0.5)
ax.set_title("(b) leading exponents", pad=3, fontsize=7)

# (c) learned loop vs true at eps=0.3, broken ordinate
gsr = gs[0, 2].subgridspec(2, 1, height_ratios=[2.6, 1.0], hspace=0.06)
ct = fig.add_subplot(gsr[0])
cb = fig.add_subplot(gsr[1])
for a in (ct, cb):
    a.plot(idx, true, color=ORANGE, ls="-", marker="^", ms=2.6, lw=0.9)
    a.errorbar(idx, med, yerr=[med - lo, hi - med], fmt="o", color=BLUE, ms=2.8,
               lw=0.9, capsize=1.4, elinewidth=0.7, mfc="none")
    a.axhline(0, color="#999999", lw=0.6)
    a.set_xlim(0.5, 21.5)
    a.set_xticks([5, 10, 15, 20]); a.set_xticks(np.arange(1, 22), minor=True)
    a.tick_params(axis="x", which="minor", length=1.5)
ct.set_ylim(-0.42, 1.28)
ct.set_yticks([0, 0.5, 1.0])
cb.set_ylim(-15.05, -14.05)
cb.set_ylabel(r"$\lambda_i$", labelpad=1)
cb.set_xlabel("exponent index $i$")
ct.set_ylabel(r"$\lambda_i$", labelpad=1)
ct.tick_params(labelbottom=False)
for side in ("top", "bottom"):
    ct.spines[side].set_visible(False)
    cb.spines[side].set_visible(False)
d = 0.014
kw = dict(transform=ct.transAxes, color="k", clip_on=False, lw=0.7)
ct.plot((0.98 - d, 0.98 + d), (-d, d), **kw)
cb.plot((0.98 - d, 0.98 + d), (1 - d, 1 + d),
        **dict(transform=cb.transAxes, color="k", clip_on=False, lw=0.7))
from matplotlib.lines import Line2D
ct.legend(handles=[Line2D([], [], color=ORANGE, ls="-", marker="^", ms=2.6,
                          label="true system"),
                   Line2D([], [], color=BLUE, ls="-", marker="o", mfc="none",
                          ms=2.8, label="learned loop")],
          loc="lower left", fontsize=6.2, handletextpad=0.5)
ct.set_title("(c) learned vs true, $\\varepsilon=0.3$", pad=3, fontsize=7)

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(FIG, "fig20_lyap_overlay." + ext),
                bbox_inches="tight", facecolor="white")
print("saved fig20_lyap_overlay.{pdf,png}")

print("lmax: model median %.3f range [%.3f, %.3f] | true %.4f"
      % (med[0], lo[0], hi[0], true[0]))
print("KS+: true %.3f model %.3f" % (true[true > 0].sum(),
                                     np.array([m for m, t in zip(med, true) if t > 0]).sum()))
