# -*- coding: utf-8 -*-
"""Figures for items 1-6 (Rössler ladder, topology scaling, baselines,
conditioning, attractor statistics)."""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

OUT = os.path.join(_ROOT, "results")
FIG = os.path.join(_ROOT, "figures", "early")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
                     "legend.fontsize": 6.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200,
                     "savefig.dpi": 300})
C = {"global": "#000000", "full": "#0072B2", "local_nn": "#56B4E9",
     "scng": "#D55E00", "self_lin": "#CC79A7", "ing": "#7F7F7F"}
LB = {"global": "global NG-RC", "full": "full local", "local_nn": "as-coded CNG",
      "scng": "SCNG-RC", "self_lin": "self-quad+linear nbr", "ing": "independent"}
ORD = ["global", "full", "local_nn", "scng", "self_lin", "ing"]
load = lambda n: json.load(open(f"{OUT}/{n}.json"))


def fig_rossler_topo():
    R = load("rossler_ladder2")
    T = load("topo")
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    eps_keys = sorted(R.keys())
    x = np.arange(len(ORD))
    w = 0.26
    for i, eps in enumerate(eps_keys):
        v = [R[eps][m]["vps"] for m in ORD]
        ax.bar(x + (i - 1) * w, v, w, label=rf"$\varepsilon={eps}$",
               color=["#0072B2", "#56B4E9", "#009E73"][i])
    ax.set_xticks(x)
    short = {"global": "global", "full": "full\nlocal", "local_nn": "CNG*",
             "scng": "SCNG", "self_lin": "self+\nlin. nbr", "ing": "indep."}
    ax.set_xticklabels([short[m] for m in ORD], fontsize=6.2)
    ax.set_ylabel("VPS (3000-step cap)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    ax.set_ylim(0, 3600)
    ax.set_title(r"Rössler ladder, $\Delta t=0.02$, horizon-matched $\lambda$",
                 fontsize=7.5, pad=12)
    ax = axes[1]
    for topo, col in [("er", "#0072B2"), ("ba", "#009E73"), ("dense", "#D55E00")]:
        pts = [(r["N"], r["t_fit"]) for r in T if r["topo"] == topo]
        pts.sort()
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col,
                    lw=1.2, ms=4, label={"er": "random, M = 2",
                                         "ba": "scale-free, M = 1",
                                         "dense": "dense, M ~ N/2"}[topo])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of oscillators N")
    ax.set_ylabel("fit time (s)")
    ax.set_xticks([7, 20, 50, 100]); ax.set_xticklabels([7, 20, 50, 100])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title(r"$O(N)$ needs bounded degree", fontsize=7.5)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig7_rossler_topo.png", bbox_inches="tight")
    plt.close(fig)


def fig_baselines():
    B = load("baselines")
    I = load("infer")
    names = [("proposed (out-of-sample)", None),
             ("PCMCI (linear)", "pcmci"),
             ("LASSO-Granger", "lasso"),
             ("transfer entropy (KSG)", "te")]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.4),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    x = np.arange(len(names))
    for i, N in enumerate(["7", "10"]):
        vals = []
        for lab, key in names:
            vals.append(I[N]["AUC_out"] if key is None else B[N][key]["AUC"])
        ax.bar(x + (i - 0.5) * 0.36, vals, 0.36,
               color=["#0072B2", "#56B4E9"][i], label=f"N={N}")
    ax.set_xticks(x)
    ax.set_xticklabels([n[0] for n in names], rotation=18, ha="right", fontsize=6)
    ax.set_ylabel("AUC (ROC over all ordered pairs)")
    ax.set_ylim(0.4, 1.05)
    ax.axhline(0.5, color="#999999", ls=":", lw=0.8)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("connectivity inference", fontsize=7.5)
    ax = axes[1]
    Cd = load("cond")
    for mask, col in [("full", "#0072B2"), ("scng", "#D55E00")]:
        pts = [(r["M"], 100 * r["rank_frac"], r["kappa"]) for r in Cd
               if r["mask"] == mask]
        M = np.array([p[0] for p in pts])
        rf = np.array([p[1] for p in pts])
        ka = np.array([p[2] for p in pts])
        ax.plot(M, rf, "o", color=col, ms=3.5, alpha=0.65,
                label=f"{mask}: rank fraction")
    ax.set_xlabel("in-degree M of the node")
    ax.set_ylabel("numerical rank / F  (%)")
    ax.set_ylim(0, 100)
    ax.set_title(r"$\kappa\approx10^{10}$ and rank$\approx$50% for every M",
                 fontsize=7.5)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig8_baselines_cond.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_rossler_topo, fig_baselines):
        f()
        print("ok", f.__name__)
