# -*- coding: utf-8 -*-
"""Figures for the two subsections added in the final revision:

    fig17  validity   VPS against coupling and sampling interval (Lorenz, N=7)
    fig18  rossler    second oscillator, tier ordering and sampling stability
    fig19  topo       topology / degree scaling of the fitting time
    fig20  lyap       Lyapunov spectrum and lambda_max against coupling

Same graphics rules as draw_data_figs.py: Okabe-Ito colours, marker + line style
as a redundant channel, no top/right spines, vector PDF at \\textwidth.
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
FIG = os.path.join(HERE, "figs_paper", "paper")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.dpi": 200, "savefig.dpi": 600, "pdf.fonttype": 42,
    "legend.frameon": False, "legend.handlelength": 1.6,
})

BLUE, SKY, ORANGE, MAGENTA, GREEN, BROWN, GREY, BLACK = (
    "#0072B2", "#56B4E9", "#D55E00", "#CC79A7", "#009E73", "#8B5A2B",
    "#7F7F7F", "#000000")

# Names follow Table I of the manuscript: the eight compared algorithms carry
# the -RC abbreviation, and the feature-tier label is added in parentheses.
# T1 (73 features) is an extra library ablation, not one of the eight, and is
# named LCNG-RC there. The defective "local_nn" variant of CNG-RC is not drawn
# anywhere; see Sec. IV.A of the manuscript.
TIER = {
    "full":     (BLUE, "<", "-",  "CNG-RC ($T_3$)"),
    "scng":     (ORANGE, "^", "-", "SCNG-RC ($T_2$)"),
    "self_lin": (MAGENTA, "v", "--", "LCNG-RC ($T_1$)"),
    "ing":      (GREY, "x", ":",  "ING-RC ($T_0$)"),
    "global":   (BLACK, "D", "-", "NG-RC (global)"),
}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight",
                    pad_inches=0.015)
    plt.close(fig)
    print("  ->", name)


def load(n):
    return json.load(open(os.path.join(OUT, n + ".json")))


def pick(rows, **kw):
    hit = [q for q in rows if all(abs(q.get(k, np.nan) - v) < 1e-9 if isinstance(v, float)
                                  else q.get(k) == v for k, v in kw.items())]
    return hit[0] if hit else None


# ------------------------------------------------------------------ fig 17
def fig_validity():
    d = load("epssweep")
    eps = [0.03, 0.10, 0.30, 0.60, 1.00, 2.00]
    dts = [0.01, 0.02, 0.05, 0.10]
    masks = ["full", "scng", "self_lin"]
    fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.05), sharey=True)
    for ax, dt in zip(axes, dts):
        for m in masks:
            col, mk, ls, lab = TIER[m]
            y, lo, hi = [], [], []
            for e in eps:
                r = pick(d, eps=e, dt=dt, mask=m)
                y.append(r["vps"]); lo.append(r["q1"]); hi.append(r["q3"])
            ax.plot(eps, y, color=col, marker=mk, ls=ls, ms=3.4, lw=1.0, label=lab)
            if m == "scng":
                ax.fill_between(eps, lo, hi, color=col, alpha=0.16, lw=0)
        ax.set_xscale("log")
        ax.set_xlim(0.025, 2.4)
        ax.set_title(rf"$\Delta t = {dt:.2f}$", pad=3)
        ax.set_xlabel(r"$\varepsilon$")
        ax.set_ylim(-14, 430)
    axes[0].set_ylabel("VPS (steps)")
    axes[0].annotate("reporting cap", xy=(0.03, 400), xytext=(0.055, 300),
                     fontsize=6, color="#555555",
                     arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"))
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.16), ncol=3,
                   columnspacing=1.2, handletextpad=0.5)
    save(fig, "fig17_validity")


# ------------------------------------------------------------------ fig 18
def fig_rossler():
    d = load("rossler_ladder2")
    order = ["global", "full", "scng", "self_lin", "ing"]
    lab = {"global": "NG-RC", "full": "CNG-RC\n($T_3$)",
           "scng": "SCNG-RC",
           "self_lin": "LCNG-RC\n($T_1$)", "ing": "ING-RC"}
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.35),
                             gridspec_kw={"width_ratios": [1.12, 1]})
    ax = axes[0]
    r = d["0.02"]
    x = np.arange(len(order))
    v = np.array([r[m]["vps"] for m in order])
    lo = np.clip(v - np.array([r[m]["q1"] for m in order]), 0, None)
    hi = np.clip(np.array([r[m]["q3"] for m in order]) - v, 0, None)
    ax.bar(x, v, 0.62, color=[TIER[m][0] for m in order],
           edgecolor="#333333", linewidth=0.35)
    ax.errorbar(x, v, yerr=[lo, hi], fmt="none", ecolor="#333333",
                elinewidth=0.6, capsize=1.6)
    ax.axhline(3000, color="#999999", lw=0.6, ls=(0, (4, 3)))
    ax.text(-0.42, 3040, "cap", ha="left", va="bottom", fontsize=6, color="#777777")
    ax.set_xticks(x)
    ax.set_xticklabels([lab[m] for m in order], fontsize=6.6)
    ax.set_ylim(0, 3760)
    ax.set_ylabel("VPS (steps)")
    ax.set_title("(a) Rössler, $\\varepsilon=0.02$", pad=3)

    ax = axes[1]
    epss = [0.02, 0.03, 0.05]
    for m in ["full", "scng", "self_lin", "ing"]:
        col, mk, ls, lb = TIER[m]
        y = [d[f"{e:.2f}"][m]["vps"] for e in epss]
        ax.plot(epss, y, color=col, marker=mk, ls=ls, ms=3.4, lw=1.0, label=lb)
    ax.set_xticks(epss)
    ax.set_xticklabels(["0.02", "0.03", "0.05"])
    ax.set_xlabel("coupling strength $\\varepsilon$")
    ax.set_ylabel("VPS (steps)")
    ax.set_ylim(-60, 3200)
    ax.axhline(3000, color="#999999", lw=0.6, ls=(0, (4, 3)))
    ax.set_title("(b) coupling strength", pad=3)
    ax.legend(loc="center left", fontsize=5.9, handletextpad=0.5)
    save(fig, "fig18_rossler")


# ------------------------------------------------------------------ fig 19
def fig_topo():
    d = load("topo")
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.3),
                             gridspec_kw={"width_ratios": [1.08, 1]})
    ax = axes[0]
    spec = {"er": (BLUE, "o", "-", "random, $M=2$"),
            "ba": (GREEN, "v", "--", "Barabási--Albert"),
            "dense": (MAGENTA, "s", ":", "dense, $M=9$ and $49$")}
    for topo, (col, mk, ls, lb) in spec.items():
        rows = sorted([q for q in d if q["topo"] == topo], key=lambda q: q["N"])
        x = [q["N"] for q in rows]; y = [q["t_fit"] for q in rows]
        ax.plot(x, y, color=col, marker=mk, ls=ls, ms=3.6, lw=1.0, label=lb)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([7, 10, 20, 50, 100])
    ax.set_xticklabels(["7", "10", "20", "50", "100"])
    ax.set_xlabel("network size $N$")
    ax.set_ylabel("fitting time per network (s)")
    er7 = [q["t_fit"] for q in d if q["topo"] == "er" and q["N"] == 7][0]
    ax.annotate("slope 1", xy=(7, er7), xytext=(26, 0.115), fontsize=6,
                color="#555555",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555"))
    ax.plot([7, 100], [er7, er7 * 100 / 7], color="#B0B0B0", lw=0.6,
            ls=(0, (2, 2)), zorder=0)
    ax.legend(loc="upper left", fontsize=6.0, handletextpad=0.5)

    ax = axes[1]
    tops = ["er", "ba", "dense"]
    lbl = ["random", "BA", "dense"]
    for j, (topo, name) in enumerate(zip(tops, lbl)):
        for i, (N, off, col) in enumerate([(7, -0.16, SKY), (20, 0.16, BLUE)]):
            r = [q for q in d if q["topo"] == topo and q["N"] == N and "vps" in q]
            if not r:
                continue
            r = r[0]
            ax.bar(j + off, r["vps"], 0.30, color=col,
                   edgecolor="#333333", linewidth=0.35)
            ax.errorbar(j + off, r["vps"],
                        yerr=[[max(0.0, r["vps"] - r["q1"])],
                              [max(0.0, r["q3"] - r["vps"])]],
                        fmt="none", ecolor="#333333", elinewidth=0.6, capsize=1.4)
            ax.text(j + off, r["vps"] + 14, f"{r['vps']:.0f}", ha="center",
                    va="bottom", fontsize=5.8, color="#333333")
    ax.set_xticks(range(len(tops)))
    ax.set_xticklabels(lbl)
    ax.set_ylim(0, 600)
    ax.set_ylabel("VPS (steps)")
    ax.set_title("$N=7$ (light) and $N=20$ (dark)", pad=3, fontsize=7)
    save(fig, "fig19_topo")


# ------------------------------------------------------------------ fig 20
def fig_lyap():
    d = load("ks")["lyap"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.25),
                             gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    cols = {0.0: (BLACK, "D", "-"), 0.3: (ORANGE, "^", "-"), 2.0: (BLUE, "<", "--")}
    for eps, (col, mk, ls) in cols.items():
        r = [q for q in d if abs(q["eps"] - eps) < 1e-9][0]
        sp = np.array(r["spectrum"])
        idx = np.arange(1, len(sp) + 1)
        ax.plot(idx, sp, color=col, marker=mk, ls=ls, ms=2.6, lw=0.9,
                label=rf"$\varepsilon = {eps:.1f}$")
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xlabel("Lyapunov exponent index $i$")
    ax.set_ylabel(r"$\lambda_i$")
    ax.set_ylim(-16.5, 2.2)
    # index axis: integer ticks, labelled only at multiples of 5
    ax.set_xticks([5, 10, 15, 20])
    ax.set_xticks(np.arange(1, 22), minor=True)
    ax.set_xlim(0.5, 21.5)
    ax.tick_params(axis="x", which="minor", length=1.5)
    ax.legend(loc="lower left", fontsize=6.2, handletextpad=0.5)
    ax.set_title("(a) spectrum, $N=7$ ($d=3$, 21 exponents)", pad=3, fontsize=7)

    ax = axes[1]
    eps = [q["eps"] for q in d]
    l1 = [q["lmax"] for q in d]
    l2 = [q["l2"] for q in d]
    ax.plot(eps, l1, color=ORANGE, marker="^", ms=3.6, lw=1.0,
            label=r"$\lambda_{\max}$")
    ax.plot(eps, l2, color=SKY, marker="s", ms=3.2, lw=1.0, ls="--",
            label=r"$\lambda_2$")
    ax.axhline(0.906, color="#999999", lw=0.6, ls=(0, (4, 3)),
               label="isolated Lorenz")
    ax.set_xscale("symlog", linthresh=0.1)
    ax.set_xlabel(r"coupling $\varepsilon$")
    ax.set_ylabel("exponent")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="lower left", fontsize=6.2, handletextpad=0.5)
    ax.set_title("(b) leading exponents", pad=3, fontsize=7)
    save(fig, "fig20_lyap")


if __name__ == "__main__":
    fig_validity()
    fig_rossler()
    fig_topo()
    fig_lyap()
    print("done ->", FIG)
