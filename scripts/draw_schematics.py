# -*- coding: utf-8 -*-
"""Redraw the three schematic figures of the manuscript.

Fig. 1  NG-RC pipeline: delay embedding -> linear + quadratic features ->
        ridge readout -> one-step prediction, with the state fed back.
Fig. 3  parallel-mode reconstruction of three coupled oscillators: one NG-RC per
        node, each one receiving its own state and the states of its in-neighbours.
Fig. 2  SCNG-RC: the same picture for a general network, but the local feature
        space keeps only the target-conditioned monomials and prunes every
        product of two neighbour variables.

All three are flat vector graphics sharing one colour code (blue = linear
terms, orange = retained nonlinear terms, grey = bias, pruned terms or the
predicted state), so the reader can carry the code from one figure to the next.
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

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs_paper", "paper")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5, "pdf.fonttype": 42, "savefig.dpi": 600, "figure.dpi": 200,
})

EDGE = "#2B2B2B"
BLUE, BLUE_L = "#C9DFF0", "#8FBBDD"
ORAN, ORAN_L = "#F6D5BC", "#E8964F"
GREY, GREY_L = "#E6E6E6", "#BFBFBF"
RED = "#B03A2E"
NBLUE = "#1F6FB2"          # the "neighbour information" accent


# ------------------------------------------------------------------ helpers
def rbox(ax, x, y, w, h, fc, ec=EDGE, lw=0.8, r=0.05, z=2, ls="-", hatch=None):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, zorder=z, linestyle=ls, hatch=hatch)
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, fs=7.0, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("zorder", 6)
    return ax.text(x, y, s, fontsize=fs, **kw)


def arrow(ax, p, q, color=EDGE, lw=0.9, ls="-", rad=0.0, head="-|>", ms=5.0, z=3):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=head, color=color, lw=lw,
                                 linestyle=ls, shrinkA=0.5, shrinkB=0.5,
                                 mutation_scale=ms, zorder=z,
                                 connectionstyle=f"arc3,rad={rad}"))


def cells(ax, x, y, w, h, colors, ec="white", lw=0.5, z=3):
    dh = h / len(colors)
    for k, c in enumerate(colors):
        ax.add_patch(Rectangle((x, y + k * dh), w, dh, fc=c, ec=ec, lw=lw, zorder=z))


def grid(ax, x, y, w, h, nx, ny, fc="#FBFBFB", ec=EDGE, lw=0.4, z=2):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.8, zorder=z))
    for k in range(1, nx):
        ax.plot([x + k * w / nx] * 2, [y, y + h], color=ec, lw=lw, zorder=z + 1)
    for k in range(1, ny):
        ax.plot([x, x + w], [y + k * h / ny] * 2, color=ec, lw=lw, zorder=z + 1)


def wave(ax, x, y, w, h, color="#3A6EA5", lw=0.9, n=2.0):
    t = np.linspace(0, 1, 160)
    ax.plot(x + t * w, y + h * (0.5 + 0.32 * np.sin(2 * np.pi * n * t - 0.6)),
            color=color, lw=lw, zorder=6, solid_capstyle="round")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), bbox_inches="tight",
                    pad_inches=0.02)
    plt.close(fig)
    print("  ->", name)


def canvas(w_in, xmax, ymin, ymax):
    h_in = w_in * (ymax - ymin) / xmax
    fig, ax = plt.subplots(figsize=(w_in, h_in))
    ax.set_xlim(0, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    return fig, ax


# ------------------------------------------------------------------ Fig. 1
def fig1():
    fig, ax = canvas(6.9, 10.6, 0.62, 4.30)

    # --- input
    rbox(ax, 0.15, 1.95, 1.45, 1.15, GREY_L)
    txt(ax, 0.875, 2.93, r"$\mathbf{u}(t)\in\mathbb{R}^{D}$", 6.8)
    wave(ax, 0.27, 2.02, 1.21, 0.58)

    # --- three blocks of the feature vector
    rbox(ax, 2.10, 2.95, 2.00, 0.76, BLUE)
    txt(ax, 3.10, 3.45, r"$O_{\rm lin}(t)$", 7.2)
    txt(ax, 3.10, 3.15, r"$\mathbf{u}(t)\oplus\cdots\oplus\mathbf{u}(t-(k-1)s)$", 5.6)
    rbox(ax, 2.10, 1.95, 2.00, 0.76, ORAN)
    txt(ax, 3.10, 2.45, r"$O_{\rm nonlin}(t)$", 7.2)
    txt(ax, 3.10, 2.15, r"all products of degree $2$", 5.6)
    rbox(ax, 2.10, 1.42, 0.52, 0.28, GREY)
    txt(ax, 2.36, 1.56, r"$c=1$", 5.8)

    for y in (3.33, 2.33, 1.66):
        arrow(ax, (1.62, 2.52), (2.07, y), lw=0.7, ms=4.0)

    # --- concatenation
    arrow(ax, (4.12, 3.33), (4.44, 3.33), lw=0.8, ms=4.5)
    arrow(ax, (4.12, 2.33), (4.44, 2.33), lw=0.8, ms=4.5)
    arrow(ax, (2.64, 1.56), (4.44, 1.56), lw=0.8, ms=4.5)
    cells(ax, 4.46, 1.40, 0.40, 2.44,
          [GREY] + [ORAN] * 6 + [BLUE] * 4)
    txt(ax, 4.66, 3.98, r"$O_{\rm total}(t)$", 6.8)
    txt(ax, 4.66, 1.24, r"$F=Dk+\binom{Dk+p-1}{p}+1$", 5.6)

    # --- readout
    arrow(ax, (4.88, 2.62), (5.42, 2.62))
    grid(ax, 5.44, 1.86, 1.52, 1.52, 5, 5)
    txt(ax, 6.20, 3.56, r"$W_{\rm out}$", 7.2)
    txt(ax, 6.20, 1.62, "ridge regression", 5.6)

    # --- output
    arrow(ax, (6.98, 2.62), (7.52, 2.62))
    rbox(ax, 7.54, 2.05, 1.42, 1.14, GREY_L)
    txt(ax, 8.25, 2.94, r"$\mathbf{u}(t+1)$", 7.2)
    wave(ax, 7.66, 2.12, 1.18, 0.58, color="#B5651D")

    # --- feedback, routed below the pipeline
    fb = [(8.25, 2.03), (8.25, 0.95), (0.875, 0.95)]
    ax.plot([p[0] for p in fb], [p[1] for p in fb], color=EDGE, lw=0.8,
            ls=(0, (3, 2)), zorder=3)
    arrow(ax, (0.875, 0.95), (0.875, 1.93), ls=(0, (3, 2)), lw=0.8, ms=5.5)
    txt(ax, 4.40, 0.78, "feedback: the one-step prediction becomes the next input",
        5.9, color="#555555")

    # --- colour code
    for k, (c, lab) in enumerate([(BLUE, "linear terms"),
                                  (ORAN, "quadratic terms"),
                                  (GREY, "bias / state")]):
        x = 0.18 + k * 1.55
        ax.add_patch(Rectangle((x, 3.94), 0.24, 0.19, fc=c, ec=EDGE, lw=0.5))
        txt(ax, x + 0.31, 4.035, lab, 5.8, ha="left")
    save(fig, "fig01_ngrc_framework")


# ------------------------------------------------------------------ Fig. 3
def fig3():
    fig, ax = canvas(6.9, 8.90, 0.02, 3.72)
    R, xv = 0.28, 1.05
    yv = {1: 3.10, 2: 2.00, 3: 0.90}
    edges = [(1, 2, 0.45), (2, 3, 0.45), (1, 3, 0.62)]

    # the network itself: solid directed couplings, drawn as arcs on the left
    for i, j, rad in edges:
        arrow(ax, (xv, yv[i]), (xv, yv[j]), lw=0.8, ms=5.0, rad=rad, head="-")
    for k in (1, 2, 3):
        ax.add_patch(Circle((xv, yv[k]), R, fc=ORAN_L, ec=EDGE, lw=0.9, zorder=4))
        txt(ax, xv, yv[k], f"${k}$", 8.5)
    txt(ax, 0.80, 3.58, "coupled oscillators", 6.3)
    txt(ax, 0.80, 0.14, r"adjacency $W$ known", 5.8, color="#555555")

    # three parallel NG-RCs
    for k, yc in yv.items():
        rbox(ax, 3.55, yc - 0.42, 2.80, 0.84, "#EFF6FC")
        txt(ax, 3.72, yc + 0.19, f"NG-RC ${k}$", 6.9, ha="left")
        txt(ax, 3.72, yc - 0.17, "delay embedding", 5.3, ha="left",
            color="#555555")
        cells(ax, 5.72, yc - 0.22, 0.26, 0.44,
              [ORAN, ORAN, ORAN, BLUE, BLUE, BLUE])
        # own state
        arrow(ax, (xv + R + 0.02, yc), (3.52, yc), lw=0.8, ms=4.6,
              ls=(0, (3, 2)))
        # neighbours
        for i, j, _ in edges:
            if j == k:
                arrow(ax, (xv + R * 0.55, yv[i] - 0.06), (3.52, yc + 0.20),
                      color=NBLUE, lw=0.65, ms=4.0, rad=0.05, z=5)

    # outputs
    for k, yc in yv.items():
        arrow(ax, (6.37, yc), (6.87, yc), lw=0.8, ms=4.8)
        rbox(ax, 6.89, yc - 0.26, 1.30, 0.52, GREY_L)
        txt(ax, 7.54, yc, rf"$\mathbf{{v}}_{{k}}(t+1)$", 6.6)

    # key
    ax.plot([3.55, 3.95], [0.14, 0.14], color=EDGE, lw=0.8, ls=(0, (3, 2)))
    txt(ax, 4.02, 0.14, "own state", 5.7, ha="left", color="#555555")
    ax.plot([4.95, 5.35], [0.14, 0.14], color=NBLUE, lw=0.8)
    txt(ax, 5.42, 0.14, "neighbour states", 5.7, ha="left", color=NBLUE)
    save(fig, "fig02_parallel")


# ------------------------------------------------------------------ Fig. 2
def fig2():
    fig, ax = canvas(6.9, 11.48, 0.70, 5.55)
    R = 0.30
    pi = (0.95, 4.08)
    pj = [(0.42, 3.08), (1.52, 3.08), (0.95, 2.16)]

    for p in pj:
        arrow(ax, p, pi, lw=0.8, ms=4.6)
    ax.add_patch(Circle(pi, R, fc=ORAN_L, ec=EDGE, lw=0.9, zorder=4))
    txt(ax, pi[0], pi[1], "$i$", 9.0)
    for k, p in enumerate(pj):
        ax.add_patch(Circle(p, R, fc=GREY_L, ec=EDGE, lw=0.9, zorder=4))
        txt(ax, p[0], p[1], f"${k + 1}$", 7.2)
    txt(ax, 0.95, 4.74, r"row $i$ of $W$", 6.2)
    txt(ax, 0.98, 1.72, r"$\mathcal{N}_i$: in-neighbours", 5.9, color="#555555")

    # --- linear features
    rbox(ax, 2.30, 3.66, 1.78, 0.80, BLUE)
    txt(ax, 3.19, 4.16, r"$O^{i}_{\rm self}(t)$", 6.8)
    txt(ax, 3.19, 3.86, r"$L_{\rm self}=dk$", 5.5)
    rbox(ax, 2.30, 2.66, 1.78, 0.88, BLUE)
    txt(ax, 3.19, 3.24, r"$O^{i}_{\rm neigh}(t)$", 6.8)
    txt(ax, 3.19, 2.93, r"$M_iL_{\rm self}$", 5.5)
    arrow(ax, (1.22, 4.06), (2.27, 4.06), lw=0.7, ms=4.2)
    arrow(ax, (1.58, 3.28), (2.27, 3.18), lw=0.7, ms=4.2)
    txt(ax, 1.62, 3.52, r"$\mathcal{N}_i$", 6.0, color=NBLUE)

    # --- nonlinear features
    rbox(ax, 4.52, 3.78, 1.95, 0.72, ORAN)
    txt(ax, 5.495, 4.14, r"self $\times$ self", 6.4)
    rbox(ax, 4.52, 2.95, 1.95, 0.72, ORAN)
    txt(ax, 5.495, 3.37, "self $\\times$ neighbour", 6.4)
    txt(ax, 5.495, 3.12, r"one block per neighbour, kept", 5.0)
    rbox(ax, 4.52, 2.08, 1.95, 0.72, "#F4F4F4", ec="#9A9A9A", ls=(0, (3, 2)))
    txt(ax, 5.30, 2.56, "neighbour $\\times$ neighbour", 6.2, color="#8A8A8A")
    txt(ax, 5.30, 2.30, r"pruned  ($\times$)", 5.6, color=RED)
    arrow(ax, (4.10, 4.06), (4.49, 4.14), lw=0.7, ms=4.2)
    arrow(ax, (4.10, 3.14), (4.49, 3.31), lw=0.7, ms=4.2)

    # --- feature vector
    ax.plot([6.66, 6.80, 6.80, 6.66], [2.86, 2.86, 4.50, 4.50], color=EDGE, lw=0.7)
    cells(ax, 6.96, 2.08, 0.40, 2.42, [BLUE] * 4 + [ORAN] * 6)
    txt(ax, 7.16, 4.72, r"$O^{i}_{\rm total}(t)$", 6.8)
    txt(ax, 7.16, 1.78, r"$F_i=1+(1+M_i)L_{\rm self}+Q_i^{(2)}$", 5.5)

    # --- readout
    arrow(ax, (7.38, 3.30), (8.20, 3.30))
    grid(ax, 8.22, 2.52, 1.45, 1.45, 5, 5)
    txt(ax, 8.945, 4.14, r"$W^{i}_{\rm out}$", 6.8)
    txt(ax, 8.945, 2.30, "local ridge", 5.5)
    arrow(ax, (9.69, 3.22), (10.26, 3.22))
    rbox(ax, 10.28, 2.72, 1.00, 1.00, GREY_L)
    txt(ax, 10.78, 3.08, r"$\mathbf{v}_i(t+1)$", 6.4)
    txt(ax, 10.78, 2.90, r"$\in\mathbb{R}^{d}$", 6.2)

    # --- one-step map
    txt(ax, 5.55, 5.32,
        r"$T_2:\ \mathbf{v}_i(t+1)=W^{i}_{\rm out}\left[c\oplus O^{i}_{\rm lin}"
        r"\oplus O^{i}_{\rm tc}\right]$", 6.8)
    txt(ax, 4.30, 1.24,
        "every retained monomial contains at least one variable of node $i$",
        6.0, color="#555555")
    save(fig, "fig03_scng_framework")


if __name__ == "__main__":
    which = sys.argv[1:] or ["1", "2", "3"]
    for w in which:
        {"1": fig1, "2": fig2, "3": fig3}[w]()
