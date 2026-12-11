# -*- coding: utf-8 -*-
"""FIG. 19 redrawn from the complete topology grid (out/topo_full.json).

Three panels, one protocol, 3 topologies x 4 sizes:
  (a) fitting time per network against N, log-log, with a slope-1 guideline
  (b) valid prediction steps against N, with the reporting cap drawn explicitly
  (c) phase-coherence order parameter against mean in-degree, which shows why
      the dense graphs are easy: they are close to the synchronisation manifold

Graphics rules follow make_new_figs.py (Okabe-Ito colours, redundant encoding
through marker + line style, no top/right spines, vector PDF).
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
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 7.5,
    "legend.fontsize": 6.0, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.dpi": 200, "savefig.dpi": 600, "pdf.fonttype": 42,
    "legend.frameon": False, "legend.handlelength": 1.6,
})

BLUE, GREEN, MAGENTA, SKY, GREY = "#0072B2", "#009E73", "#CC79A7", "#56B4E9", "#555555"
SPEC = {"er": (BLUE, "o", "-", "random, $M=2$"),
        "ba": (GREEN, "v", "--", "Barabási–Albert"),
        "dense": (MAGENTA, "s", ":", "dense random")}
SIZES = [7, 20, 50, 100]


def rows(d, topo):
    return sorted([q for q in d.values() if q["topo"] == topo],
                  key=lambda q: q["N"])


def main():
    d = json.load(open(os.path.join(OUT, "topo_full.json")))
    cap = max(q["cap"] for q in d.values())

    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.25),
                             gridspec_kw={"width_ratios": [1.05, 1.1, 0.9]})

    # ---------------------------------------------------------- (a) cost
    ax = axes[0]
    for topo, (col, mk, ls, lb) in SPEC.items():
        rs = rows(d, topo)
        ax.plot([q["N"] for q in rs], [q["t_fit"] for q in rs], color=col,
                marker=mk, ls=ls, ms=3.6, lw=1.0, label=lb)
    # slope-1 guideline anchored on the asymptotic (N >= 20) random branch;
    # it is labelled through the legend rather than an inline annotation, which
    # had no free space in this crowded log-log panel
    er = {q["N"]: q["t_fit"] for q in d.values() if q["topo"] == "er"}
    anchor = 100
    ax.plot([7, 100], [er[anchor] * 7 / anchor, er[anchor]], color="#B0B0B0",
            lw=0.6, ls=(0, (2, 2)), zorder=0, label="slope $1$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(SIZES); ax.set_xticklabels([str(s) for s in SIZES])
    ax.set_xlabel("network size $N$")
    ax.set_ylabel("fitting time per network (s)")
    ax.set_title("(a) cost", pad=3, fontsize=7.5)
    ax.legend(loc="upper left", handletextpad=0.4, labelspacing=0.3)

    # ---------------------------------------------------------- (b) accuracy
    ax = axes[1]
    ax.axhline(cap, color="#B0B0B0", lw=0.7, ls=(0, (4, 3)), zorder=0)
    ax.text(6.2, cap * 1.08, "reporting cap $3\\,000$ (not attained)",
            fontsize=5.6, color=GREY)
    for topo, (col, mk, ls, lb) in SPEC.items():
        rs = rows(d, topo)
        x = [q["N"] for q in rs]
        y = [q["vps"] for q in rs]
        lo = [max(0.0, q["vps"] - q["q1"]) for q in rs]
        hi = [max(0.0, q["q3"] - q["vps"]) for q in rs]
        ax.errorbar(x, y, yerr=[lo, hi], color=col, marker=mk, ls=ls, ms=3.6,
                    lw=1.0, elinewidth=0.6, capsize=1.6, label=lb,
                    mfc="none" if topo == "ba" else col, mew=0.9)
        for q in rs:                                     # mark capped cells
            if q["cap_hits"]:
                ax.plot(q["N"], q["vps"], marker="^", ms=6.5, ls="none",
                        color="#D55E00", zorder=5, clip_on=False)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(SIZES); ax.set_xticklabels([str(s) for s in SIZES])
    ax.set_xlabel("network size $N$")
    ax.set_ylabel("VPS (steps)")
    ax.set_ylim(4e2, cap * 1.5)
    ax.set_title("(b) horizon (all below cap)", pad=3, fontsize=7.5)

    # ---------------------------------------- (c) synchrony (why dense is easy)
    ax = axes[2]
    for topo, (col, mk, ls, lb) in SPEC.items():
        rs = rows(d, topo)
        ax.plot([q["N"] for q in rs], [q["r"] for q in rs], color=col,
                marker=mk, ls=ls, ms=3.8, lw=1.0, label=lb)
    ax.axhline(0.9, color="#B0B0B0", lw=0.6, ls=(0, (3, 3)), zorder=0,
               label="_")
    # the dashed line (r = 0.9, near synchronisation) is explained in the
    # caption; an inline label would collide with legend or dense branch
    ax.set_xscale("log")
    ax.set_xticks(SIZES); ax.set_xticklabels([str(s) for s in SIZES])
    ax.set_xlabel("network size $N$")
    ax.set_ylabel(r"order parameter $r$")
    ax.set_ylim(-0.03, 1.08)
    ax.set_title("(c) phase coherence", pad=3, fontsize=7.5)
    # empty band is r in (0.3, 0.7) at large N: er/ba sit near 0.1, dense near 1
    ax.legend(loc="center right", handletextpad=0.4, labelspacing=0.3,
              bbox_to_anchor=(1.0, 0.48))

    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"fig19_topo.{ext}"), bbox_inches="tight")
    check_overlaps(fig)
    print("wrote", os.path.join(FIG, "fig19_topo.pdf"))


def check_overlaps(fig, verbose=True):
    """Verify no annotation/legend box touches a data curve or another box."""
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bad = 0
    for ax in fig.axes:
        boxes = []
        for t in ax.texts:
            boxes.append(("text:" + t.get_text()[:18],
                          t.get_window_extent(rend)))
        lg = ax.get_legend()
        if lg is not None:
            boxes.append(("legend", lg.get_window_extent(rend)))
        # sample data lines densely in display space (labelled curves only;
        # annotation text may sit next to the unlabelled guide it labels)
        def sample(lines):
            out = []
            for ln in lines:
                xy = ln.get_xydata()
                if len(xy) < 2:
                    continue
                f = np.linspace(0, len(xy) - 1, 200)
                lo = np.floor(f).astype(int)
                hi = np.minimum(lo + 1, len(xy) - 1)
                w = f - lo
                xs = xy[lo, 0] * (1 - w) + xy[hi, 0] * w
                ys = xy[lo, 1] * (1 - w) + xy[hi, 1] * w
                out.append(ax.transData.transform(np.stack([xs, ys], axis=1)))
            return np.concatenate(out, axis=0) if out else np.zeros((0, 2))
        data_pts = sample([ln for ln in ax.lines if ln.get_label() and
                           not ln.get_label().startswith("_")])
        all_pts = sample(ax.lines)
        for name, bb in boxes:
            pts = all_pts if name == "legend" else data_pts
            inside = ((pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) &
                      (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)).sum()
            if inside and verbose:
                bad += 1
                print(f"  OVERLAP  {name!r} touches {inside} sampled curve pts")
    if verbose and not bad:
        print("  overlap check: clean")
    # pairwise box-vs-box collisions (legend vs annotation text, etc.)
    for ax in fig.axes:
        bxs = []
        for t in ax.texts:
            bxs.append((t.get_text()[:18], t.get_window_extent(rend)))
        lg = ax.get_legend()
        if lg is not None:
            bxs.append(("legend", lg.get_window_extent(rend)))
        for i in range(len(bxs)):
            for j in range(i + 1, len(bxs)):
                if bxs[i][1].overlaps(bxs[j][1]) and verbose:
                    print(f"  BOX COLLIDE  {bxs[i][0]!r} vs {bxs[j][0]!r}")
    return bad


if __name__ == "__main__":
    main()
