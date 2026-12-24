# -*- coding: utf-8 -*-
"""Inference panels drawn from the *out-of-sample* score.

FIG 19 and FIG 20 as they stand are drawn from the in-sample g_ij, which is
the optimistic statistic identified as a defect in Sec. IV.H point (i); their
captions say so explicitly ("computed in sample ... so that the panels
reproduce Tables XIII/XIV").  TABLE XII already carries the out-of-sample rule, but
the figure still shows the leaked one, so a reader who looks at the figure
sees the optimistic edge sets.

This script produces *alternative* panels from the out-of-sample score stored
in results/infer.json (key "G_out"), classifying with

  (a) the same absolute threshold that TABLE XII's FPR<=5% row uses, and
  (b) the row-maximum rule applied to the out-of-sample score,

so that a replacement figure would agree with the out-of-sample rows of TABLE XII
rather than with Tables XIII/XIV.  The N=7 panel is written as
fig15_infer_N7_oos.* in figures/.

NOTE (superseded scope): this script used to also write fig16_infer_N10_oos,
but the manuscript's Figure 16 was redrawn by make_figs_zw.py (Granger-inspired
baseline comparison: retrospective ROC / row-mean rule / closed-loop K*), and
shipping that panel from here would overwrite the current figure.  The N=10
loop is therefore dropped; re-add it only if the older narrative is ever needed.

Style is imported from draw_data_figs.py so the glyphs and colours are
literally the ones the manuscript legend describes.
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
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import draw_data_figs as dd
from draw_data_figs import panel, classify, _FNLegend, C_TP, C_FP, C_FN

OUT = os.path.join(_ROOT, "results")
FIGDIR = os.path.join(_ROOT, "figures")

TH = json.load(open(os.path.join(OUT, "infer_table.json")))


def fpr_rule_rows(N):
    """Absolute threshold + FPR of the calibrated row of TABLE XII."""
    for r in TH[str(N)]:
        if r.get("kind") == "abs":
            return float(r["rho"]), float(r["fpr"])
    raise KeyError(N)


def classify_abs(G, Wm, rho):
    N = len(Wm)
    mask = ~np.eye(N, dtype=bool)
    pred = (G >= rho) & mask
    truth = (Wm > 0.01) & mask
    tp, fp, fn = pred & truth, pred & ~truth, ~pred & truth
    prec = tp.sum() / max(1, tp.sum() + fp.sum())
    rec = tp.sum() / max(1, tp.sum() + fn.sum())
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return tp, fp, fn, float(f1)


def main():
    S = json.load(open(os.path.join(OUT, "infer.json")))
    for N, name in ((7, "fig15_infer_N7_oos"),):
        Wm = np.array(S[str(N)]["W"])
        G_out = np.array(S[str(N)]["G_out"])
        G_in = np.array(S[str(N)]["G_in"])
        rho_abs, fpr = fpr_rule_rows(N)
        truth = (Wm > 0.01) & ~np.eye(N, dtype=bool)

        fig, axes = plt_subplots(1, 4, figsize=(6.9, 2.45))
        panel(axes[0], Wm, truth, np.zeros_like(truth), np.zeros_like(truth),
              r"(a) ground truth $W_{%d}$ (%d edges)" % (N, int(truth.sum())))
        # (b) out-of-sample score, calibrated absolute threshold (TABLE XII row)
        tp, fp, fn, f1 = classify_abs(G_out, Wm, rho_abs)
        panel(axes[1], Wm, tp, fp, fn,
              rf"(b) out of sample, $\theta={rho_abs:.4f}$" "\n"
              rf"$F_1={f1:.2f}$",
              show_y=True)
        # (c) out-of-sample score, row-maximum rule at rho = 0.10
        tp, fp, fn, f1 = classify(G_out, Wm, rho=0.10)
        panel(axes[2], Wm, tp, fp, fn,
              rf"(c) out of sample, row max" "\n"
              rf"$\rho=0.10$,  $F_1={f1:.2f}$")
        # (d) same row-max rule on the in-sample score: the optimism gap
        tp, fp, fn, f1 = classify(G_in, Wm, rho=0.10)
        panel(axes[3], Wm, tp, fp, fn,
              rf"(d) in sample, row max" "\n"
              rf"$\rho=0.10$,  $F_1={f1:.2f}$ (optimistic)")
        for ax in axes:                              # keep titles inside panels
            ax.title.set_fontsize(6.1)

        fnh = Patch(fc=C_FN, ec="white", label="false negative")
        handles = [Patch(fc=C_TP, ec="white", label="true positive"),
                   Patch(fc=C_FP, ec="white", hatch="////",
                         label="false positive"),
                   fnh, Patch(fc="#DDDDDD", ec="white", label="diagonal")]
        fig.legend(handles=handles, handler_map={fnh: _FNLegend()}, ncol=4,
                   loc="lower center", fontsize=6.3, bbox_to_anchor=(0.5, -0.01),
                   handletextpad=0.5, columnspacing=1.2, handlelength=1.4,
                   handleheight=1.2)
        fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.24,
                            wspace=0.16)
        os.makedirs(FIGDIR, exist_ok=True)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"),
                        bbox_inches="tight")
        print("wrote", os.path.join(FIGDIR, name + ".pdf"), flush=True)
        plt_close(fig)


# thin wrappers so the matplotlib state matches draw_data_figs
import matplotlib.pyplot as plt
plt_subplots = None


def _setup():
    global plt_subplots, plt_close
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 7.5,
        "legend.fontsize": 6.0, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.4,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "figure.dpi": 200, "savefig.dpi": 600, "pdf.fonttype": 42,
        "legend.frameon": False, "legend.handlelength": 1.6,
    })
    plt_subplots = plt.subplots
    plt_close = plt.close


_setup()

if __name__ == "__main__":
    main()
