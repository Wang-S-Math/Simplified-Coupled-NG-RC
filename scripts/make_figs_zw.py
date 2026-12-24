# -*- coding: utf-8 -*-
"""Redraw F16 (N=10 candidate graphs) and fig21 (K-sweep curves) for
the Granger-inspired score (our previous work, PRE 112, 054226 (2025)).

F16  fig16_infer_N10_oos.pdf: (a) true adjacency, (b) retrospective ROC
     threshold on -DE, (c) row-mean rule (their Method 1) on -DE,
     (d) closed-loop validation selection at K*.
fig21 fig21_infer_threshold_vps.pdf: zw ranking (from infer_sweep_zw.json)
     + row-centred validation score (infer_sweep_zw_improved.json)
     + TE and SINDy (from infer_sweep_vps.json).

Run from the repository root:
    python scripts/make_figs_zw.py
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
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = os.path.join(_ROOT, "results")
FIGDIR = os.path.join(_ROOT, "figures")

from scngrc import exp
from draw_data_figs import panel, _FNLegend, C_TP, C_FP, C_FN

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

zs = json.load(open(os.path.join(OUT, "zw_scores.json")))
sw = json.load(open(os.path.join(OUT, "infer_sweep_zw.json")))

# ---------------------------------------------------------------- F16
N = 10
DE = np.array(zs[str(N)]["DE"], float)
W = exp.load_repo(N)[0]
mask = ~np.eye(N, dtype=bool)
truth = (W > 0.01) & mask


def classify_pred(pred):
    tp = pred & truth
    fp = pred & ~truth & mask
    fn = ~pred & truth
    prec = tp.sum() / max(1, tp.sum() + fp.sum())
    rec = tp.sum() / max(1, tp.sum() + fn.sum())
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return tp, fp, fn, float(f1)


thr_roc = float(zs[str(N)]["ROC5"]["thr"])
kstar = max(sw[str(N)]["rows"], key=lambda r: (r["val"], -r["K"]))["K"]
pairs = [(i, j) for i in range(N) for j in range(N) if i != j]
S = -DE
order = np.argsort(-np.array([S[i, j] for i, j in pairs]), kind="stable")
Wk = np.zeros((N, N))
for t in order[:kstar]:
    i, j = pairs[t]
    Wk[i, j] = 1.0
pred_roc = (-DE >= thr_roc) & mask
pred_m1 = np.zeros_like(mask)
for i in range(N):
    row = np.array([DE[i, j] if j != i else np.inf for j in range(N)])
    fin = row[np.isfinite(row)]
    pred_m1[i] = row < fin.mean()
pred_m1 &= mask
pred_k = (Wk > 0) & mask

fig, axes = plt.subplots(1, 4, figsize=(6.9, 2.45))
panel(axes[0], W, truth, np.zeros_like(truth), np.zeros_like(truth),
      r"(a) ground truth $W_{%d}$ (%d edges)" % (N, int(truth.sum())))
for ax, (tag, pred) in zip(axes[1:], (
        (r"(b) ROC, $\mathrm{FPR}\leq 5\%$", pred_roc),
        (r"(c) row-mean rule", pred_m1),
        (rf"(d) closed loop, $K^*={kstar}$", pred_k))):
    tp, fp, fn, f1 = classify_pred(pred)
    panel(ax, W, tp, fp, fn, tag + "\n" + rf"$F_1={f1:.2f}$",
          show_y=(tag.startswith("(b)")))
for ax in axes:
    ax.title.set_fontsize(6.1)
fnh = Patch(fc=C_FN, ec="white", label="false negative")
handles = [Patch(fc=C_TP, ec="white", label="true positive"),
           Patch(fc=C_FP, ec="white", hatch="////", label="false positive"),
           fnh, Patch(fc="#DDDDDD", ec="white", label="diagonal")]
fig.legend(handles=handles, handler_map={fnh: _FNLegend()}, ncol=4,
           loc="lower center", fontsize=6.3, bbox_to_anchor=(0.5, -0.01),
           handletextpad=0.5, columnspacing=1.2, handlelength=1.4,
           handleheight=1.2)
fig.subplots_adjust(left=0.05, right=0.99, top=0.88, bottom=0.24, wspace=0.16)
fig.savefig(os.path.join(FIGDIR, "fig16_infer_N10_oos.pdf"),
            bbox_inches="tight")
plt.close(fig)
print("wrote fig16_infer_N10_oos", flush=True)

# ---------------------------------------------------------------- fig21
vps = json.load(open(os.path.join(OUT, "infer_sweep_vps.json")))
swi = json.load(open(os.path.join(OUT, "infer_sweep_zw_improved.json")))
STYLE = {
    "zw":      ("#0072B2", "o", "-", "Granger-inspired score"),
    "rc":      ("#E69F00", "v", ":", "row-centred score"),
    "te":      ("#009E73", "s", "--", "transfer entropy"),
    "sindy":   ("#CC79A7", "^", "-.", "SINDy"),
}
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.45), sharey=True)
for ax, N, tag in zip(axes, ("7", "10"), ("(a) $N=7$", "(b) $N=10$")):
    truth_v = vps[N]["truth"]["vps"]
    series = {"zw": sw[N]["rows"], "rc": swi[N]["de_raw_rc"]["rows"],
              "te": vps[N]["te"], "sindy": vps[N]["sindy"]}
    kcovs = {"zw": sw[N]["k_cov"], "rc": swi[N]["de_raw_rc"]["k_cov"],
             "te": next(r for r in vps[N]["te"] if r["fn"] == 0)["K"],
             "sindy": next(r for r in vps[N]["sindy"] if r["fn"] == 0)["K"]}
    for m in ("zw", "rc", "te", "sindy"):
        col, mk, ls, lab = STYLE[m]
        rows = series[m]
        K = np.array([r["K"] for r in rows])
        v = np.array([r["vps"] for r in rows])
        q1 = np.array([r["q1"] for r in rows])
        q3 = np.array([r["q3"] for r in rows])
        ax.fill_between(K, q1, q3, color=col, alpha=0.10, lw=0)
        ax.plot(K, v, color=col, ls=ls, marker=mk, ms=2.6,
                markevery=max(1, len(K) // 14), label=lab, lw=1.0)
        kc = kcovs[m]
        rc = next(r for r in rows if r["K"] == kc)
        ax.plot(kc, rc["vps"], marker="D", ms=5.2, mfc="none",
                mec=col, mew=1.1, ls="none", zorder=6)
    ax.axhline(truth_v, color="0.25", ls=(0, (4, 2)), lw=0.8)
    ax.text(ax.get_xlim()[1] * 0.985, truth_v + 6,
            "true topology (%.1f)" % truth_v,
            ha="right", va="bottom", fontsize=6.2, color="0.25")
    ax.set_title(tag, loc="left", pad=3)
    ax.set_xlabel("number of candidate edges $K$")
    ax.set_xlim(0, 42 if N == "7" else 90)
    ax.set_ylim(0, 430)
axes[0].set_ylabel("median VPS over twenty test starts")
handles = [Line2D([0], [0], color=STYLE[m][0], ls=STYLE[m][2],
                  marker=STYLE[m][1], ms=2.8, lw=1.0, label=STYLE[m][3])
           for m in ("zw", "rc", "te", "sindy")]
handles.append(Line2D([0], [0], color="0.25", ls=(0, (4, 2)), lw=0.8,
                      label="true topology"))
handles.append(Line2D([0], [0], marker="D", ms=4.6, mfc="none", mec="0.3",
                      ls="none", label="first full coverage"))
axes[0].legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.99),
               borderaxespad=0, labelspacing=0.25, handletextpad=0.6)
fig.tight_layout(pad=0.35, w_pad=1.0)
fig.savefig(os.path.join(FIGDIR, "fig21_infer_threshold_vps.pdf"),
            bbox_inches="tight", pad_inches=0.012)
print("saved fig21", flush=True)
