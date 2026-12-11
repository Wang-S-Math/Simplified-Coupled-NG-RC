# -*- coding: utf-8 -*-
"""Reproduce the manuscript's inference figures (TP.pdf / TP2.pdf) and restyle
them so that true positives, false positives and false negatives are encoded by
*glyph* as well as colour (the published version uses green / red / purple).

Also prints the confusion matrix and F1 for every threshold, to be compared
with Tables III and IV of the manuscript.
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
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

OUT = os.path.join(_ROOT, "results")
FIG = os.path.join(_ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "figure.dpi": 200,
                     "savefig.dpi": 300, "axes.spines.top": False,
                     "axes.spines.right": False})

# Okabe-Ito, colour-blind safe
C_TP = "#0072B2"      # blue
C_FP = "#E69F00"      # orange
C_FN = "#999999"      # grey  (hollow + cross)
C_TN = "#F2F2F2"


def classify(G, W, rho, use_rowmax=True):
    N = len(W)
    mask = ~np.eye(N, dtype=bool)
    if use_rowmax:
        rm = G / np.where(G.max(1, keepdims=True) > 0, G.max(1, keepdims=True), 1)
        pred = (rm >= rho) & mask & (G > 0)
    else:
        pred = (G >= rho) & mask
    truth = (W > 0.01) & mask
    tp, fp = pred & truth, pred & ~truth
    fn = ~pred & truth
    ntp, nfp, nfn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    prec = ntp / max(1, ntp + nfp)
    rec = ntp / max(1, ntp + nfn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return pred, tp, fp, fn, dict(TP=ntp, FP=nfp, FN=nfn, F1=f1)


def panel(ax, W, tp, fp, fn, title, show_grid=True):
    N = len(W)
    ax.imshow(np.zeros((N, N)), cmap="Greys", vmin=0, vmax=1)
    for i in range(N):
        for j in range(N):
            if i == j:
                ax.add_patch(Rectangle((j - .45, i - .45), .9, .9, fc="#DDDDDD",
                                       ec="white", lw=.5))
                continue
            if tp[i, j]:
                ax.add_patch(Rectangle((j - .42, i - .42), .84, .84, fc=C_TP,
                                       ec="white", lw=.6))
            elif fp[i, j]:
                ax.add_patch(Rectangle((j - .42, i - .42), .84, .84, fc=C_FP,
                                       ec="white", lw=.6, hatch="///"))
            elif fn[i, j]:
                ax.add_patch(Rectangle((j - .42, i - .42), .84, .84, fc="white",
                                       ec=C_FN, lw=.9, ls="--"))
                ax.plot([j - .22, j + .22], [i - .22, i + .22], color=C_FN, lw=.8)
                ax.plot([j - .22, j + .22], [i + .22, i - .22], color=C_FN, lw=.8)
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.set_xticklabels(range(1, N + 1), fontsize=5.5)
    ax.set_yticklabels(range(1, N + 1), fontsize=5.5)
    ax.set_xlabel("source node $j$", fontsize=6.5)
    ax.set_ylabel("target node $i$", fontsize=6.5)
    ax.set_title(title, fontsize=7, pad=4)
    for s in ax.spines.values():
        s.set_visible(False)
    if show_grid:
        ax.set_xticks(np.arange(-.5, N, 1), minor=True)
        ax.set_yticks(np.arange(-.5, N, 1), minor=True)
        ax.grid(which="minor", color="white", lw=.6)
        ax.tick_params(which="minor", length=0)


def score_matrix(N, lam=1e-4):
    """In-sample one-step error reduction g_ij (Eq. 15 of the manuscript)."""
    sys.path.insert(0, _ROOT)
    from scngrc import exp
    from run_infer import one_step_err
    W, Xtr, _ = exp.load_repo(N)
    tr, va = Xtr[:10000], Xtr[10000:13000]
    G = np.zeros((N, N))
    for i in range(N):
        e0, _ = one_step_err(tr, va, i, [], lam)
        for j in range(N):
            if i == j:
                continue
            e1, _ = one_step_err(tr, va, i, [j], lam)
            G[i, j] = (e0 - e1) / e0
    return W, G


def make(N, key, rhos, lam=1e-4):
    W, G = score_matrix(N, lam)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
    panel(axes[0], W, (W > .01) & ~np.eye(N, dtype=bool), np.zeros_like(W, bool),
          np.zeros_like(W, bool), "(a) ground truth $W_{%d}$" % N)
    rows = []
    for k, (ax, rho) in enumerate(zip(axes[1:], rhos)):
        pred, tp, fp, fn, st = classify(G, W, rho)
        rows.append((rho, st))
        panel(ax, W, tp, fp, fn,
              f"({'bcd'[k]}) $\\rho={rho:.2f}$,  F1={st['F1']:.2f}")
    handles = [Patch(fc=C_TP, ec="white", label="true positive"),
               Patch(fc=C_FP, ec="white", hatch="///", label="false positive"),
               Patch(fc="white", ec=C_FN, ls="--", label="false negative"),
               Patch(fc="#DDDDDD", ec="white", label="diagonal (excluded)")]
    fig.legend(handles=handles, frameon=False, ncol=4, fontsize=6,
               loc="lower center", bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/infer_N{N}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"--- N={N} (in-sample score, row-max rule)")
    for rho, st in rows:
        print(f"  rho={rho:4.2f}  TP={st['TP']:2d} FP={st['FP']:2d} FN={st['FN']:2d} "
              f"F1={st['F1']:.2f}")
    return rows


if __name__ == "__main__":
    make(7, "G", [0.10, 0.05, 0.01])
    make(10, "G", [0.80, 0.10, 0.08])
    print("done")
