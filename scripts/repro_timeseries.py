# -*- coding: utf-8 -*-
"""Reproduce the manuscript's two time-series figures for the 7-oscillator net.

  * prediction error versus time for NG-RC / ING-RC / SCNG-RC   (7-1g.pdf)
  * true versus predicted x1, y1, z1 for the same three models  (7tpg.pdf)

Both are drawn at a fixed lambda inside the numerically well-conditioned part of
the grid (1e-5), so they are reproducible; the published panels were drawn at
whatever lambda maximised VPS, which is not reproducible (see the report).
Colours: Okabe-Ito; line styles differ as well, so the panels survive
greyscale printing and red-green colour blindness.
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
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, _ROOT)
from scngrc import core, exp

FIG = os.path.join(_ROOT, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "legend.fontsize": 6, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200,
                     "savefig.dpi": 300})
D, K, Q0, LAM = 3, 3, 100, 1e-5
N_ROLL = 1000
STY = [("NG-RC", "global", "#000000", "D", "-"),
       ("ING-RC", "ing", "#7F7F7F", "x", ":"),
       ("SCNG-RC", "scng", "#D55E00", "^", "-")]


def prepare(N=7):
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    out = {}
    hist = np.stack([Xtr[-1 - s] for s in range(K)])
    for name, kind, *_ in STY:
        if kind == "global":
            Lg = np.concatenate([np.roll(Xtr, s, axis=0) for s in range(K)], axis=1)
            ii, jj = np.triu_indices(Lg.shape[1], 0)
            F = np.hstack([Lg, Lg[:, ii] * Lg[:, jj], np.ones((len(Lg), 1))])
            Y = Xtr[Q0 + 1:, :]
            G = F[Q0:-1].T @ F[Q0:-1]
            B = F[Q0:-1].T @ Y
            w = core.solve_from_gram(G, B, LAM)
            pred = exp.rollout_global_multi(w, np.array([len(Xtr) - 1]), Xtr,
                                            N_ROLL, D, K)[:, 0]
        else:
            ds = exp.build_node_design(Xtr, cc, kind, D, K)
            wouts, iil, jjl = [], [], []
            for i in range(N):
                Fi, ii, jj = ds[i]
                G = Fi[Q0:-1].T @ Fi[Q0:-1]
                B = Fi[Q0:-1].T @ Xtr[Q0 + 1:, i * D:(i + 1) * D]
                wouts.append(core.solve_from_gram(G, B, LAM))
                iil.append(ii)
                jjl.append(jj)
            pred = exp.rollout_multi(wouts, np.array([len(Xtr) - 1]), Xtr, N_ROLL,
                                     cc, iil, jjl, D, K, masks=[kind] * N)[:, 0]
        out[name] = pred
    return out, Xte


def fig_error(preds, Xte):
    sd = Xte[:N_ROLL].std(0)
    t = np.arange(N_ROLL) * 0.02
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.0), sharey=True)
    for ax, (name, kind, col, mk, ls) in zip(axes, STY):
        p = preds[name]
        err = np.sqrt(np.mean(((p[:N_ROLL] - Xte[:N_ROLL]) / sd) ** 2, axis=1))
        ax.semilogy(t, np.maximum(err, 1e-6), ls, color=col, lw=1.1)
        ax.axhline(0.5, color="#999999", ls="--", lw=0.7)
        ax.text(0.02, 0.62, r"$\delta=0.5$", fontsize=5.5, color="#666666")
        ax.set_xlabel("time")
        ax.set_title(name)
        ax.set_ylim(1e-6, 3)
    axes[0].set_ylabel("normalised RMS error")
    fig.suptitle(r"prediction error, 7-oscillator network, $\lambda=10^{-5}$",
                 fontsize=8, y=1.02)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/error_vs_time.{ext}", bbox_inches="tight")
    plt.close(fig)


def fig_traces(preds, Xte):
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.1))
    comp = {"x$_1$": 0, "y$_1$": 1, "z$_1$": 2}
    t = np.arange(1, 401) * 0.02
    for ax, (lab, c) in zip(axes, comp.items()):
        ax.plot(t, Xte[:400, c], color="#BBBBBB", lw=2.8, alpha=0.55, label="true")
        for name, kind, col, mk, ls in STY:
            ax.plot(t, preds[name][:400, c], ls, color=col, lw=0.9, label=name)
        ax.set_xlabel("time")
        ax.set_title(lab)
    axes[0].set_ylabel("state")
    axes[1].legend(frameon=False, fontsize=6, ncol=4, loc="upper center",
                   bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/true_vs_pred.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    preds, Xte = prepare(7)
    fig_error(preds, Xte)
    fig_traces(preds, Xte)
    print("done")
