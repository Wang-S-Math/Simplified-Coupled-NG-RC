# -*- coding: utf-8 -*-
"""Figures for the revision report (Okabe-Ito palette, no red/green coding)."""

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

OUT = os.path.join(_ROOT, "results")
FIG = os.path.join(_ROOT, "figures", "early")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.dpi": 300})
C = {"full": "#0072B2", "local_nn": "#56B4E9", "scng": "#D55E00",
     "self_lin": "#CC79A7", "ing": "#7F7F7F", "global": "#000000"}
MK = {"full": "o", "local_nn": "s", "scng": "^", "self_lin": "v", "ing": "x", "global": "D"}
LB = {"full": "local polynomial (all quadratic)", "local_nn": "as-coded CNG-RC",
      "scng": "SCNG-RC (proposed)", "self_lin": "self-quad + linear neighbours",
      "ing": "independent (no coupling)", "global": "global NG-RC"}


def load(n):
    return json.load(open(f"{OUT}/{n}.json"))


# ---------------------------------------------------------------- fig 1
def fig_validity():
    d = load("epssweep")
    dts = [0.02, 0.05, 0.10]
    eps_list = [0.03, 0.3, 1.0, 2.0]
    masks = ["full", "scng", "self_lin"]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.2))
    for ax, dt in zip(axes, dts):
        for m in masks:
            y = []
            for eps in eps_list:
                r = [q for q in d if q["eps"] == eps and q["dt"] == dt and q["mask"] == m][0]
                y.append(r["vps"])
            ax.plot(eps_list, y, marker=MK[m], color=C[m], label=LB[m], ms=3.5, lw=1.1)
        ax.set_xscale("log")
        ax.set_xlabel(r"coupling $\varepsilon$")
        ax.set_title(rf"$\Delta t = {dt:.2f}$")
        ax.set_ylim(-5, 420)
    axes[0].set_ylabel("VPS (steps)")
    axes[0].legend(loc="lower left", frameon=False)
    fig.suptitle("Validity boundary: prediction horizon vs coupling and sampling interval (N=7)", y=1.02, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig1_validity.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 2
def fig_ladder():
    methods = ["global", "full", "local_nn", "scng", "self_lin", "ing"]
    L = {N: load(f"ladder_N{N}") for N in (7, 10, 20)}
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5),
                             gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    y = np.arange(len(methods))
    h = 0.26
    for i, N in enumerate((7, 10, 20)):
        v = [L[N][m]["test"] for m in methods]
        ax.barh(y + (i - 1) * h, v, height=h, label=f"N={N}",
                color=["#0072B2", "#56B4E9", "#009E73"][i])
    ax.set_yticks(y)
    ax.set_yticklabels([LB[m] for m in methods])
    ax.invert_yaxis()
    ax.set_xlabel("VPS (mean over 20 starts)")
    ax.axvline(0, color="#333333", lw=0.8)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.30), ncol=3)
    ax.set_title("accuracy", fontsize=8)
    ax = axes[1]
    for i, N in enumerate((7, 10, 20)):
        v = [L[N][m]["nfeat"] for m in methods]
        ax.barh(y + (i - 1) * h, v, height=h, color=["#0072B2", "#56B4E9", "#009E73"][i])
    ax.set_yticks(y); ax.set_yticklabels([])
    ax.set_xscale("log")
    ax.set_xlabel("features $F_i$ (log)")
    ax.set_title("model size", fontsize=8)
    for i, N in enumerate((7, 10, 20)):
        for k, m in enumerate(methods):
            ax.text(L[N][m]["nfeat"] * 1.12, k + (i - 1) * h, f"{int(round(L[N][m]['nfeat']))}",
                    va="center", fontsize=5.4, color="#444444")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig2_ladder.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 3
def roc(G, W):
    m = ~np.eye(len(W), dtype=bool)
    lab = (W > 0.01)[m]
    s = G[m]
    tpr, fpr = [0.0], [0.0]
    for th in np.sort(np.unique(s))[::-1]:
        p = s >= th
        tpr.append((p & lab).sum() / max(1, lab.sum()))
        fpr.append((p & ~lab).sum() / max(1, (~lab).sum()))
    return np.array(fpr), np.array(tpr)


def fig_infer():
    from matplotlib.patches import Rectangle
    d = load("infer")
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.35))
    for N, ax in zip(["7", "10"], axes[:2]):
        W = np.array(d[N]["W"])
        f, t = roc(np.array(d[N]["G_out"]), W)
        a1 = np.trapezoid(t, f)
        f, t = roc(np.array(d[N]["G_in"]), W)
        a2 = np.trapezoid(t, f)
        f, t = roc(np.array(d[N]["G_out"]), W)
        ax.plot(f, t, "-", color=C["scng"], lw=1.4)
        f, t = roc(np.array(d[N]["G_in"]), W)
        ax.plot(f, t, "--", color="#000000", lw=1.0)
        ax.plot([0, 1], [0, 1], ":", color="#bbbbbb", lw=0.8)
        ax.set_xlabel("false-positive rate")
        if N == "7":
            ax.set_ylabel("true-positive rate")
        ax.set_title(f"N={N}:  AUC$_{{out}}$={a1:.2f}, AUC$_{{in}}$={a2:.2f}", fontsize=7.5)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    axes[0].text(0.55, 0.18, "solid: out-of-sample\ndashed: in-sample (Eq. 15)",
                 fontsize=6, color="#333333")
    z = load("infer_robust")["zero_indeg"]
    G = np.array(z["G"])
    ax = axes[2]
    im = ax.imshow(G, cmap="RdBu_r", vmin=-0.25, vmax=0.25)
    ax.add_patch(Rectangle((-0.5, 4.5), 7, 1, fill=False, edgecolor="#111111", lw=1.2, ls="--"))
    ax.set_title("node 5 has no in-neighbour\n$g_{5j}<0$ for every $j$: no edge inferred", fontsize=7)
    ax.set_xlabel("candidate source $j$")
    ax.set_ylabel("target $i$")
    ax.set_xticks(range(7)); ax.set_yticks(range(7))
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"$g_{ij}$", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig3_inference.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 4
def fig_edges():
    d = load("edges")["7"]
    r = np.sort(np.array([q["vps"] for q in d["remove"]]))
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.3))
    ax = axes[0]
    ax.axhline(d["base"], color="#000000", ls="--", lw=1)
    ax.text(len(r) - 0.5, d["base"] + 12, f"true graph: {d['base']:.0f}", ha="right", fontsize=6.5)
    ax.vlines(np.arange(1, len(r) + 1), 0, r, color="#dddddd", lw=0.8)
    ax.scatter(np.arange(1, len(r) + 1), r, s=22, color=C["scng"], zorder=3)
    ax.set_xlabel("true edge removed (sorted)")
    ax.set_ylabel("VPS")
    ax.set_ylim(0, d["base"] * 1.18)
    ax.set_title(f"every one of the {len(r)} edges costs 40-70%", fontsize=7.5)
    ax = axes[1]
    rng = np.random.default_rng(0)
    for k, col, mk in [(1, "#0072B2", "o"), (2, "#56B4E9", "s"), (5, "#009E73", "^"),
                       (10, "#CC79A7", "v")]:
        a = np.array([q["vps"] for q in d["add"] if q["k"] == k])
        ax.scatter(np.full(len(a), k) + rng.normal(0, 0.12, len(a)), a,
                   s=16, color=col, marker=mk, label=f"+{k} false")
    ax.axhline(d["base"], color="#000000", ls="--", lw=1)
    ax.set_xlabel("number of spurious edges added")
    ax.set_ylabel("VPS")
    ax.set_xticks([1, 2, 5, 10])
    ax.set_xlim(0, 11)
    ax.set_title("false positives: no measurable cost", fontsize=7.5)
    ax.legend(frameon=False, ncol=2, loc="lower left", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig4_edges.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 5
def fig_timing():
    d = {q["N"]: q for q in load("dual")}
    L = {N: load(f"ladder_N{N}") for N in (7, 10, 20)}
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.5))
    ax = axes[0]
    Ns = [7, 10, 20]
    build = [L[N]["scng"]["t_build"] * 1e3 for N in Ns]
    gram = [L[N]["scng"]["t_gram"] * 1e3 for N in Ns]
    solve = [L[N]["scng"]["t_solve"] * 1e3 for N in Ns]
    x = np.arange(len(Ns))
    ax.bar(x, build, 0.55, color="#0072B2", label="feature construction")
    ax.bar(x, gram, 0.55, bottom=build, color="#56B4E9", label="Gram matrix")
    ax.bar(x, solve, 0.55, bottom=np.array(build) + np.array(gram),
           color="#CC79A7", label="solve (19 $\\lambda$ values)")
    for i, N in enumerate(Ns):
        tot = build[i] + gram[i] + solve[i]
        ax.text(i, tot * 1.04, f"{tot:.0f} ms", ha="center", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([f"N={N}" for N in Ns])
    ax.set_ylabel("training time (ms)")
    ax.set_title("SCNG-RC: feature construction is not negligible", fontsize=7.5)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax = axes[1]
    sg = [L[N]["scng"]["t_build"] + L[N]["scng"]["t_gram"] + L[N]["scng"]["t_solve"] for N in Ns]
    ax.plot([7, 10, 20], sg, "o-", color=C["scng"], lw=1.2, ms=4,
            label="SCNG-RC (proposed)")
    gl = [L[N]["global"]["t_build"] + L[N]["global"]["t_gram"] + L[N]["global"]["t_solve"] for N in Ns]
    ax.plot([7, 10, 20], gl, "D-", color="#000000", lw=1.2, ms=4,
            label="global NG-RC, primal solve")
    ax.plot([50], [d[50]["t_total"]], "D", color="#000000", ms=5, mfc="white",
            label="global NG-RC, N=50, dual solver")
    ax.text(39, d[50]["t_total"] * 1.35, "1.6 GB\n(primal: 83 GB)", fontsize=5.8,
            color="#333333", ha="right")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("number of oscillators N")
    ax.set_ylabel("training time (s)")
    ax.set_xticks([7, 10, 20, 50]); ax.set_xticklabels([7, 10, 20, 50])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_title("global cost grows far faster than N", fontsize=7.5)
    ax.legend(frameon=False, fontsize=6.2, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig5_timing.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 6
def fig_ks():
    d = load("ks")["ks"]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for m, col in [("scng", C["scng"]), ("ing", C["ing"])]:
        for s, ls in [(1, "-"), (2, "--"), (3, ":")]:
            yy = [q["vps"] for k in (1, 2, 3, 4) for q in d
                  if q["k"] == k and q["s"] == s and q["mask"] == m]
            ax.plot([1, 2, 3, 4], yy, ls, color=col, marker=MK[m], ms=3,
                    label=f"{LB[m].split(chr(40))[0].strip()}, s={s}")
    ax.set_xlabel("delay embedding length $k$")
    ax.set_ylabel("VPS")
    ax.set_title("k and s sensitivity (N=7, $\\varepsilon=0.3$)", fontsize=7.5)
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="center right", bbox_to_anchor=(1.0, 0.42))
    fig.tight_layout()
    fig.savefig(f"{FIG}/fig6_ks.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_validity, fig_ladder, fig_infer, fig_edges, fig_timing, fig_ks):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:
            print("FAIL", f.__name__, type(e).__name__, e)
