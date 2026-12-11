# -*- coding: utf-8 -*-
"""Reproduce the manuscript's data figures and restyle them.

Protocol is the one used in the published scripts (single starting point at the
end of the training block, lambda grid 10^[-1 .. -9.5], global model rolled
2000 steps, local models 1000).

Two things are produced for every network size:
  * the VPS curve of the eight methods, with the numerically unstable part of
    the lambda grid shaded;
  * the per-lambda training time, split by stage.

Colours are the Okabe-Ito colour-blind safe palette; every curve also carries a
distinct marker and line style, so nothing is encoded by colour alone.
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

import sys, os, json, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

sys.path.insert(0, _ROOT)
from scngrc import core, exp

D, K, Q0 = 3, 3, 100
LAMS = 10 ** np.arange(-1, -9.5, -0.5)
STABLE = 1e-5                      # below this the Gram matrix is numerically singular
FIG = os.path.join(_ROOT, "figures")
OUT = os.path.join(_ROOT, "results")
os.makedirs(FIG, exist_ok=True)

STYLE = {
    "NG-RC":    ("#000000", "D", "-",   "global NG-RC"),
    "ING-RC":   ("#7F7F7F", "x", ":",   "independent NG-RC"),
    "SCNG-RC":  ("#D55E00", "^", "-",   "SCNG-RC (proposed)"),
    "ACNG-RC":  ("#CC79A7", "s", "--",  "all-neighbour CNG-RC"),
    "ZCNG-RC":  ("#009E73", "v", "-.",  "SCNG + 2 false edges"),
    "JCNG-RC":  ("#56B4E9", "P", "--",  "SCNG - 2 true edges"),
    "RCNG-RC":  ("#8B5A2B", "o", ":",   "SCNG, rewired"),
    "CNG-RC":   ("#0072B2", "<", "-",   "full local (CNG-RC)"),
}
ORDER = ["NG-RC", "ING-RC", "SCNG-RC", "ACNG-RC", "ZCNG-RC", "JCNG-RC",
         "RCNG-RC", "CNG-RC"]
ORDER50 = ["ING-RC", "SCNG-RC", "ZCNG-RC", "JCNG-RC", "RCNG-RC", "CNG-RC"]


def methods_for(N):
    """Neighbour lists and feature kind of every variant."""
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    rng = np.random.default_rng(42)
    out = {}
    out["NG-RC"] = dict(kind="global", cc=None)
    out["ING-RC"] = dict(kind="ing", cc=cc)
    out["SCNG-RC"] = dict(kind="scng", cc=cc)
    out["ACNG-RC"] = dict(kind="scng",
                          cc=[[j for j in range(N) if j != i] for i in range(N)])
    c2 = [list(c) for c in cc]
    free = [(i, j) for i in range(N) for j in range(N) if j != i and j not in c2[i]]
    for k in rng.choice(len(free), 2, replace=False):
        c2[free[k][0]].append(free[k][1])
    out["ZCNG-RC"] = dict(kind="scng", cc=c2)
    c3 = [list(c) for c in cc]
    edges = [(i, j) for i in range(N) for j in c3[i]]
    for k in rng.choice(len(edges), 2, replace=False):
        c3[edges[k][0]].remove(edges[k][1])
    out["JCNG-RC"] = dict(kind="scng", cc=c3)
    c4 = [[] for _ in range(N)]
    for k in rng.choice(len(free), len(edges), replace=False):
        c4[free[k][0]].append(free[k][1])
    out["RCNG-RC"] = dict(kind="scng", cc=c4)
    # the variant implemented in the earlier public code (no neighbour-neighbour)
    out["CNG-RC"] = dict(kind="local_nn", cc=cc)
    return W, Xtr, Xte, out


def curve(N, name, spec, n_global=2000, n_local=1000):
    """VPS and per-lambda time for one method."""
    W, Xtr, Xte, _ = methods_for(N)
    cc = spec["cc"]
    kind = spec["kind"]
    res = dict(nfeat=0, vps=[], t_build=0.0, t_gram=0.0, t_solve=[])
    t0 = time.perf_counter()
    if kind == "global":
        Lg = np.concatenate([np.roll(Xtr, s, axis=0) for s in range(K)], axis=1)
        ii, jj = np.triu_indices(Lg.shape[1], 0)
        F = np.hstack([Lg, Lg[:, ii] * Lg[:, jj], np.ones((len(Lg), 1))])
        res["t_build"] = time.perf_counter() - t0
        Y = Xtr[Q0 + 1:, :]
        res["nfeat"] = F.shape[1]
        hist = np.stack([Xtr[-1 - s] for s in range(K)])
        for lam in LAMS:
            t1 = time.perf_counter()
            G = F[Q0:-1].T @ F[Q0:-1]
            B = F[Q0:-1].T @ Y
            res["t_gram"] = time.perf_counter() - t1
            t1 = time.perf_counter()
            w = core.solve_from_gram(G, B, lam)
            res["t_solve"].append(time.perf_counter() - t1)
            pred = exp.rollout_global_multi(w, np.array([len(Xtr) - 1]), Xtr,
                                            n_global, D, K)[:, 0]
            res["vps"].append(core.vps(pred, Xte[:n_global], 0.5))
        return res

    ds = exp.build_node_design(Xtr, cc, kind, D, K)
    res["t_build"] = time.perf_counter() - t0
    res["nfeat"] = float(np.mean([ds[i][0].shape[1] for i in range(N)]))
    hist = np.stack([Xtr[-1 - s] for s in range(K)])
    for lam in LAMS:
        t1 = time.perf_counter()
        Gs, Bs = [], []
        for i in range(N):
            Fi, ii, jj = ds[i]
            Gs.append(Fi[Q0:-1].T @ Fi[Q0:-1])
            Bs.append(Fi[Q0:-1].T @ Xtr[Q0 + 1:, i * D:(i + 1) * D])
        res["t_gram"] = time.perf_counter() - t1
        t1 = time.perf_counter()
        wouts = [core.solve_from_gram(Gs[i], Bs[i], lam) for i in range(N)]
        res["t_solve"].append(time.perf_counter() - t1)
        iil = [ds[i][1] for i in range(N)]
        jjl = [ds[i][2] for i in range(N)]
        pred = exp.rollout_multi(wouts, np.array([len(Xtr) - 1]), Xtr, n_local, cc, iil, jjl,
                                 D, K, masks=[kind] * N)
        res["vps"].append(core.vps(pred[:, 0], Xte[:n_local], 0.5))
    return res


def fig_one_size(N, rec, methods, tag=""):
    SHORT = {"NG-RC": "NG", "ING-RC": "ING", "SCNG-RC": "SCNG", "ACNG-RC": "ACNG",
             "ZCNG-RC": "ZCNG", "JCNG-RC": "JCNG", "RCNG-RC": "RCNG", "CNG-RC": "CNG"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.085, right=0.99, top=0.87, bottom=0.42, wspace=0.34)
    ax = axes[0]
    ax.axvspan(np.log10(LAMS[-1]) - 0.2, np.log10(STABLE), color="#EFEFEF", zorder=0)
    ax.text(np.log10(2.2e-9), 0.5, "numerically unstable",
            transform=ax.get_xaxis_transform(), fontsize=4.6, color="#777777",
            ha="left", va="center", rotation=90)
    for m in methods:
        col, mk, ls, lab = STYLE[m]
        ax.plot(np.log10(LAMS), rec[m]["vps"], ls, color=col, marker=mk, ms=3.0,
                lw=1.0, label=lab, clip_on=True)
    ax.set_xlabel(r"$\log_{10}\lambda$")
    ax.set_ylabel("VPS (steps)")
    ax.set_title(f"{N}-oscillator system")
    ax.set_ylim(-20, None)
    ax.legend(frameon=False, fontsize=5.0, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.26), handlelength=1.4, columnspacing=0.6,
              handletextpad=0.3)
    ax2 = axes[1]
    y = np.arange(len(methods))
    tb = np.array([rec[m]["t_build"] for m in methods]) * 1e3
    tg = np.array([rec[m]["t_gram"] for m in methods]) * 1e3
    ts = np.array([np.mean(rec[m]["t_solve"]) for m in methods]) * 1e3
    ax2.barh(y - 0.24, tb, 0.24, color="#0072B2", label="feature build")
    ax2.barh(y, tg, 0.24, color="#56B4E9", label="Gram matrix")
    ax2.barh(y + 0.24, ts, 0.24, color="#CC79A7", label=r"solve (per $\lambda$)")
    ax2.set_yticks(y)
    ax2.set_yticklabels([SHORT[m] for m in methods], fontsize=6)
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlabel(r"time per $\lambda$ (ms, log)")
    ax2.set_title("training time")
    ax2.legend(frameon=False, fontsize=5.2, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, -0.26))
    xmax = max(tb + tg + ts)
    for i, m in enumerate(methods):
        ax2.text(xmax * 1.5, i, f"{tb[i] + tg[i] + ts[i]:.0f}", va="center",
                 ha="left", fontsize=5.0, color="#444444")
    ax2.set_xlim(right=xmax * 8)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/vps_time_N{N}.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    sizes = [int(a) for a in sys.argv[1:]] or [7, 10, 20]
    all_rec = {}
    for N in sizes:
        W, Xtr, Xte, specs = methods_for(N)
        methods = ORDER if N < 50 else ORDER50
        rec = {}
        for m in methods:
            t0 = time.perf_counter()
            rec[m] = curve(N, m, specs[m])
            print(f"N={N:2d} {m:8s} F={rec[m]['nfeat']:7.0f} "
                  f"maxVPS={max(rec[m]['vps']):5.0f} "
                  f"maxStable={max(np.array(rec[m]['vps'])[LAMS >= STABLE]):5.0f} "
                  f"({time.perf_counter() - t0:.1f}s)", flush=True)
        all_rec[str(N)] = rec
        fig_one_size(N, rec, methods, "a")
        json.dump(all_rec, open(f"{OUT}/repro_figs.json", "w"), indent=1)
    print("done")
