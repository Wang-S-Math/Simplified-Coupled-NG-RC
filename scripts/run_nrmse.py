# -*- coding: utf-8 -*-
"""NRMSE(t) curves -- the quantity whose first crossing of delta is the VPS.

Two figures
  nrmse_ablation : full local vs SCNG vs the aggressive ablation, in the regimes
                   that matter (nonlinear coupling, Gamma=I with coarse
                   sampling, the paper's own setting, and Rössler).
  nrmse_methods  : the eight methods of the manuscript, drawn at a fixed
                   lambda inside the reproducible part of the grid.

The normalisation is the same as in `validpt.vpt3`: every component is divided
by its standard deviation in the test block, then the RMS over the 3N
components is taken, and the result is averaged over starting points.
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
from matplotlib.ticker import NullLocator

sys.path.insert(0, _ROOT)
from scngrc import core, exp, pipe

FIG = os.path.join(_ROOT, "figures")
OUT = os.path.join(_ROOT, "results")
os.makedirs(FIG, exist_ok=True)
D, K, Q0 = 3, 3, 100
W7 = np.load(f"{_ROOT}/data/llzc7.npz")["arr_0"]
CC = exp.cc_of(W7)
N_ROLL, N_ST = 600, 12
LAMS = [10 ** p for p in np.arange(-3, -10.01, -0.5)]

plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.2, "axes.labelsize": 7.2,
                     "legend.fontsize": 6, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200,
                     "savefig.dpi": 300})


def nrmse_curves(Xtr, Xte, masks, n_tr=8000, n_va=1200, n_roll=N_ROLL,
                 n_starts=N_ST, cc=CC):
    tr, va = Xtr[:n_tr], Xtr[n_tr:n_tr + n_va]
    te = Xte
    out = {}
    for mask in masks:
        ds = exp.build_node_design(tr, cc, mask, D, K)
        bank, iil, jjl = [], [], []
        for i in range(7):
            Fi, ii, jj = ds[i]
            G = Fi[Q0:-1].T @ Fi[Q0:-1]
            B = Fi[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
            bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
            iil.append(ii)
            jjl.append(jj)
        vs = np.linspace(2 * K + 2, len(va) - n_roll - 2, 3).astype(int)
        tv = np.stack([va[s:s + n_roll] for s in vs], axis=1)
        best, bv = None, -1
        for lam in LAMS:
            pv = exp.rollout_multi([b[lam] for b in bank], (vs - 1), va, n_roll, cc,
                                   iil, jjl, D, K, masks=[mask] * 7)
            v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
            if v > bv:
                bv, best = v, lam
        ts = np.linspace(2 * K + 2, len(te) - n_roll - 3, n_starts).astype(int)
        pt = exp.rollout_multi([b[best] for b in bank], ts, te, n_roll, cc, iil,
                               jjl, D, K, masks=[mask] * 7)
        # pred[t] is the state at ts+t+1  ->  compare with ts+1 ...
        truth = np.stack([te[s + 1:s + 1 + n_roll] for s in ts], axis=1)
        sd = truth.reshape(-1, 21).std(0)
        e_all = np.sqrt(np.mean(((pt - truth) / sd) ** 2, axis=2))   # (steps, starts)
        err = np.median(e_all, axis=1)
        lo = np.percentile(e_all, 25, axis=1)
        hi = np.percentile(e_all, 75, axis=1)
        out[mask] = dict(err=err.tolist(), lo=lo.tolist(), hi=hi.tolist(),
                         vps=float(np.mean(exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0)))),
                         lam=best, nfeat=int(np.mean([b[LAMS[0]].shape[1] for b in bank])))
    return out


# ---------------------------------------------------------------- figure A
def fig_ablation():
    cfg = []
    W, Xtr, Xte = exp.load_repo(7)
    cfg.append(("linear $\\Gamma_{21}$, $\\varepsilon=0.3$, $\\Delta t=0.02$ (paper)",
                Xtr, Xte))
    Xn = core.integrate(W7, eps=1.0, dt=0.01, nsteps=48000, kind="lorenz", nl=1,
                        dt_int=0.005, transient=40.0)[::2]
    Xn = Xn / np.ceil(Xn.max() + 1)
    cfg.append(("quadratic coupling, $\\varepsilon=1$", Xn[:14000], Xn[14000:]))
    Xg = core.integrate(W7, eps=0.3, dt=0.01, nsteps=120000, kind="lorenz",
                        gamma=1, dt_int=0.0025, transient=40.0)[::5]
    Xg = Xg / np.ceil(Xg.max() + 1)
    cfg.append(("$\\Gamma=I$, $\\varepsilon=0.3$, $\\Delta t=0.05$",
                Xg[:14000], Xg[14000:]))

    STY = [("scng", "#D55E00", "-", "SCNG-RC"),
           ("self_lin", "#CC79A7", "--", "ablation (self-quad + linear nbr)"),
           ("full", "#0072B2", "-", "full local polynomial")]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True)
    store = {}
    for col, (title, Xtr_, Xte_) in enumerate(cfg):
        r = nrmse_curves(Xtr_, Xte_, [s[0] for s in STY])
        store[title] = r
        t = np.arange(1, N_ROLL + 1) * 0.02
        ax = axes[col]
        for m, c, ls, lab in STY:
            ax.semilogy(t, r[m]["err"], ls, color=c, lw=1.2, label=lab)
            ax.fill_between(t, r[m]["lo"], r[m]["hi"], color=c, alpha=0.10, lw=0)
        ax.axhline(0.5, color="#999999", ls=":", lw=0.8)
        ax.set_title(title, fontsize=6.8)
        ax.set_ylim(5e-4, 2.4)
        ax.set_xlim(0, 8)
        ax.set_xlabel("lead time")
        if col == 0:
            ax.set_ylabel("NRMSE$(t)$")
        ax.text(0.97, 0.06, "VPS " + "/".join(f"{r[m]['vps']:.0f}" for m, *_ in STY),
                transform=ax.transAxes, fontsize=5.4, color="#333333", ha="right")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/nrmse_ablation.{ext}")
    plt.close(fig)
    json.dump(store, open(f"{OUT}/nrmse_ablation.json", "w"), indent=1)
    for k, v in store.items():
        print(k, {m: (round(v[m]["vps"]), round(v[m]["err"][-1], 3))
                  for m in ("full", "scng", "self_lin")}, flush=True)


# ---------------------------------------------------------------- figure B
def fig_methods(N=7):
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    rng = np.random.default_rng(42)
    variants = {"NG-RC": ("global", None), "ING-RC": ("ing", cc),
                "SCNG-RC": ("scng", cc)}
    cA = [[j for j in range(N) if j != i] for i in range(N)]
    variants["ACNG-RC"] = ("scng", cA)
    c2 = [list(c) for c in cc]
    free = [(i, j) for i in range(N) for j in range(N) if j != i and j not in c2[i]]
    for k in rng.choice(len(free), 2, replace=False):
        c2[free[k][0]].append(free[k][1])
    variants["ZCNG-RC"] = ("scng", c2)
    c3 = [list(c) for c in cc]
    edges = [(i, j) for i in range(N) for j in c3[i]]
    for k in rng.choice(len(edges), 2, replace=False):
        c3[edges[k][0]].remove(edges[k][1])
    variants["JCNG-RC"] = ("scng", c3)
    variants["CNG-RC"] = ("local_nn", cc)

    STY = {"NG-RC": ("#000000", "D", "-"), "ING-RC": ("#7F7F7F", "x", ":"),
           "SCNG-RC": ("#D55E00", "^", "-"), "ACNG-RC": ("#CC79A7", "s", "--"),
           "ZCNG-RC": ("#009E73", "v", "-."), "JCNG-RC": ("#56B4E9", "P", "--"),
           "CNG-RC": ("#0072B2", "<", "-")}
    lam = 1e-5                      # reproducible part of the grid
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    tr, te = Xtr[:8000], Xte
    res = {}
    for name, (kind, c) in variants.items():
        if kind == "global":
            Lg = np.concatenate([np.roll(Xtr[:10000], s, axis=0) for s in range(K)], axis=1)
            ii, jj = np.triu_indices(Lg.shape[1], 0)
            F = np.hstack([Lg, Lg[:, ii] * Lg[:, jj], np.ones((len(Lg), 1))])
            G = F[Q0:-1].T @ F[Q0:-1]
            B = F[Q0:-1].T @ Xtr[Q0 + 1:, :] if False else F[Q0:-1].T @ Xtr[:10000][Q0 + 1:, :]
            w = core.solve_from_gram(G, B, lam)
            ts = np.linspace(2 * K + 2, len(te) - N_ROLL - 3, N_ST).astype(int)
            pred = exp.rollout_global_multi(w, ts, te, N_ROLL, D, K)
        else:
            ds = exp.build_node_design(tr, c, kind, D, K)
            wouts, iil, jjl = [], [], []
            for i in range(N):
                Fi, ii, jj = ds[i]
                G = Fi[Q0:-1].T @ Fi[Q0:-1]
                B = Fi[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
                wouts.append(core.solve_from_gram(G, B, lam))
                iil.append(ii)
                jjl.append(jj)
            ts = np.linspace(2 * K + 2, len(te) - N_ROLL - 3, N_ST).astype(int)
            pred = exp.rollout_multi(wouts, ts, te, N_ROLL, c, iil, jjl, D, K,
                                     masks=[kind] * N)
        truth = np.stack([te[s + 1:s + 1 + N_ROLL] for s in ts], axis=1)
        sd = truth.reshape(-1, 21).std(0)
        err = np.sqrt(np.mean(((pred - truth) / sd) ** 2, axis=2)).mean(1)
        res[name] = err.tolist()
        col, mk, ls = STY[name]
        ax.semilogy(np.arange(1, N_ROLL + 1) * 0.02, err, ls, color=col,
                    marker=mk, markevery=60, ms=3.2, lw=1.0, label=name)
    ax.axhline(0.5, color="#999999", ls=":", lw=0.8)
    ax.set_xlabel("lead time")
    ax.set_ylabel("NRMSE$(t)$")
    ax.set_title(f"{N}-oscillator system, $\\lambda=10^{{-5}}$", fontsize=7.5)
    ax.set_ylim(1e-4, 4)
    ax.legend(frameon=False, ncol=2, fontsize=5.8, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/nrmse_methods_N{N}.{ext}")
    plt.close(fig)
    json.dump(res, open(f"{OUT}/nrmse_methods_N{N}.json", "w"), indent=1)
    print("methods done", flush=True)


if __name__ == "__main__":
    fig_ablation()
    fig_methods(7)
    print("done")
