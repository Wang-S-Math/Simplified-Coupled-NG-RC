# -*- coding: utf-8 -*-
"""Two models with the same VPS but different error curves: why RMSE at a
fixed horizon is the more sensitive metric."""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, _ROOT)
from scngrc import core, exp, pipe

D, K, Q0 = 3, 3, 100
W = np.load(f"{_ROOT}/data/llzc7.npz")["arr_0"]
CC = exp.cc_of(W)
X = core.integrate(W, eps=1.0, dt=0.01, nsteps=24000, kind="lorenz", nl=1,
                   dt_int=0.005, transient=40.0)[::2]
X = X / np.ceil(X.max() + 1)
tr, va, te = X[:8000], X[8000:9200], X[9200:]
N_ROLL, N_ST = 200, 12

fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.6))
res = {}
for mask, col, lab in [("scng", "#D55E00", "SCNG-RC (keeps target×neighbour)"),
                       ("self_lin", "#CC79A7", "ablation (drops target×neighbour)")]:
    r = pipe.evaluate(X, CC, mask, D, K, n_tr=8000, n_va=1200, n_roll=N_ROLL,
                      n_starts=N_ST)
    ds = exp.build_node_design(tr, CC, mask, D, K)
    wouts, iil, jjl = [], [], []
    for i in range(7):
        Fi, ii, jj = ds[i]
        G = Fi[Q0:-1].T @ Fi[Q0:-1]
        B = Fi[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
        wouts.append(core.solve_from_gram(G, B, r["lam"]))
        iil.append(ii)
        jjl.append(jj)
    ts = np.linspace(3, len(te) - N_ROLL - 3, N_ST).astype(int)
    pred = exp.rollout_multi(wouts, ts, te, N_ROLL, CC, iil, jjl, D, K,
                             masks=[mask] * 7)
    truth = np.stack([te[s:s + N_ROLL] for s in ts], axis=1)
    sd = truth.reshape(-1, 21).std(0)
    err = np.sqrt(np.mean(((pred - truth) / sd) ** 2, axis=2)).mean(1)  # (n,)
    res[mask] = dict(err=err, vps=r["vps"], nfeat=r["nfeat"])
    axes[0].semilogy(np.arange(1, N_ROLL + 1) * 0.02, err, "-", color=col, lw=1.3, label=lab)
    vm = res[mask]["vps"]
    axes[0].plot([vm * 0.02], [0.5], "o", color=col, ms=5, mfc="white", mew=1.2)
    axes[0].annotate(f"VPS = {vm:.0f}", xy=(vm * 0.02, 0.5),
                     xytext=(vm * 0.02 - 1.2, 0.055), fontsize=6, color=col)
axes[0].axhline(0.5, color="#999999", ls="--", lw=0.8)
axes[0].text(0.12, 0.58, r"threshold $\delta=0.5$", fontsize=6, color="#666666")
axes[0].set_xlabel("lead time")
axes[0].set_ylabel("normalised RMSE(t)")
axes[0].set_title("same threshold, different curves", fontsize=7.5)
axes[0].legend(frameon=False, fontsize=5.8, loc="lower right")
axes[0].set_ylim(1e-3, 3)

h = np.arange(1, N_ROLL + 1)
ratio = res["self_lin"]["err"] / res["scng"]["err"]
axes[1].plot(h * 0.02, ratio, color="#333333", lw=1.2)
axes[1].axhline(1.0, color="#999999", ls=":", lw=0.8)
axes[1].set_xlabel("lead time")
axes[1].set_ylabel("RMSE ratio  self_lin / SCNG")
axes[1].set_title("the difference is multiplicative, not a shifted crossing",
                  fontsize=7.5)
axes[1].set_ylim(0.8, 2.2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{_ROOT}/figures/rmse_vs_vps.{ext}")
print({m: dict(vps=res[m]["vps"], nfeat=res[m]["nfeat"]) for m in res})
print("ratio at t=1,2,4:", [round(ratio[int(t / 0.02) - 1], 2) for t in (1, 2, 4)])
