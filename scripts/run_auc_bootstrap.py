# -*- coding: utf-8 -*-
"""E9e : bootstrap 95% CIs on the tab:basecomp AUCs (and the SINDy row).

A single AUC over 42 (N=7) or 90 (N=10) ordered pairs
carries sampling uncertainty.  We bootstrap the NODES: resample N nodes with
replacement, retaining their sampling multiplicities, rebuild the ordered-pair
scores/labels from the stored score matrices, recompute the AUC, repeat 1000x.
Ordered pairs corresponding to the same original node (the diagonal of the
resampled index matrix) are excluded, resamples containing only one edge class
are discarded, and the 95% interval is given by the empirical 2.5th and 97.5th
percentiles of the valid bootstrap AUCs.  Resampling whole nodes (not lone
pairs) keeps the edges of a resampled node mutually consistent, so the CI
reflects which oscillators were drawn, not an independence assumption the
pairs do not satisfy.  Pure post-processing of stored score matrices.

Sources (each the exact matrix the table quotes):
  criterion : infer.json G_out
  pcmci/te/lasso : base_best.json S   (the tab:basecomp values, unified tuning)
  sindy     : sindy_infer.json S      (new E9a row)
Writes results/auc_bootstrap.json.
"""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import sys, json
import numpy as np

OUT = os.path.join(_ROOT, "results")
RNG = np.random.default_rng(12345)
B = 1000


def auc(s, lab):
    pos, neg = s[lab], s[~lab]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float((np.sum(pos[:, None] > neg[None, :])
                  + 0.5 * np.sum(pos[:, None] == neg[None, :]))
                 / (len(pos) * len(neg)))


def node_bootstrap(S, W, B=B):
    N = S.shape[0]
    lab = (W > 0.01)
    aucs = []
    for _ in range(B):
        idx = RNG.integers(0, N, N)
        Sb = S[np.ix_(idx, idx)]
        Wb = lab[np.ix_(idx, idx)]
        # exclude ordered pairs whose two entries are the same original node
        m = idx[:, None] != idx[None, :]
        a = auc(Sb[m], Wb[m])
        if np.isfinite(a):
            aucs.append(a)
    aucs = np.array(aucs)
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)), aucs


inf = json.load(open(f"{OUT}/infer.json"))
best = json.load(open(f"{OUT}/base_best.json"))
syn = json.load(open(f"{OUT}/sindy_infer.json"))
try:
    tef = json.load(open(f"{OUT}/te_fullstate.json"))
except FileNotFoundError:
    tef = None

res = {}
for N in ("7", "10"):
    W = np.array(inf[N]["W"], float)
    mats = {
        "criterion": np.array(inf[N]["G_out"], float),
        "pcmci": np.array(best[N]["pcmci"]["S"], float),
        "te": np.array(best[N]["te"]["S"], float),
        "lasso": np.array(best[N]["lasso"]["S"], float),
        "sindy": np.array(syn[N]["S"], float),
    }
    if tef is not None:
        mats["te_fullstate"] = np.array(tef[N]["S"], float)
    res[N] = {}
    for name, S in mats.items():
        m = ~np.eye(S.shape[0], dtype=bool)
        lab = (W > 0.01)[m]
        point = auc(S[m], lab)
        lo, hi, _ = node_bootstrap(S, W)
        res[N][name] = dict(AUC=point, ci_lo=lo, ci_hi=hi)
        print(f"N={N:>2} {name:>12}: AUC={point:.3f}  95%CI=[{lo:.3f},{hi:.3f}]",
              flush=True)

json.dump(res, open(f"{OUT}/auc_bootstrap.json", "w"), indent=1)
print("wrote", f"{OUT}/auc_bootstrap.json", flush=True)
