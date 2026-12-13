# -*- coding: utf-8 -*-
"""Gap 2, follow-up: is the readout's discrimination per-column or per-block?

run_gap_norm.py aggregates the readout energy by *candidate block*.  It found

  * ||W||_F is flat when spurious candidates are added (N=7: 4.32 -> 4.31)
    but halves when one true edge is deleted (4.32 -> 2.45),
  * E1 likewise flat for spurious candidates and 3.8x / 8.4x larger for a
    missing edge,

which supports the asymmetry but says nothing about *how* the fit suppresses
the useless columns.  This script answers that directly, at the selected
penalty, by reporting the root-mean-square coefficient of each column class:

    target linear | target quadratic | neighbour linear | target x neighbour
    split further into true-neighbour vs spurious-candidate columns.

If the spurious classes have a smaller RMS than the true classes, the sentence
in Sec. IV.H can stay.  If they do not --- and if the selected penalty is at
the numerical floor of the Gram matrix, where L2 does almost nothing --- the
mechanism is the small *covariance* of the uninformative columns, not the
penalty, and the wording must change.  Also printed: the eigenvalue range of
the Gram matrix, so the size of lambda relative to the spectrum is visible.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
LS = D * K
N_TR = 10000
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]


def rms(v):
    return float(np.sqrt(np.mean(np.asarray(v, float) ** 2))) if len(v) else float("nan")


def main():
    res = {}
    for N in (7, 10):
        Wm, Xtr, Xte = exp.load_repo(N)
        cc = exp.cc_of(Wm)
        lab = (Wm > 0.01)
        rng = np.random.default_rng(42)
        free = [(i, j) for i in range(N) for j in range(N)
                if j != i and j not in cc[i]]
        c2 = [list(x) for x in cc]
        for t in rng.choice(len(free), 10, replace=False):
            i, j = free[t]
            c2[i].append(j)

        tr = Xtr[:N_TR]
        ds = exp.build_node_design(tr, c2, "scng", D, K)
        classes = {k: [] for k in ("tgt_lin", "tgt_quad", "true_lin",
                                   "true_cross", "spur_lin", "spur_cross",
                                   "bias")}
        pv = {k: 0.0 for k in classes}          # share of output variance
        eigs = []
        for i in range(N):
            nb = c2[i]
            n_true = int(lab[i].sum())
            Fi, ii, jj = ds[i]
            G, B = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
            w = core.solve_from_gram(G, B, 1e-8)
            vals = np.linalg.eigvalsh(G)
            eigs.append((float(vals[0]), float(vals[-1])))
            colvar = np.mean(Fi[Q0:-1] ** 2, axis=0)     # <F_c^2>
            nlin = LS * (1 + len(nb))
            blk = np.repeat(np.arange(1 + len(nb)), LS)

            def add(key, cols):
                cols = np.asarray(cols, int)
                classes[key] += list(w[:, cols].ravel())
                pv[key] += float(np.sum(w[:, cols] ** 2 * colvar[cols]))

            add("tgt_lin", np.arange(0, LS))
            for b in range(1, 1 + len(nb)):
                add("true_lin" if (b - 1) < n_true else "spur_lin",
                    np.arange(b * LS, (b + 1) * LS))
            # quadratic columns: every retained monomial touches block 0
            for a in range(len(ii)):
                other = max(blk[ii[a]], blk[jj[a]])
                if other == 0:
                    add("tgt_quad", [nlin + a])
                else:
                    add("true_cross" if (other - 1) < n_true else "spur_cross",
                        [nlin + a])
            add("bias", [Fi.shape[1] - 1])
        tot = sum(pv.values())
        r = {k: rms(v) for k, v in classes.items()}
        r["n_col"] = {k: len(v) for k, v in classes.items()}
        # Column scales differ (a quadratic monomial of a rescaled variable is
        # smaller than its linear factor), so a bare coefficient comparison is
        # scale-dependent.  The scale-free quantity is each class's share of the
        # variance of the readout's own output, sum_c w_c^2 <F_c^2>, which is
        # what actually drives the prediction.
        r["share_of_predvar"] = {k: (v / tot if tot else float("nan"))
                                 for k, v in pv.items()}
        r["lam_used"] = 1e-8
        r["gram_eig_min_median"] = float(np.median([a for a, _ in eigs]))
        r["gram_eig_max_median"] = float(np.median([b for _, b in eigs]))
        r["lam_over_eigmax_median"] = float(np.median([1e-8 / b for _, b in eigs]))
        res[str(N)] = r
        print(f"=== N={N}  (lambda = 1e-8, the value validation selects)")
        for k in ("tgt_lin", "tgt_quad", "true_lin", "true_cross",
                  "spur_lin", "spur_cross", "bias"):
            print(f"   rms coef {k:11s} = {r[k]:.3e}   ({r['n_col'][k]:6d} cols)"
                  f"   share of output variance "
                  f"{100 * r['share_of_predvar'][k]:8.4f} %")
        print(f"   Gram spectrum: min {r['gram_eig_min_median']:.2e}"
              f"  max {r['gram_eig_max_median']:.2e}"
              f"   lambda/eigmax = {r['lam_over_eigmax_median']:.1e}")
    json.dump(res, open(f"{OUT}/gap_norm_columns.json", "w"), indent=1)
    print("wrote results/gap_norm_columns.json")


if __name__ == "__main__":
    main()
