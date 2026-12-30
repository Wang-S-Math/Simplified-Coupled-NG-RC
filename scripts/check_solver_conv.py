# -*- coding: utf-8 -*-
"""Convergence check of the sparse solvers at the validation-selected penalties.

Reads the selected penalties of ``run_solver_compare.py`` from
``results/solver_compare_n7_scng.json`` (LASSO, elastic net alpha = 1 and 10),
reproduces the warm-started FISTA path up to each selected grid point on all
seven nodes, and solves the same objective independently by exact cyclic
coordinate descent (with the elastic-net quadratic term).  For each setting it
reports the maximum relative objective gap, the largest coefficient difference,
the validation one-step error and the closed-loop VPS of both solutions.

Writes results/solver_conv_selected.json.
"""
from __future__ import annotations

# --- repository layout -------------------------------------------------------
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import exp
import run_solver_compare as R

CD_MAX_IT = 20000
CD_TOL = 1e-12


def main():
    N = 7
    ref = json.load(open(os.path.join(_ROOT, "results",
                                      "solver_compare_n7_scng.json")))
    lam_max = float(ref["lam_max"])
    settings = []
    for key, alpha in (("lasso", 0.0), ("eln1", 1.0), ("eln10", 10.0)):
        g = float(ref[key]["g"])
        j = int(round(-2.0 * np.log10(g / lam_max)))
        lam = lam_max * 10.0 ** R.LASSO_EXP[j]
        assert abs(lam - g) <= 1e-12 * abs(g), (key, j, lam, g)
        settings.append((key, j, alpha))

    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    tr, va = Xtr[:R.N_TR], Xtr[R.N_TR:]
    ds = exp.build_node_design(tr, cc, "scng", R.D, R.K)
    Ys = [tr[R.Q0 + 1:, i * R.D:(i + 1) * R.D] for i in range(N)]
    iil = [ds[i][1] for i in range(N)]
    jjl = [ds[i][2] for i in range(N)]

    vs = np.arange(200, len(va) - 400, 200)
    ts = np.linspace(5, len(Xte) - R.N_ROLL - 5, R.N_ST).astype(int)
    tv = np.stack([va[s:s + R.N_ROLL] for s in vs], axis=1)
    tt = np.stack([Xte[s:s + R.N_ROLL] for s in ts], axis=1)
    dv = exp.build_node_design(va, cc, "scng", R.D, R.K)
    Yv = [va[R.Q0 + 1:, i * R.D:(i + 1) * R.D] for i in range(N)]
    Fv = [dv[i][0][R.Q0:-1] for i in range(N)]

    mu, sd, Z, steps, pens = [], [], [], [], []
    for i in range(N):
        F = ds[i][0][R.Q0:-1]
        m_, s_ = R.standardise(F)
        Zs = (F - m_) / s_
        Zi = Zs.T @ Zs
        mu.append(m_)
        sd.append(s_)
        Z.append((Zi, Zs.T @ Ys[i], F.shape[0]))
        Lip = np.linalg.eigvalsh(Zi)[-1] / F.shape[0]
        steps.append(1.0 / (Lip * 1.02))
        pen = np.ones(F.shape[1], bool)
        pen[-1] = False
        pens.append(pen)
    grid_l = [lam_max * 10.0 ** e for e in R.LASSO_EXP]

    def onestep(bk):
        e = 0.0
        for i in range(N):
            e += float(np.sqrt(np.mean((((Fv[i] @ bk[i].T) - Yv[i])
                                        / Yv[i].std(0)) ** 2)))
        return e / N

    def rollout_vps(bk, starts, hist, targets):
        r = exp.rollout_multi(bk, starts - 1, hist, R.N_ROLL, cc, iil, jjl,
                              R.D, R.K, masks=["scng"] * N)
        v = exp.vps_multi(r, targets, 0.5, scale=np.std(tr, axis=0))
        return float(np.mean(v)), float(np.median(v))

    out = {"lam_max": lam_max, "settings": {}}
    for key, jsel, alpha in settings:
        t0 = time.time()
        Wprev = [None] * N
        Wfista = None
        for j in range(jsel + 1):
            lam = grid_l[j]
            Wfista = []
            for i in range(N):
                Wstd = R.lasso_fista(Z[i][0], Z[i][1], lam, Z[i][2], pens[i],
                                     steps[i], Wprev[i], alpha=alpha)
                Wprev[i] = Wstd
                Wfista.append(Wstd)
        lam = grid_l[jsel]
        bank_f = [R.to_raw(Wfista[i], mu[i], sd[i]) for i in range(N)]

        gap, wdiff = [], []
        bank_c = []
        for i in range(N):
            Wc = np.empty_like(Wfista[i])
            for ci in range(Wfista[i].shape[1]):
                b = R.coord_descent_exact(
                    Z[i][0], Z[i][1][:, ci], lam, Z[i][2], pens[i],
                    alpha=alpha, max_it=CD_MAX_IT, tol=CD_TOL,
                    b0=Wfista[i][:, ci])
                Wc[:, ci] = b
            of = R.lasso_obj(Z[i][0], Z[i][1], Wfista[i], lam, Z[i][2],
                             pens[i], alpha)
            oc = R.lasso_obj(Z[i][0], Z[i][1], Wc, lam, Z[i][2], pens[i],
                             alpha)
            gap.append(abs(of - oc) / max(abs(oc), 1e-30))
            wdiff.append(float(np.abs(Wfista[i] - Wc).max()))
            bank_c.append(R.to_raw(Wc, mu[i], sd[i]))

        vf, medf = rollout_vps(bank_f, ts, Xte, tt)
        vc, medc = rollout_vps(bank_c, ts, Xte, tt)
        rec = {
            "j": jsel,
            "lam_ratio": float(10.0 ** R.LASSO_EXP[jsel]),
            "lam": float(lam),
            "alpha": alpha,
            "fista_vs_cd_max_rel_obj_gap": float(max(gap)),
            "fista_vs_cd_max_abs_coeff_diff": float(max(wdiff)),
            "fista_val_onestep": onestep(bank_f),
            "cd_val_onestep": onestep(bank_c),
            "fista_test_mean_vps": vf,
            "cd_test_mean_vps": vc,
            "fista_test_median_vps": medf,
            "cd_test_median_vps": medc,
            "secs": float(time.time() - t0),
        }
        out["settings"][key] = rec
        print("%s j=%d lam=%.3e gap=%.3e wdiff=%.3e" %
              (key, jsel, lam, rec["fista_vs_cd_max_rel_obj_gap"],
               rec["fista_vs_cd_max_abs_coeff_diff"]), flush=True)
        print("  val E1 F=%.5e C=%.5e | test mean VPS F=%.2f C=%.2f | "
              "median F=%.1f C=%.1f | %.1fs" %
              (rec["fista_val_onestep"], rec["cd_val_onestep"], vf, vc,
               medf, medc, rec["secs"]), flush=True)

    p = os.path.join(_ROOT, "results", "solver_conv_selected.json")
    json.dump(out, open(p, "w"), indent=1)
    print("wrote", p, flush=True)


if __name__ == "__main__":
    main()
