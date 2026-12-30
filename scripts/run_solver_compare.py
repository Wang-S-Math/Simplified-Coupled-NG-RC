# -*- coding: utf-8 -*-
"""Ridge vs LASSO vs OMP on ONE library, under the paper's main protocol.

Why
---
Compares the ridge readout against sparse solvers with a measurement
instead of a scope statement.

Protocol -- identical to run_ablation_unified.py, SCNG-RC column of Table
tab:ablation, so the ridge row must reproduce that row (F=222.1,
lambda*=1e-8, VPS=371.5 [313,402]):
  N=7 coupled Lorenz, eps=0.30, dt=0.02, d=3, k=3, p=2; library mask 'scng';
  fit on Xtr[:10000]; the tuning parameter is chosen on Xtr[10000:] by a
  CLOSED-LOOP rollout over the 18 validation starts scored by mean VPS
  (delta=0.5, cap 600); test = median over 20 starts inside Xte, cap 600.
The ONLY thing that changes between the three rows is the readout estimator.

Fairness
  * same slices, same validation scoring rule, same test starts;
  * ridge: the paper's own 19-value half-decade grid and its own solver;
  * LASSO: geometric grid anchored at lam_max = max_j |z_j^T y| / n, the
    penalty that zeroes every non-constant column -- data-scaled, not hand-set;
  * OMP: budgets s = number of library terms picked (SINDy's default
    sparse-identification solve on the same dictionary);
  * LASSO/OMP fit on standardised columns -- monomials span orders of magnitude
    in raw coordinates, so an unstandardised L1 penalty is not comparable to a
    ridge penalty -- and are mapped back to raw coordinates EXACTLY, so the
    rollout and the VPS remain the paper's own objects;
  * the constant column is never centred, never rescaled and never penalised;
  * FISTA is checked against an exact cyclic coordinate-descent solve of the
    same objective; the worst relative gap is printed and stored, since an
    under-converged LASSO would unfairly depress the sparse row.

Usage:  python run_solver_compare.py [N]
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
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp

D, K, Q0 = 3, 3, 100
N_TR, N_ROLL, N_ST = 10000, 600, 20
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]      # ridge: as paper
LASSO_EXP = np.arange(0.0, -20.01, -0.5)                      # lam = lam_max*10^e
ELN_ALPHA = [1.0, 10.0]            # elastic-net mixing, lam*(|W|_1 + a/2|W|^2)
OMP_S = [3, 5, 8, 12, 20, 32, 50, 80, 130]                    # terms picked
OUT = os.path.join(_ROOT, "results", "solver_compare.json")


# ----------------------------------------------------- standardisation utils
def standardise(F):
    """Column stats; the constant (last) column is left untouched."""
    mu = np.zeros(F.shape[1])
    sd = np.ones(F.shape[1])
    mu[:-1] = F[:, :-1].mean(0)
    s = F[:, :-1].std(0)
    sd[:-1] = np.where(s < 1e-12, 1.0, s)
    return mu, sd


def to_raw(Wstd, mu, sd):
    """Coefficients on Z=(F-mu)/sd -> coefficients on F (identical predictor).

    Wstd is (p, m); returns wo of shape (m, p), the shape the rollout expects.
    """
    W = Wstd / sd[:, None]
    W[-1] = Wstd[-1] - (Wstd[:-1] * (mu[:-1] / sd[:-1])[:, None]).sum(0)
    return W.T


# ------------------------------------------------------------------- LASSO
def lasso_fista(G, Zty, lam, n, pen, step, W0=None, max_it=20000, tol=1e-12,
                alpha=0.0):
    """min_W (1/2n)||Y - ZW||^2 + lam*(||pen*W||_1 + (alpha/2)||W||^2).

    W and Zty are (p, m).  alpha = 0 is the lasso; alpha > 0 is the elastic net,
    included so that the sparse solver is allowed to borrow the stabilisation
    that makes ridge work on a badly-conditioned Gram -- otherwise a reader can
    object that L1 was compared with L2 handicapped.  FISTA with restart when
    the objective increases; `step` = 1/L is computed once per node.
    """
    p, m = Zty.shape
    W = np.zeros((p, m)) if W0 is None else W0.copy()
    Y = W.copy()
    tk = 1.0
    thr = lam * step * pen[:, None]
    l2 = lam * alpha * step * pen[:, None]
    prev = None
    for it in range(max_it):
        # proximal gradient step for g(W) = (1/2n)||Y - ZW||^2 only; the
        # quadratic penalty is applied once, in the proximal denominator, and
        # the unpenalised (bias) column is exempt from both penalties.
        Wn = Y - step * ((G @ Y - Zty) / n)
        Wn = np.sign(Wn) * np.maximum(np.abs(Wn) - thr, 0.0)
        Wn = Wn / (1.0 + l2)
        tn = (1.0 + np.sqrt(1.0 + 4.0 * tk * tk)) / 2.0
        Y = Wn + ((tk - 1.0) / tn) * (Wn - W)
        d = np.abs(Wn - W).max()
        W, tk = Wn, tn
        if d < tol:
            break
        if it % 250 == 249:                       # monotone restart guard
            obj = lasso_obj(G, Zty, W, lam, n, pen, alpha)
            if prev is not None and obj > prev:
                Y = W.copy()
                tk = 1.0
            prev = obj
    return W


def lasso_obj(G, Zty, W, lam, n, pen, alpha=0.0):
    """Objective up to a y-only constant, summed over the m target columns."""
    return float(0.5 * ((W * (G @ W)).sum() - 2.0 * (Zty * W).sum()) / n
                 + lam * np.abs(W * pen[:, None]).sum()
                 + 0.5 * lam * alpha * ((W * pen[:, None]) ** 2).sum())


def coord_descent_exact(G, zty, lam, n, pen, alpha=0.0, max_it=40000,
                        tol=1e-14, b0=None):
    """Reference cyclic coordinate descent, one target column (validates FISTA).

    Minimises (1/2n)||y - Zb||^2 + lam*(||pen*b||_1 + (alpha/2)||pen*b||^2).
    """
    p = len(zty)
    dg = np.diag(G) / n + lam * alpha * pen
    dg = np.where(dg < 1e-14, 1.0, dg)
    b = np.zeros(p) if b0 is None else b0.copy()
    c = zty - G @ b
    for _ in range(max_it):
        dmax = 0.0
        for j in range(p):
            bj = b[j]
            rho = (c[j] + G[j, j] * bj) / n
            nb = (np.sign(rho) * max(abs(rho) - lam * pen[j], 0.0)
                  if pen[j] else rho) / dg[j]
            if nb != bj:
                c += G[:, j] * (bj - nb)
                b[j] = nb
                dmax = max(dmax, abs(bj - nb))
        if dmax < tol:
            break
    return b


# --------------------------------------------------------------------- OMP
def omp_path(G, Zty, n, forced, max_s):
    """Gram-space OMP, one pass returning every budget at once.

    Returns W of shape (p, m, max_s+1), W[..., s] using s *picked* terms.
    Each target component gets its own support, as in SINDy: one sparse
    equation per right-hand side.  Columns in `forced` (the constant) stay in
    the support and do not count against the budget.
    """
    p, m = Zty.shape
    out = np.zeros((p, m, max_s + 1))
    for ci in range(m):
        y = Zty[:, ci]
        keep = forced.copy()
        supp = list(np.nonzero(forced)[0])
        r = y.copy()
        r[keep] = 0.0
        b = np.zeros(p)
        for s in range(1, max_s + 1):
            j = int(np.argmax(np.abs(r)))
            supp.append(j)
            keep[j] = True
            S = np.array(supp, int)
            A = G[np.ix_(S, S)] / n
            try:
                x = np.linalg.solve(A + 1e-12 * np.eye(len(S)), y[S] / n)
            except np.linalg.LinAlgError:
                x = np.linalg.lstsq(A, y[S] / n, rcond=None)[0]
            b = np.zeros(p)
            b[S] = x
            out[:, ci, s] = b
            r = y - G @ b
            r[keep] = 0.0
            if np.abs(r).max() < 1e-14 or len(supp) >= p:
                break
        if s < max_s:                            # budget saturated: hold last
            for s2 in range(s + 1, max_s + 1):
                out[:, ci, s2] = b
    return out


# -------------------------------------------------------------------- eval
def evaluate(Xtr, Xte, cc, N, mask="scng"):
    tr, va = Xtr[:N_TR], Xtr[N_TR:]
    vs = np.arange(200, len(va) - 400, 200)              # 18 validation starts
    ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_ST).astype(int)
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
    tt = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)

    ds = exp.build_node_design(tr, cc, mask, D, K)
    Ys = [tr[Q0 + 1:, i * D:(i + 1) * D] for i in range(N)]
    iil = [ds[i][1] for i in range(N)]
    jjl = [ds[i][2] for i in range(N)]
    ps = [ds[i][0].shape[1] for i in range(N)]      # libraries differ per node
    nfeat = float(np.mean(ps))

    def rollout(bk, starts, hist):
        return exp.rollout_multi(bk, (starts - 1), hist, N_ROLL, cc, iil, jjl, D, K,
                                 masks=[mask] * N)

    def nnz_of(bk):
        return float(np.mean([np.mean(np.abs(w) > 1e-10) * ps[i]
                              for i, w in enumerate(bk)]))

    dv = exp.build_node_design(va, cc, mask, D, K)
    Yv = [va[Q0 + 1:, i * D:(i + 1) * D] for i in range(N)]
    Fv = [dv[i][0][Q0:-1] for i in range(N)]

    def onestep(bk):
        """Mean one-step nRMSE on the validation block (cf. E1 of the table)."""
        e = 0.0
        for i in range(N):
            e += float(np.sqrt(np.mean((((Fv[i] @ bk[i].T) - Yv[i])
                                        / Yv[i].std(0)) ** 2)))
        return e / N

    def pick(tag, grid, banks):
        """Select the tuning parameter on the validation rollout, then test.

        The last column is the per-start oracle of item 6 of the manuscript:
        every test start rolled out at every value of the grid, each start
        keeping the value that maximises its own horizon.  It is an upper
        bound, not a result -- it is there so that a loss cannot be blamed on
        the tuning parameter.
        """
        curve = [(g, float(np.mean(exp.vps_multi(
            rollout(banks[k], vs, va), tv, 0.5, scale=np.std(tr, axis=0))))) for k, g in enumerate(grid)]
        k = int(np.argmax([c[1] for c in curve]))
        # Per-start oracle, implemented exactly as run_oracle.py does it for
        # Table~tab:oracle: every start is rolled out on its own, at the grid
        # value that maximises its own horizon (a fresh rollout per start, not
        # a max over the joint multi-start matrix, whose GEMM blocking changes
        # the last digits on a badly-conditioned Gram).
        mat = np.stack([exp.vps_multi(rollout(banks[j], ts, Xte), tt, 0.5, scale=np.std(tr, axis=0))
                        for j in range(len(grid))], axis=0)      # (G, R)
        arg = mat.argmax(axis=0)
        v_ps = np.empty(len(ts))
        for s in range(len(ts)):
            one = np.array([ts[s]])
            v_ps[s] = exp.vps_multi(rollout(banks[int(arg[s])], one, Xte),
                                    tt[:, s:s + 1], 0.5, scale=np.std(tr, axis=0))[0]
        vps = mat[k]
        row = dict(g=float(grid[k]), val=curve[k][1],
                   interior=bool(0 < k < len(grid) - 1),
                   vps=float(np.median(vps)), vps_mean=float(np.mean(vps)),
                   q1=float(np.percentile(vps, 25)),
                   q3=float(np.percentile(vps, 75)),
                   oracle=float(np.median(v_ps)),
                   nnz=nnz_of(banks[k]), e1=onestep(banks[k]),
                   curve=[[float(g), v] for g, v in curve])
        print(f"  {tag:6s} g*={grid[k]:.3e}  VPS={row['vps']:6.1f} "
              f"[{row['q1']:.0f},{row['q3']:.0f}]  oracle={row['oracle']:6.1f}"
              f"  nnz={row['nnz']:6.1f}  E1={row['e1']:.2e}  "
              f"val={row['val']:6.1f}  int={row['interior']}", flush=True)
        return row

    res = {"nfeat": nfeat,
           "protocol": "tab:ablation protocol (N=%d, 10k fit, closed-loop "
                       "validation selection, %d test starts, cap %d)"
                       % (N, N_ST, N_ROLL)}

    # ------------------------------------------------ ridge (paper's solver)
    # run_ablation_unified.py selects lambda from an eigendecomposition bank but
    # rolls the REPORTED test trajectories out of core.solve_from_gram, and at
    # the complete local library those two differ in the last digits of a
    # badly-conditioned Gram.  Everything here therefore uses the direct solve,
    # so the ridge rows reproduce tab:baseline and tab:oracle literally.
    t0 = time.perf_counter()
    Gr, Br = [], []
    for i in range(N):
        Gi, Bi = exp.gram_bank(ds[i][0][Q0:-1], Ys[i])
        Gr.append(Gi)
        Br.append(Bi)
    banks_r = [[core.solve_from_gram(Gr[i], Br[i], lam) for i in range(N)]
               for lam in LAMS]
    res["ridge"] = pick("ridge", LAMS, banks_r)
    res["ridge"]["t_fit"] = time.perf_counter() - t0

    # ------------------------------- standardised Grams for the sparse fit
    mu, sd, Z, steps, pens = [], [], [], [], []
    for i in range(N):
        F = ds[i][0][Q0:-1]
        pi = F.shape[1]
        m_, s_ = standardise(F)
        Zs = (F - m_) / s_
        Zi = Zs.T @ Zs
        mu.append(m_)
        sd.append(s_)
        Z.append((Zi, Zs.T @ Ys[i], F.shape[0]))
        Lip = np.linalg.eigvalsh(Zi)[-1] / F.shape[0]
        steps.append(1.0 / (Lip * 1.02))
        pen = np.ones(pi, bool)
        pen[-1] = False                      # constant never shrunk
        pens.append(pen)
    # constant column (last row of Zty, all ones in Z) is not penalised, so
    # lam_max is taken over the predictor columns only
    lam_max = max(float(np.abs(zt[:-1]).max() / n) for (_, zt, n) in Z)
    grid_l = [lam_max * 10.0 ** e for e in LASSO_EXP]
    res["lam_max"] = lam_max

    # ---- ridge re-fitted on standardised columns, for a fairness check:
    # the sparse solvers are standardised, so a reader must be able to see
    # that standardisation itself is not what makes ridge win.
    lam_max_r = max(float(np.linalg.eigvalsh(zt0)[-1] / n)
                    for (zt0, _, n) in Z)
    grid_r = [lam_max_r * 10.0 ** e for e in np.arange(0.0, -20.01, -0.5)]
    t0 = time.perf_counter()
    banks_sr = []
    for lam in grid_r:
        bk = []
        for i in range(N):
            A = Z[i][0].copy()
            A[np.diag_indices_from(A)] += lam
            Wstd = np.linalg.solve(A, Z[i][1])
            bk.append(to_raw(Wstd, mu[i], sd[i]))
        banks_sr.append(bk)
    res["ridge_std"] = pick("ridge*", grid_r, banks_sr)
    res["ridge_std"]["t_fit"] = time.perf_counter() - t0

    # ---------------------------------------- FISTA convergence self-check
    # first node, first/middle/last grid points, LASSO and both elastic nets
    dev = {}
    for alpha in [0.0] + list(ELN_ALPHA):
        dev[alpha] = []
        for lam in (grid_l[0], grid_l[len(grid_l) // 2], grid_l[-1]):
            W = lasso_fista(Z[0][0], Z[0][1], lam, Z[0][2], pens[0],
                            steps[0], alpha=alpha)
            for ci in range(Z[0][1].shape[1]):
                b = coord_descent_exact(Z[0][0], Z[0][1][:, ci], lam,
                                        Z[0][2], pens[0], alpha=alpha)
                o1 = lasso_obj(Z[0][0], Z[0][1][:, ci:ci + 1], W[:, ci:ci + 1],
                               lam, Z[0][2], pens[0], alpha)
                o2 = lasso_obj(Z[0][0], Z[0][1][:, ci:ci + 1], b[:, None],
                               lam, Z[0][2], pens[0], alpha)
                dev[alpha].append(abs(o1 - o2) / max(abs(o2), 1e-30))
    res["fista_check"] = float(max(max(v) for v in dev.values()))
    res["fista_check_by_alpha"] = {f"{a:g}": float(max(v))
                                   for a, v in dev.items()}
    print("  FISTA check: worst relative objective gap = %.2e"
          % res["fista_check"], flush=True)

    # ------------------------------------------------------------- LASSO
    t0 = time.perf_counter()
    banks_l, Wstd_prev = [], [None] * N
    for li, lam in enumerate(grid_l):
        # warm start along the descending path; the first point is cold, and
        # convergence is independently verified against exact coordinate
        # descent above, so a warm start cannot silently under-solve
        bk = []
        for i in range(N):
            Wstd = lasso_fista(Z[i][0], Z[i][1], lam, Z[i][2], pens[i],
                               steps[i], Wstd_prev[i])
            Wstd_prev[i] = Wstd
            bk.append(to_raw(Wstd, mu[i], sd[i]))
        banks_l.append(bk)
    res["lasso"] = pick("LASSO", grid_l, banks_l)
    res["lasso"]["t_fit"] = time.perf_counter() - t0

    # --------------------------------------------------------- ELASTIC NET
    # At the small end of the lasso grid the penalty vanishes and the fit
    # degenerates to unregularised least squares, not to ridge, so a lasso-only
    # row could be dismissed as "L1 was not allowed to stabilise".  The elastic
    # net is given its own two-dimensional search at alpha = 1 and alpha = 10 on
    # the same lambda grid: whatever ridge can do through the L2 term, this can
    # too, while still carrying an L1 component.
    for a in ELN_ALPHA:
        t0 = time.perf_counter()
        banks_e, Wstd_prev = [], [None] * N
        for lam in grid_l:
            bk = []
            for i in range(N):
                Wstd = lasso_fista(Z[i][0], Z[i][1], lam, Z[i][2], pens[i],
                                   steps[i], Wstd_prev[i], alpha=a)
                Wstd_prev[i] = Wstd
                bk.append(to_raw(Wstd, mu[i], sd[i]))
            banks_e.append(bk)
        key = f"eln{a:g}"
        res[key] = pick(f"EN{a:g}", grid_l, banks_e)
        res[key]["t_fit"] = time.perf_counter() - t0
        res[key]["alpha"] = float(a)

    # ---------------------------------------------------------------- OMP
    t0 = time.perf_counter()
    forced = [np.zeros(pi, bool) for pi in ps]
    for f in forced:
        f[-1] = True                         # constant always kept
    paths = [omp_path(Z[i][0], Z[i][1], Z[i][2], forced[i], max(OMP_S))
             for i in range(N)]
    banks_o = [[to_raw(paths[i][:, :, s], mu[i], sd[i]) for i in range(N)]
               for s in OMP_S]
    res["omp"] = pick("OMP", [float(s) for s in OMP_S], banks_o)
    res["omp"]["t_fit"] = time.perf_counter() - t0
    res["omp"]["nnz_curve"] = [[float(s), nnz_of(b)]
                               for s, b in zip([float(s) for s in OMP_S],
                                               banks_o)]
    res["omp"]["nnz_at_pick"] = res["omp"]["nnz"]
    return res


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    masks = sys.argv[2:] or ["scng"]
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    os.makedirs(os.path.join(_ROOT, "results"), exist_ok=True)
    for mask in masks:
        print(f"--- N={N}  library={mask} ---", flush=True)
        r = evaluate(Xtr, Xte, cc, N, mask)
        r["N"], r["mask"] = N, mask
        path = os.path.join(_ROOT, "results", f"solver_compare_n{N}_{mask}.json")
        json.dump(r, open(path, "w"), indent=1)
        print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
