# -*- coding: utf-8 -*-
"""E8i : scope of the inference criterion --- final, protocol-aligned run.

Three defects of the first pass are fixed here:

  * horizons are computed by a penalty bank with lambda selected on a
    validation rollout --- the fitting routine that produced Table VIII and
    Table IX --- not at a fixed lambda.  On a rank-deficient design a fixed
    lambda is not a neutral choice: the paper already documents a cubic fit
    collapsing once its Gram matrix acquires a negative eigenvalue.  The
    routine is re-implemented here only so that the node dimension (d = 2 for
    Kuramoto) and the rollout length (3 000 for the R"osslner rows, the cap of
    Table IX) can be passed in; run_alpha.fit_score hard-codes both.
  * the R"osslner rows are rolled out to the cap of Table IX, since at the
    600-step cap of Table VIII both of its horizons sit on the cap and the
    comparison there is unmeasured;
  * the Kuramoto record is long enough to hold a test block.

The organising variable is r, the phase-coherence order parameter (Hilbert
phase of x_i, the diagnostic of Table XI and of Fig. Ftopo(c)).  Part A varies
r while holding the coupling *law* fixed --- the diffusive coupling alone at
increasing strength, which is the only way to move r without also changing the
family --- so that a fall in AUC in part A cannot be attributed to the form of
the coupling.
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
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scngrc import core, exp
import run_infer_scope as S

OUT = f"{_ROOT}/results"
D, K, Q0 = 3, 3, 100
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # r420: 19-point grid
N_ST = 20


def fit_score(tr, va, te, cc, mask="scng", d=3, n_roll=600, n_st=N_ST):
    """run_alpha.fit_score with the node dimension and rollout length as args."""
    ds = exp.build_node_design(tr, cc, mask, d, K)
    bank, iil, jjl, nf = [], [], [], []
    for i in range(len(cc)):
        F, ii, jj = ds[i]
        G = F[Q0:-1].T @ F[Q0:-1]
        B = F[Q0:-1].T @ tr[Q0 + 1:, i * d:(i + 1) * d]
        bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii); jjl.append(jj); nf.append(F.shape[1])
        del F, G, B
    vs = np.arange(200, len(va) - n_roll + 1, 200)   # r420: unified validation-start rule
    tv = np.stack([va[s:s + n_roll] for s in vs], axis=1)
    best, bv = None, -1.0
    for l in LAMS:
        pv = exp.rollout_multi([b[l] for b in bank], (vs - 1), va, n_roll, cc,
                               iil, jjl, d, K, masks=[mask] * len(cc))
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, l
    ts = np.linspace(5, len(te) - n_roll - 5, n_st).astype(int)   # r420: unified test starts
    tt = np.stack([te[s:s + n_roll] for s in ts], axis=1)
    pt = exp.rollout_multi([b[best] for b in bank], (ts - 1), te, n_roll, cc,
                           iil, jjl, d, K, masks=[mask] * len(cc))
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))
    return dict(vps=float(v.mean()), med=float(np.median(v)), lam=best,
                nfeat=float(np.mean(nf)),
                capped=float(np.mean(v >= n_roll - 1)))


def order_param(X, d=3):
    from scipy.signal import hilbert
    x = X[:, 0::d]
    ph = np.angle(hilbert(x - x.mean(0), axis=0))
    return float(np.abs(np.exp(1j * ph).mean(axis=1)).mean())


def true_cc(W):
    return [list(np.nonzero(W[i] > 0.01)[0]) for i in range(W.shape[0])]


def all_cc(W):
    return [[j for j in range(W.shape[0]) if j != i] for i in range(W.shape[0])]


def row(tag, W, X, d, axis, n_roll, extra=None, phase_r=None):
    t0 = time.perf_counter()
    N_ = W.shape[0]
    m = ~np.eye(N_, dtype=bool)
    lab = (W > 0.01) & m
    # the scoring block of E8/E8b; the fitting block below is sized to the
    # rollout so that a 3 000-step validation exists on the R"osslner rows
    tr, va = X[:S.N_TR], X[S.N_TR:S.N_TR + S.N_VA]

    G = np.zeros((N_, N_))
    for i in range(N_):
        e0 = S.one_step_err(tr, va, i, [], S.LAM, d)
        for j in range(N_):
            if i != j:
                G[i, j] = (e0 - S.one_step_err(tr, va, i, [j], S.LAM, d)) / e0
    np.save(f"{OUT}/scopeI_G_{tag}.npy", G)
    a = S.auc(G[m], (W > 0.01)[m]) if np.isfinite(G[m]).all() else float("nan")
    r = phase_r if phase_r is not None else order_param(X, d)

    pred = (G > 0) & m
    cov = float((pred & lab).sum() / max(1, lab.sum()))
    cov_cc = [list(np.nonzero(pred[i])[0]) for i in range(N_)]
    # zero-in-degree rows would make a node unrepresentable; give it its own
    # history only, which is what an empty predicted row means in practice
    cov_cc = [c if c else [] for c in cov_cc]

    va_end = min(len(X) - n_roll - 2000, 10000 + max(3000, n_roll + 1000))
    trn, van, ten = X[:10000], X[10000:va_end], X[va_end:]
    p_true = fit_score(trn, van, ten, true_cc(W), d=d, n_roll=n_roll)
    p_all = fit_score(trn, van, ten, all_cc(W), d=d, n_roll=n_roll)
    p_cov = fit_score(trn, van, ten, cov_cc, d=d, n_roll=n_roll)

    rec = dict(case=tag, axis=axis, d=d, r=r, auc=a, coverage_at_zero=cov,
               vps_true=p_true["vps"], vps_all=p_all["vps"],
               vps_cov=p_cov["vps"], cap_true=p_true["capped"],
               cap_all=p_all["capped"], nfeat_true=p_true["nfeat"],
               nfeat_all=p_all["nfeat"], cap=n_roll,
               wall=round(time.perf_counter() - t0, 1), **(extra or {}))
    print(f"{tag:22s} r={r:5.2f} AUC={a:6.3f} cov@g>0={cov:4.2f}  "
          f"VPS true={p_true['vps']:7.1f}({p_true['capped']*100:3.0f}%cap) "
          f"all={p_all['vps']:7.1f}({p_all['capped']*100:3.0f}%cap) "
          f"cov={p_cov['vps']:7.1f}  "
          f"ratio={p_all['vps']/max(1e-9,p_true['vps']):4.2f} ({rec['wall']}s)",
          flush=True)
    return rec


if __name__ == "__main__":
    rows = []

    print("--- A. one coupling law, increasing coherence (form held fixed) ---",
          flush=True)
    Xbase = exp.load_repo(7)[1]              # the record Sec. IV.F is computed on
    rows.append(row("baseline_repo", S.W0, Xbase, 3, "strength", 600,
                    extra=dict(kind="lorenz", eps=0.30, source="repository")))
    for eps in (0.30, 0.50, 0.70, 0.90, 1.115):
        _, X = S.lorenz(eps=eps)
        rows.append(row(f"diffuse_eps{eps}", S.W0, X, 3, "strength", 600,
                        extra=dict(kind="lorenz", eps=eps)))

    print("--- B. second oscillator (cap 3000 as in Table IX) ---", flush=True)
    for eps in (0.02, 0.05):
        rows.append(row(f"rossler_eps{eps}", S.W0, S.rossler(eps, nsteps=68000), 3,
                        "oscillator", 3000,
                        extra=dict(kind="rossler", eps=eps)))

    print("--- C. coupling families of Table VIII (matched strength 0.2) ---",
          flush=True)
    for name, nl in (("diffusive", 0), ("quad_diffusive", 1),
                     ("multiplicative", 4), ("cubic", 6), ("saturating_tanh", 7)):
        eps, X = S.lorenz(matched=0.2, nl=nl)
        rows.append(row(f"fam_{name}", S.W0, X, 3, "coupling", 600,
                        extra=dict(kind="lorenz", family=name, eps=eps)))

    print("--- D. Kuramoto, (sin,cos) coordinates, d = 2 ---", flush=True)
    Ek, rk = S.kuramoto(n_store=17000)
    rows.append(row("kuramoto", S.W0, Ek, 2, "oscillator", 600,
                    extra=dict(kind="kuramoto", eps=S.KURO_EPS), phase_r=rk))

    json.dump(rows, open(f"{OUT}/infer_scope_final.json", "w"), indent=1)
    print("done")
