# -*- coding: utf-8 -*-
"""E8q : the cubic family of the scope table, measured at library degree three.

The scope table (Tab. XIV of the manuscript) carried the cubic family at degree
two only, where the coupling is outside every quadratic library --- including
the complete local one --- so its retention there measures a library that cannot
represent the map.  Table VIII lists this same coupling once per library degree,
and at degree three SCNG-RC reaches 690 steps where at degree two it gives 131;
the scope question ("does the permissive covering survive?") therefore has to be
asked of the library that can actually fit the system.

Protocol, and why it is not E8k's verbatim:

  * record: the triplet family c_i = x_i (sum_k w_ik x_k)^2 - x_i^3 d_i^2
    (core nl = 6) at eps = 0.00436 --- the value printed in Table VIII and used
    by E8k --- on W0, integration seeds 0/1/2, exactly E8k's generator;
  * criterion: unchanged, and it is a *quadratic* criterion (E8k/E8i, point (i):
    Eq. (15) scores a degree-two target-conditioned one-step fit at
    lambda = 1e-4 on X[:10000] scored on X[10000:12000]).  Its AUC and coverage
    are recomputed here and must reproduce E8k seed by seed --- that is the
    cross-check that the record and the score are the same computation, since
    nothing in the scoring block depends on the library degree;
  * horizon: the same fit_score routine as E8k (penalty selected on validation
    rollouts as long as the reported horizon, VPS as mean over twenty test
    starts, threshold 0.5), with the library degree changed to three for both
    candidate sets --- the true graph and the permissive all-candidate graph.
    Degree three is the staged library of run_p3_unified / run_fam_cubic: linear
    plus degree-2 plus degree-3 monomials, target-conditioned (every retained
    monomial contains at least one target variable).

The one degree-two reference is printed per seed so the p=2 -> p=3 jump on this
exact record is visible in the log.

Usage:  python run_infer_scope_cubic_p3.py            # seeds 0 1 2
        python run_infer_scope_cubic_p3.py calib      # seed 0, timing only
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
from run_infer_scope_rep import lorenz                    # E8k's generator
from run_p3_unified import make_idx, design, rollout, solve_all
from run_infer_scope_final import true_cc, all_cc

OUT = f"{_ROOT}/results"
EPS_CUBIC = 0.00436          # Table VIII / E8k
NL_TRIPLET = 6
D, K, Q0 = 3, 3, 100
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # r420: 19-point grid
N_ROLL, N_ST = 2000, 20


def fit_score_deg(tr, va, te, cc, deg, n_roll=N_ROLL, n_st=N_ST):
    """fit_score of E8i/E8k with the library degree as an argument.

    Identical otherwise: penalty bank solved from the Gram of the training
    block, best lambda the validation rollout mean (four starts), VPS the mean
    over twenty evenly spaced test starts, ``capped'' the fraction that reach
    the rollout length.
    """
    tr_l = core.local_matrix(core.make_lagged(tr, D, K), cc, D, K)
    bank, idxs_list, nf = [], [], []
    for i in range(len(cc)):
        Ls = D * K
        idl = make_idx(tr_l[i].shape[1], Ls, deg, "scng")
        idxs_list.append(idl)
        F = design(tr_l[i], idl)
        G = F[Q0:-1].T @ F[Q0:-1]
        B = F[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
        bank.append(solve_all(G, B, LAMS))
        nf.append(F.shape[1])
        del F, G, B
    vs = np.arange(200, len(va) - n_roll + 1, 200)   # r420: unified validation-start rule
    tv = np.stack([va[s:s + n_roll] for s in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        pv = rollout([b[lam] for b in bank], (vs - 1), va, n_roll, cc, idxs_list)
        v = float(np.mean(np.nan_to_num(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0)), nan=0.0)))
        if v > bv:
            bv, best = v, lam
    ts = np.linspace(5, len(te) - n_roll - 5, n_st).astype(int)   # r420: unified test starts
    tt = np.stack([te[s:s + n_roll] for s in ts], axis=1)
    pt = rollout([b[best] for b in bank], (ts - 1), te, n_roll, cc, idxs_list)
    v = np.nan_to_num(exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0)), nan=0.0)
    return dict(vps=float(v.mean()), med=float(np.median(v)), lam=best,
                nfeat=float(np.mean(nf)), capped=float(np.mean(v >= n_roll - 1)))


def score(X, W, d=3):
    """The point-(i) criterion: degree-two one-step error reduction, lambda
    1e-4, fitted on X[:10000] and scored on X[10000:12000]."""
    N_ = W.shape[0]
    m = ~np.eye(N_, dtype=bool)
    lab = (W > 0.01) & m
    tr, va = X[:S.N_TR], X[S.N_TR:S.N_TR + S.N_VA]
    G = np.zeros((N_, N_))
    for i in range(N_):
        e0 = S.one_step_err(tr, va, i, [], S.LAM, d)
        for j in range(N_):
            if i != j:
                G[i, j] = (e0 - S.one_step_err(tr, va, i, [j], S.LAM, d)) / e0
    a = S.auc(G[m], lab[m])
    cov = float((((G > 0) & m) & lab).sum() / max(1, lab.sum()))
    return a, cov


def one(seed, p2_ref=True):
    W = S.W0
    X = lorenz(eps=EPS_CUBIC, nl=NL_TRIPLET, seed=seed)
    t0 = time.perf_counter()
    a, cov = score(X, W)
    t_score = time.perf_counter() - t0
    trn, van, ten = X[:10000], X[10000:13000], X[13000:]
    rec = dict(case="fam_cubic_p3", seed=seed, eps=EPS_CUBIC, auc=a,
               cov_at_zero=cov, nfeat_p3=None)
    t0 = time.perf_counter()
    p_t = fit_score_deg(trn, van, ten, true_cc(W), 3)
    t_true = time.perf_counter() - t0
    t0 = time.perf_counter()
    p_a = fit_score_deg(trn, van, ten, all_cc(W), 3)
    t_all = time.perf_counter() - t0
    rec.update(vps_true=p_t["vps"], vps_all=p_a["vps"], cap_true=p_t["capped"],
               cap_all=p_a["capped"], lam_true=p_t["lam"], lam_all=p_a["lam"],
               nfeat_true=p_t["nfeat"], nfeat_all=p_a["nfeat"],
               ratio=p_a["vps"] / max(1e-9, p_t["vps"]),
               t_score=round(t_score, 1), t_true=round(t_true, 1),
               t_all=round(t_all, 1))
    print(f"s{seed} AUC={a:5.3f} cov={cov:4.2f}  |  p3 VPS true={p_t['vps']:6.1f}"
          f"({p_t['capped']*100:3.0f}% capped, lam={p_t['lam']:.0e}, "
          f"{p_t['nfeat']:.0f} feat, {t_true:.0f}s)  "
          f"all={p_a['vps']:6.1f}({p_a['capped']*100:3.0f}%, "
          f"lam={p_a['lam']:.0e}, {p_a['nfeat']:.0f} feat, {t_all:.0f}s)  "
          f"ratio={rec['ratio']:.3f}", flush=True)
    if p2_ref:
        t0 = time.perf_counter()
        q_t = fit_score_deg(trn, van, ten, true_cc(W), 2)
        q_a = fit_score_deg(trn, van, ten, all_cc(W), 2)
        print(f"    [p2 reference on this record] true={q_t['vps']:6.1f} "
              f"all={q_a['vps']:6.1f} ratio={q_a['vps']/max(1e-9,q_t['vps']):.3f}"
              f"  ({time.perf_counter()-t0:.0f}s)", flush=True)
        rec.update(vps_true_p2=q_t["vps"], vps_all_p2=q_a["vps"])
    return rec


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg == "calib":
        one(0)
        sys.exit()
    rows = []
    for sd in (0, 1, 2):
        rows.append(one(sd))
        json.dump(rows, open(f"{OUT}/infer_scope_cubic_p3.json", "w"), indent=1)
    au = [r["auc"] for r in rows]
    ra = [r["ratio"] for r in rows]
    print(f"\nAUC {min(au):.2f}-{max(au):.2f}  cov "
          f"{min(r['cov_at_zero'] for r in rows):.2f}-"
          f"{max(r['cov_at_zero'] for r in rows):.2f}  ratio "
          f"{min(ra):.2f}-{max(ra):.2f}  "
          f"capped true {max(r['cap_true'] for r in rows)*100:.0f}% "
          f"all {max(r['cap_all'] for r in rows)*100:.0f}%")
