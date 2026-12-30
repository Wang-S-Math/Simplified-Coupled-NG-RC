# -*- coding: utf-8 -*-
"""One protocol for the inference tables: for every candidate graph (ground
truth, the in-sample row-max rule at the thresholds of the old tables, and the
out-of-sample absolute threshold read off the ROC at a fixed false-positive
rate) fit on 10,000 samples, select lambda on a 4,000-sample validation block
scored over a rollout as long as the reported one, and report the median VPS
over 20 test starts under a 600-step cap.

Everything in the table therefore shares one estimator and one protocol, which
is what the old Tables XI/XII did not do (their VPS came from lambda selected on
the test block).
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
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
LAMS = [10 ** p for p in np.arange(-1, -10.01, -0.5)]   # r420: 19-point grid
N_ROLL, N_STARTS, N_VAL_ROLL = 600, 20, 600

# reuse the score matrices already computed (in-sample and out-of-sample g_ij)
SCORES = json.load(open(f"{OUT}/infer.json"))


def fpr_threshold(G, W, fpr_max=0.05):
    """Most permissive absolute threshold whose false-positive rate stays
    within fpr_max. Uses ground truth only to *calibrate the rate*, which is
    the standard ROC-based rule; the threshold itself is then applied without
    reference to the truth."""
    n = G.shape[0]
    m = ~np.eye(n, dtype=bool)
    s, lab = G[m], (W > 0.01)[m]
    neg = (~lab).sum()
    best = None
    for th in np.round(np.linspace(-0.10, 0.40, 5001), 4):
        fpr = ((s >= th) & (~lab)).sum() / max(1, neg)
        if fpr <= fpr_max and (best is None or th < best):
            best = th
    return float(best)


def counts(G, W, kind, rho):
    n = G.shape[0]
    m = ~np.eye(n, dtype=bool)
    lab = (W > 0.01)
    if kind == "rowmax":
        rm = G.max(1, keepdims=True)
        pred = (G >= rho * np.maximum(rm, 1e-12)) & m
    else:
        pred = (G >= rho) & m
    tp = int((pred & lab & m).sum())
    fp = int((pred & ~lab & m).sum())
    fn = int((~pred & lab & m).sum())
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    return dict(kind=kind, rho=rho, edges=tp + fp, tp=tp, fp=fp, fn=fn,
                f1=round(f1, 3), pred=pred)


def vps_for(Winf, Xtr, Xte, N, tag):
    """Fit on tr, choose lambda on validation rollouts of the reported length,
    report median [q1,q3] VPS over 20 test starts."""
    tr, va = Xtr[:10000], Xtr[10000:]
    cc = exp.cc_of(Winf)
    ds = exp.build_node_design(tr, cc, "scng", D, K)
    wouts, iil, jjl = [], [], []
    for i in range(N):
        F, ii, jj = ds[i]
        G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
        wouts.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii); jjl.append(jj)
    # validation: rollouts as long as the reported horizon
    nv = N_VAL_ROLL
    vv = np.arange(200, len(va) - nv + 1, 200)   # r420: unified validation-start rule
    best, bestv = None, -1.0
    for lam in LAMS:
        wo = [w[lam] for w in wouts]
        pv = exp.rollout_multi(wo, (vv - 1), va, nv, cc, iil, jjl, D, K)
        tv = np.stack([va[s:s + nv] for s in vv], axis=1)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bestv:
            bestv, best = v, lam
    wo = [w[best] for w in wouts]
    ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_STARTS).astype(int)   # r420: unified test starts
    pt = exp.rollout_multi(wo, (ts - 1), Xte, N_ROLL, cc, iil, jjl, D, K)
    truth = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)
    v = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
    med, q1, q3 = (float(np.median(v)), float(np.percentile(v, 25)),
                   float(np.percentile(v, 75)))
    print(f"  {tag:38s} lam={best:.0e} VPS={med:6.1f} [{q1:.0f},{q3:.0f}]",
          flush=True)
    return dict(lam=float(best), val=bestv, vps=med, q1=q1, q3=q3,
                zero_indegree=int(sum(1 for c in cc if len(c) == 0)))


def run(N, rowmax_rhos):
    W = np.array(SCORES[str(N)]["W"])
    G_in = np.array(SCORES[str(N)]["G_in"])
    G_out = np.array(SCORES[str(N)]["G_out"])
    Wtrue, Xtr, Xte = exp.load_repo(N)
    print(f"=== N={N}  true edges {int((Wtrue > 0.01).sum())}", flush=True)
    rows = []
    # ground truth
    r = vps_for(Wtrue, Xtr, Xte, N, "ground truth")
    rows.append(dict(rule="truth", edges=int((Wtrue > 0.01).sum()), fp=0, fn=0,
                     f1=1.0, **r))
    # in-sample row-max rule (the rule of Eq.(15) as originally applied)
    for rho in rowmax_rhos:
        c = counts(G_in, Wtrue, "rowmax", rho)
        r = vps_for(c["pred"].astype(float), Xtr, Xte, N,
                    f"in-sample rowmax rho={rho}")
        rows.append({k: v for k, v in c.items() if k != "pred"} | r)
    # out-of-sample absolute threshold at a fixed false-positive rate
    for fmax in (0.05,):
        th = fpr_threshold(G_out, Wtrue, fmax)
        c = counts(G_out, Wtrue, "abs", th)
        r = vps_for(c["pred"].astype(float), Xtr, Xte, N,
                    f"out-of-sample abs rho={th:.4f} (FPR<={fmax})")
        rows.append({k: v for k, v in c.items() if k != "pred"}
                    | r | dict(fpr_max=fmax, fpr=round(c["fp"] / max(
                        1, N * (N - 1) - int((Wtrue > 0.01).sum())), 4)))
    # out-of-sample row-max rule at the same rho, to separate the two fixes
    for rho in rowmax_rhos[:1]:
        c = counts(G_out, Wtrue, "rowmax", rho)
        r = vps_for(c["pred"].astype(float), Xtr, Xte, N,
                    f"out-of-sample rowmax rho={rho}")
        rows.append({k: v for k, v in c.items() if k != "pred"} | r)
    return rows


if __name__ == "__main__":
    res = {"protocol": dict(n_fit=10000, n_val=4000, val_roll=N_VAL_ROLL,
                           n_roll=N_ROLL, n_starts=N_STARTS, cap=N_ROLL,
                           lam_grid=[10 ** p for p in np.arange(-2, -10.01, -0.5)])}
    res["7"] = run(7, [0.10, 0.05, 0.01])
    res["10"] = run(10, [0.80, 0.10, 0.08])
    json.dump(res, open(f"{OUT}/infer_table.json", "w"), indent=1)
    print("done")
