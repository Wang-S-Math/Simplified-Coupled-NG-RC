# -*- coding: utf-8 -*-
"""E8 : network inference with an out-of-sample predictive-dependency score.

Differences w.r.t. Eq.(15) of the manuscript:
  * g_ij is a *validation* error reduction (fit on train, evaluate on validation);
  * an absolute threshold replaces the row-max normalisation, so a node with no
    in-neighbour can come out empty;
  * ROC/AUC over all N(N-1) ordered pairs instead of a single operating point;
  * the screening cost (N(N-1) ridge fits) is measured.
Also: in-sample vs out-of-sample scores, edge-perturbation VPS statistics.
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
from scngrc import core, exp, pipe

OUT = os.path.join(_ROOT, "results")
os.makedirs(OUT, exist_ok=True)
D, K, Q0 = 3, 3, 100
LAMS = [10 ** p for p in np.arange(-2, -9.01, -0.5)]


def build_V(X, i, neigh, d=3, k=3):
    cols = [np.roll(X[:, i * d:(i + 1) * d], s, axis=0) for s in range(k)]
    for j in neigh:
        cols += [np.roll(X[:, j * d:(j + 1) * d], s, axis=0) for s in range(k)]
    return np.concatenate(cols, axis=1)


def one_step_err(tr, va, i, neigh, lam):
    Vtr, Vva = build_V(tr, i, neigh), build_V(va, i, neigh)
    ii, jj = core.index_pairs(len(neigh), D, K, "scng")
    m = len(neigh)
    Ftr = core.design(Vtr, "scng", D, K, m)
    Fva = core.design(Vva, "scng", D, K, m)
    ytr = tr[Q0 + 1:, i * D:(i + 1) * D]
    yva = va[Q0 + 1:, i * D:(i + 1) * D]
    G, B = exp.gram_bank(Ftr[Q0:-1], ytr)
    w = core.solve_from_gram(G, B, lam)
    pr = Fva[Q0:-1] @ w.T
    tgt = yva
    sd = tgt.std(0)
    return float(np.mean(((pr - tgt) / sd) ** 2)), float(np.mean(((Ftr[Q0:-1] @ w.T - ytr) / ytr.std(0)) ** 2))


def auc(scores, labels):
    labels = np.asarray(labels, bool)
    s = np.asarray(scores, float)
    pos, neg = s[labels], s[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float((np.sum(pos[:, None] > neg[None, :]) +
                  0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


def infer(N, lam=1e-4, n_tr=10000, n_va=3000, seed=0):
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    tr, va = Xtr[:n_tr], Xtr[n_tr:n_tr + n_va]
    G_out = np.zeros((N, N))
    G_in = np.zeros((N, N))
    t0 = time.perf_counter()
    base = {}
    for i in range(N):
        e0o, e0i = one_step_err(tr, va, i, [], lam)
        base[i] = (e0o, e0i)
        for j in range(N):
            if j == i:
                continue
            e1o, e1i = one_step_err(tr, va, i, [j], lam)
            G_out[i, j] = (e0o - e1o) / e0o
            G_in[i, j] = (e0i - e1i) / e0i
    cost = time.perf_counter() - t0
    lab = (W > 0.01)
    mask = ~np.eye(N, dtype=bool)
    A_out, A_in = auc(G_out[mask], lab[mask]), auc(G_in[mask], lab[mask])
    print(f"N={N}: AUC out-of-sample={A_out:.3f}  in-sample={A_in:.3f}  "
          f"cost={cost:.1f}s  ({N*(N-1)+N} fits)")
    # thresholds
    res = {"AUC_out": A_out, "AUC_in": A_in, "cost": cost,
           "G_out": G_out.tolist(), "G_in": G_in.tolist(), "W": W.tolist()}
    # absolute threshold sweep (no ground truth used)
    sweep = []
    for rho in np.linspace(-0.02, 0.30, 33):
        pred = (G_out >= rho) & mask
        tp = int((pred & lab & mask).sum())
        fp = int((pred & ~lab & mask).sum())
        fn = int((~pred & lab & mask).sum())
        sweep.append(dict(rho=float(rho), tp=tp, fp=fp, fn=fn,
                          tpr=tp / max(1, int((lab & mask).sum())),
                          fpr=fp / max(1, int((~lab & mask).sum()))))
    res["sweep"] = sweep
    # row-max normalised (manuscript rule), for comparison
    rowmax = G_out.max(1, keepdims=True)
    norm = G_out / np.where(rowmax > 0, rowmax, 1)
    pred_rm = (norm >= 0.1) & mask & (G_out > 0)
    res["rowmax_rho0.1"] = dict(tp=int((pred_rm & lab & mask).sum()),
                                fp=int((pred_rm & ~lab & mask).sum()),
                                fn=int((~pred_rm & lab & mask).sum()))
    print(f"   row-max rule rho=0.1 -> TP/FP/FN = "
          f"{res['rowmax_rho0.1']['tp']}/{res['rowmax_rho0.1']['fp']}/"
          f"{res['rowmax_rho0.1']['fn']}")
    return res


# ------------------------------------------------ edge perturbation on VPS
def edge_effects(N, n_draws=10, n_roll=600, n_starts=20):
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    tr, va = Xtr[:10000], Xtr[10000:]
    edges = [(i, int(j)) for i in range(N) for j in range(N) if W[i, j] > 0.01]
    d, k = D, K

    def fit_eval(ccmod, tag):
        ds = exp.build_node_design(tr, ccmod, "scng", d, k)
        wouts, iil, jjl = [], [], []
        for i in range(N):
            F, ii, jj = ds[i]
            G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, i * d:(i + 1) * d])
            wouts.append(core.solve_from_gram(G, B, 1e-8))
            iil.append(ii)
            jjl.append(jj)
        ts = np.linspace(5, len(Xte) - n_roll - 5, n_starts).astype(int)
        pt = exp.rollout_multi(wouts, (ts - 1), Xte, n_roll, ccmod, iil, jjl, d, k)
        truth = np.stack([Xte[s:s + n_roll] for s in ts], axis=1)
        v = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
        return float(np.mean(v)), float(np.median(v)), str(tag)

    base = fit_eval(cc, "true")
    print(f"N={N} true graph VPS={base[0]:.1f}", flush=True)
    out = {"base": base[0], "base_med": base[1], "remove": [], "add": []}   # r420: keep both
    for (i, j) in edges:
        c2 = [list(c) for c in cc]
        c2[i].remove(j)
        r = fit_eval(c2, f"del({i},{j})")
        out["remove"].append(dict(edge=(i, j), vps=r[0], med=r[1]))
        print(f"   remove ({i},{j}): {r[0]:.1f}", flush=True)
    rng = np.random.default_rng(7)
    for kadd in (1, 2, 5, 10):
        for rep in range(n_draws):
            c2 = [list(c) for c in cc]
            cand = [(i, j) for i in range(N) for j in range(N)
                    if i != j and W[i, j] == 0]
            pick = cand and rng.choice(len(cand), size=kadd, replace=False)
            for t in pick:
                c2[cand[t][0]].append(cand[t][1])
            r = fit_eval(c2, f"add{kadd}#{rep}")
            out["add"].append(dict(k=kadd, rep=rep, vps=r[0], med=r[1]))
            print(f"   add {kadd} (rep {rep}): {r[0]:.1f}", flush=True)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "infer"
    if what == "infer":
        res = {}
        lam = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-4
        for N in (7, 10):
            res[N] = infer(N, lam=lam)
        json.dump({str(k): v for k, v in res.items()}, open(f"{OUT}/infer.json", "w"), indent=1)
    if what == "edges":
        res = {}
        for N in (7,):
            res[N] = edge_effects(N)
        json.dump({str(k): v for k, v in res.items()}, open(f"{OUT}/edges.json", "w"), indent=1)
    print("done")
