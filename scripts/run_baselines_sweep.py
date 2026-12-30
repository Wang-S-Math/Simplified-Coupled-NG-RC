# -*- coding: utf-8 -*-
"""E8t : best-effort sweep of the three external topology baselines.

Question this answers: is the Table XV comparison fair to the baselines?  Every baseline is
re-scored under a small grid of legitimate settings (significance level, predictor
lags, embedding width, estimator k, penalty grid, block-score norm).  The DEFAULT
variant of each reproduces the stored number bit for bit; the BEST AUC per method
per size is the best any legitimate setting of that baseline achieves.  No resimulation: the same
records from exp.load_repo, same labels, same AUC function.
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
from run_infer import auc
from run_baselines import lasso_cd, pcorr, fisher_z, te_ksg, D, K, Q0, OUT

LAMS_EXT = 10 ** np.arange(-1, -6.01, -0.5)


# ------------------------------------------------------------- PCMCI variant
def pcmci_v(Xtr, N, zthr=2.58, lags=(0,), comps=(1,), pcap=6):
    """Linear PCMCI as stored, with the significance level, the predictor lags,
    the state components and the parent cap open.  Conditioning stays the lag-0
    y columns of the selected parents, exactly as in the stored variant, so the
    variants differ only in what they are allowed to look at."""
    tr = Xtr[:10000]
    n = len(tr) - Q0 - 1
    ND = tr.shape[1]
    Xlag = np.concatenate([np.roll(tr, s, axis=0) for s in range(K)], axis=1)
    cix = lambda s, j, c: s * ND + j * D + c

    def stat(tgt, j, C):
        best = 0.0
        for s in lags:
            for c in comps:
                col = Xlag[Q0:-1, cix(s, j, c)]
                r = abs(pcorr(tgt, col, C))
                best = max(best, abs(fisher_z(r, n)))
        return best

    score = np.zeros((N, N))
    parents = {i: [] for i in range(N)}
    # Stage 1: select the parent set of every node before any MCI score is
    # computed, so conditioning uses the complete parent sets (order-independent).
    for i in range(N):
        tgt = tr[Q0 + 1:, i * D + 1]
        cand = [j for j in range(N) if j != i]
        par = []
        for _p in range(1, 4):
            changed = False
            for j in list(cand):
                others = [k for k in par if k != j]
                zs = [Xlag[Q0:-1, k * D + 1] for k in others]
                C = np.column_stack(zs) if zs else np.empty((n, 0))
                if stat(tgt, j, C) > zthr:
                    if j not in par:
                        par.append(j)
                        changed = True
                else:
                    if j in par:
                        par.remove(j)
                        changed = True
            if not changed or len(par) >= pcap:
                break
        parents[i] = par
    # Stage 2: MCI scores with all parent sets available.
    for i in range(N):
        tgt = tr[Q0 + 1:, i * D + 1]
        cand = [j for j in range(N) if j != i]
        par = parents[i]
        for j in cand:
            zp = [Xlag[Q0:-1, k * D + 1] for k in par if k != j]
            zq = [Xlag[Q0:-1, k * D + 1] for k in parents.get(j, []) if k != i]
            C = np.column_stack(zp + zq) if (zp or zq) else np.empty((n, 0))
            score[i, j] = stat(tgt, j, C)
    return score


# ------------------------------------------------------------- LASSO variant
def lasso_v(Xtr, N, lams, norm="l1"):
    """Same estimator and same 3-lag all-node library as stored; the penalty
    grid can be extended and the candidate block can be scored by L1 or L2."""
    tr, va = Xtr[:10000], Xtr[10000:12000]
    S = np.zeros((N, N))
    for i in range(N):
        cand = [j for j in range(N) if j != i]
        cols = lambda X: np.concatenate(
            [np.concatenate([np.roll(X[:, i * D:(i + 1) * D], s, axis=0)
                             for s in range(K)], axis=1)] +
            [np.concatenate([np.roll(X[:, j * D:(j + 1) * D], s, axis=0)
                             for s in range(K)], axis=1) for j in cand], axis=1)
        A, B = cols(tr), cols(va)
        base = D * K
        for c in range(D):
            ytr = tr[Q0 + 1:, i * D + c] - tr[Q0 + 1:, i * D + c].mean()
            yva = va[Q0 + 1:, i * D + c] - tr[Q0 + 1:, i * D + c].mean()
            Ad, Bd = A[Q0:-1], B[Q0:-1]
            mu, sd = Ad.mean(0), Ad.std(0) + 1e-12
            Ad, Bd = (Ad - mu) / sd, (Bd - mu) / sd
            ny = np.sqrt((ytr ** 2).mean())
            ys = ytr / ny
            best, bestm = None, np.inf
            for l in lams:
                bb = lasso_cd(Ad, ys, l)
                m = ((Bd @ bb - yva / ny) ** 2).mean()
                if m < bestm:
                    bestm, best = m, l
            bb = lasso_cd(Ad, ys, best)
            for k, j in enumerate(cand):
                blk = bb[base + k * base: base + (k + 1) * base]
                p = (np.linalg.norm(blk, 1) if norm == "l1"
                     else np.linalg.norm(blk, 2))
                S[i, j] += p
    return S


if __name__ == "__main__":
    res = {}
    for N in (7, 10):
        W, Xtr, _ = exp.load_repo(N)
        cc = exp.cc_of(W)
        m = ~np.eye(N, dtype=bool)
        lab = (W > 0.01)[m]
        res[str(N)] = {}

        # --- PCMCI: z(0.05)/2.58/z(0.001) x lag-0-only / +lagged / +all comps
        for name, kw in (
            ("default a=.01,lag0,y",  dict()),
            ("a=.05",                 dict(zthr=1.96)),
            ("a=.001",                dict(zthr=3.29)),
            ("lagged 0..2",           dict(lags=(0, 1, 2))),
            ("comps x,y,z",           dict(comps=(0, 1, 2))),
            ("lagged+comps,a=.05",    dict(zthr=1.96, lags=(0, 1, 2), comps=(0, 1, 2))),
            ("lagged+comps,a=.001",   dict(zthr=3.29, lags=(0, 1, 2), comps=(0, 1, 2))),
            ("lagged+comps,full",     dict(zthr=1.96, lags=(0, 1, 2),
                                           comps=(0, 1, 2), pcap=99)),
        ):
            t0 = time.perf_counter()
            S = pcmci_v(Xtr, N, **kw)
            a = float(auc(S[m], lab))
            res[str(N)].setdefault("pcmci", {})[name] = dict(AUC=a,
                                                             t=time.perf_counter() - t0,
                                                             S=S.tolist())
            print(f"N={N} PCMCI {name:24s} AUC {a:.3f}", flush=True)

        # --- TE: k x points x univariate/multivariate source
        for kk in (3, 4, 8):
            for pts in (5000, 10000):
                for mv in (0, 1):
                    t0 = time.perf_counter()
                    S = np.zeros((N, N))
                    tr = Xtr[:10000]
                    for i in range(N):
                        yi = tr[Q0 + 1:, i * D + 1]
                        for j in range(N):
                            if i == j:
                                continue
                            xj = (tr[Q0:-1, j * D + 1] if not mv
                                  else tr[Q0:-1, j * D:(j + 1) * D])
                            S[i, j] = te_ksg(xj, yi, k=kk, max_pts=pts, seed=0)
                    a = float(auc(S[m], lab))
                    name = f"k={kk},n={pts},{ 'xyz' if mv else 'y'}"
                    res[str(N)].setdefault("te", {})[name] = dict(AUC=a,
                                                                  t=time.perf_counter() - t0,
                                                                  S=S.tolist())
                    print(f"N={N} TE    {name:24s} AUC {a:.3f}", flush=True)

        # --- LASSO: stored grid / extended grid x L1 / L2 block norm
        for name, kw in (
            ("stored grid,L1", dict(lams=10 ** np.arange(-1, -5.01, -0.5))),
            ("ext grid,L1",    dict(lams=LAMS_EXT)),
            ("ext grid,L2",    dict(lams=LAMS_EXT, norm="l2")),
        ):
            t0 = time.perf_counter()
            S = lasso_v(Xtr, N, **kw)
            a = float(auc(S[m], lab))
            res[str(N)].setdefault("lasso", {})[name] = dict(AUC=a,
                                                             t=time.perf_counter() - t0,
                                                             S=S.tolist())
            print(f"N={N} LASSO {name:24s} AUC {a:.3f}", flush=True)

        json.dump(res, open(f"{OUT}/baselines_sweep.json", "w"), indent=1)

    print("\n==== best-effort summary (best AUC per method per size) ====")
    for N in ("7", "10"):
        for meth in ("pcmci", "te", "lasso"):
            d = res[N][meth]
            best = max(d.items(), key=lambda kv: kv[1]["AUC"])
            dflt = d[[k for k in d if k.startswith(("default", "stored"))][0]]["AUC"]
            print(f"N={N:>2} {meth:6s} stored {dflt:.3f}  best {best[1]['AUC']:.3f} ({best[0]})")
    print("done")
