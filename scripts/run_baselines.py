# -*- coding: utf-8 -*-
"""Three external baselines for the connectivity inference.

  * LASSO-Granger  (Arnold et al. 2007): L1-regularised one-step regression,
    score = L1 mass of the candidate's coefficient block (same 3-lag library,
    so the comparison isolates the estimator, not the feature space).
  * linear PCMCI : PC-stable skeleton + momentary conditional independence,
    implemented with partial correlations (Fisher-z test).  Linear variant of
    Runge et al. 2019.
  * transfer entropy : Kraskov-Stoegbauer-Grassberger k-NN estimator (k=4) on
    the y components, embedding (y(t), x(t), y(t+1)).

All three are scored by ROC-AUC over the N(N-1) ordered pairs, exactly like the
proposed g_ij, on the same train/validation split.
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
from scipy.special import psi
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp
from run_infer import auc

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
LAMS_L1 = 10 ** np.arange(-1, -5.01, -0.5)


# ------------------------------------------------------------------ LASSO
def soft(x, t):
    return np.sign(x) * np.maximum(np.abs(x) - t, 0.0)


def lasso_cd(Xc, yc, lam, n_iter=200, tol=1e-7):
    """Cyclic coordinate descent on standardised data (no intercept, centred)."""
    n, p = Xc.shape
    b = np.zeros(p)
    r = yc.copy()
    norms = (Xc ** 2).sum(0) / n
    for _ in range(n_iter):
        bmax = 0.0
        for j in range(p):
            if norms[j] < 1e-12:
                continue
            bj = b[j]
            rho = Xc[:, j] @ (r + Xc[:, j] * bj) / n
            nb = soft(rho, lam) / norms[j]
            if nb != bj:
                r += Xc[:, j] * (bj - nb)
                b[j] = nb
                bmax = max(bmax, abs(bj - nb))
        if bmax < tol:
            break
    return b


def lasso_granger(Xtr, Xva, cc, lam=None):
    N = len(cc)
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
            Ad = A[Q0:-1]
            Bd = B[Q0:-1]
            mu, sd = Ad.mean(0), Ad.std(0) + 1e-12
            Ad = (Ad - mu) / sd
            Bd = (Bd - mu) / sd
            ny = np.sqrt((ytr ** 2).mean())
            ys = ytr / ny
            if lam is None:
                best, bestm = None, np.inf
                for l in LAMS_L1:
                    bb = lasso_cd(Ad, ys, l)
                    m = ((Bd @ bb - yva / ny) ** 2).mean()
                    if m < bestm:
                        bestm, best = m, l
                lam_c = best
            else:
                lam_c = lam
            bb = lasso_cd(Ad, ys, lam_c)
            for k, j in enumerate(cand):
                S[i, j] += np.linalg.norm(bb[base + k * base: base + (k + 1) * base], 1)
        if (i + 1) % 3 == 0:
            print(f"    lasso node {i+1}/{N}", flush=True)
    return S


# ------------------------------------------------------------------ PCMCI
def pcorr(a, b, C):
    """Partial correlation of a,b given C (columns)."""
    Z = np.column_stack([C, a, b])
    R = np.corrcoef(Z, rowvar=False)
    try:
        P = np.linalg.pinv(R)
    except np.linalg.LinAlgError:
        return 0.0
    d = np.sqrt(max(P[-1, -1], 1e-12) * max(P[-2, -2], 1e-12))
    return float(-P[-1, -2] / d)


def fisher_z(r, n):
    r = np.clip(r, -0.999999, 0.999999)
    return 0.5 * np.log((1 + r) / (1 - r)) * np.sqrt(max(n - 3, 1))


def pcmci_linear(Xtr, cc, alpha=0.01):
    """PC-stable parents (contemporaneous lag-0 predictors) + MCI."""
    N = len(cc)
    tr = Xtr[:10000]
    n = len(tr) - Q0 - 1
    # predictor matrix: x_j(t) for all j ; target: y_i(t+1) component-wise
    Xlag = np.concatenate([np.roll(tr, s, axis=0) for s in range(K)], axis=1)
    # column index of node j, lag 0 inside Xlag (lag-major)
    idx = lambda j: j * D + 1                      # y component of node j
    score = np.zeros((N, N))
    parents = {i: [] for i in range(N)}
    # Stage 1: all parent sets first (order-independent conditioning).
    for i in range(N):
        tgt = tr[Q0 + 1:, i * D + 1]
        cand = [j for j in range(N) if j != i]
        par = []
        for p in range(1, 4):
            changed = False
            for j in list(cand):
                others = [k for k in par if k != j]
                zs = [Xlag[Q0:-1, idx(k)] for k in others]
                C = np.column_stack(zs) if zs else np.empty((n, 0))
                r = abs(pcorr(tgt, Xlag[Q0:-1, idx(j)], C))
                if abs(fisher_z(r, n)) > 2.58:
                    if j not in par:
                        par.append(j)
                        changed = True
                else:
                    if j in par:
                        par.remove(j)
                        changed = True
            if not changed or len(par) >= 6:
                break
        parents[i] = par
    # Stage 2: MCI scores with the complete parent sets.
    for i in range(N):
        tgt = tr[Q0 + 1:, i * D + 1]
        cand = [j for j in range(N) if j != i]
        par = parents[i]
        for j in cand:
            zp = [Xlag[Q0:-1, idx(k)] for k in par if k != j]
            zq = [Xlag[Q0:-1, idx(k)] for k in parents.get(j, []) if k != i]
            C = np.column_stack(zp + zq) if (zp or zq) else np.empty((n, 0))
            r = abs(pcorr(tgt, Xlag[Q0:-1, idx(j)], C))
            score[i, j] = abs(fisher_z(r, n))
    return score, parents


# ------------------------------------------------------------------ TE
def te_ksg(x, y, k=4, max_pts=6000, seed=0):
    """KSG transfer entropy x -> y with embedding (y_t, x_t) -> y_{t+1}."""
    rng = np.random.default_rng(seed)
    n = len(y) - 1
    if n > max_pts:
        s = rng.choice(n, max_pts, replace=False)
        s.sort()
    else:
        s = np.arange(n)
    yf = y[s + 1]
    yp = y[s]
    xp = x[s]
    Z = np.column_stack([yf, yp, xp])
    T = cKDTree(Z)
    d, _ = T.query(Z, k=k + 1, p=np.inf)
    r = d[:, -1] * (1 - 1e-12)
    n_yp = np.array([len(T.query_ball_point(z, rp, p=np.inf)) - 1
                     for z, rp in zip(Z, r)])
    # marginals are counted in the *joint* tree by projection is not exact for
    # sup-norm; build separate trees (still consistent for the sup norm)
    T1 = cKDTree(yp[:, None])
    T2 = cKDTree(np.column_stack([yf, yp]))
    T3 = cKDTree(np.column_stack([yp, xp]))
    a = np.array([len(T1.query_ball_point(p, rr, p=np.inf)) - 1
                  for p, rr in zip(yp, r)])
    b = np.array([len(T2.query_ball_point(p, rr, p=np.inf)) - 1
                  for p, rr in zip(np.column_stack([yf, yp]), r)])
    c = np.array([len(T3.query_ball_point(p, rr, p=np.inf)) - 1
                  for p, rr in zip(np.column_stack([yp, xp]), r)])
    te = psi(k) + np.mean(psi(a + 1) - psi(b + 1) - psi(c + 1) + psi(n_yp + 1))
    return float(te)


def te_matrix(Xtr, N, max_pts=5000, seed=0):
    tr = Xtr[:10000]
    S = np.zeros((N, N))
    for i in range(N):
        yi = tr[Q0 + 1:, i * D + 1]
        for j in range(N):
            if i == j:
                continue
            xj = tr[Q0:-1, j * D + 1]
            S[i, j] = te_ksg(xj, yi, max_pts=max_pts, seed=seed)
        print(f"    TE node {i+1}/{N}", flush=True)
    return S


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = {}
    for N in (7, 10):
        W, Xtr, _ = exp.load_repo(N)
        cc = exp.cc_of(W)
        m = ~np.eye(N, dtype=bool)
        lab = (W > 0.01)[m]
        res[str(N)] = {}
        if which in ("all", "lasso"):
            t0 = time.perf_counter()
            S = lasso_granger(Xtr, None, cc)
            res[str(N)]["lasso"] = dict(AUC=auc(S[m], lab), t=time.perf_counter() - t0,
                                        S=S.tolist())
            print(f"N={N} LASSO-Granger AUC={res[str(N)]['lasso']['AUC']:.3f} "
                  f"({res[str(N)]['lasso']['t']:.1f}s)", flush=True)
        if which in ("all", "pcmci"):
            t0 = time.perf_counter()
            S, par = pcmci_linear(Xtr, cc)
            res[str(N)]["pcmci"] = dict(AUC=auc(S[m], lab), t=time.perf_counter() - t0,
                                        S=S.tolist(), parents={k: list(v) for k, v in par.items()})
            print(f"N={N} PCMCI  AUC={res[str(N)]['pcmci']['AUC']:.3f} "
                  f"({res[str(N)]['pcmci']['t']:.1f}s)", flush=True)
        if which in ("all", "te"):
            t0 = time.perf_counter()
            S = te_matrix(Xtr, N)
            res[str(N)]["te"] = dict(AUC=auc(S[m], lab), t=time.perf_counter() - t0,
                                     S=S.tolist())
            print(f"N={N} TE      AUC={res[str(N)]['te']['AUC']:.3f} "
                  f"({res[str(N)]['te']['t']:.1f}s)", flush=True)
        json.dump(res, open(f"{OUT}/baselines.json", "w"), indent=1)
    # reference: the proposed score
    try:
        ref = json.load(open(f"{OUT}/infer.json"))
        for N in ("7", "10"):
            print(f"N={N} proposed AUC={ref[N]['AUC_out']:.3f} "
                  f"cost={ref[N]['cost']:.1f}s")
    except Exception:
        pass
    print("done")
