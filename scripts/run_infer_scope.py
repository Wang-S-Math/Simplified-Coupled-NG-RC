# -*- coding: utf-8 -*-
"""E8f : does the inference criterion hold outside the setting it was tested in?

Eq. (15) scored out of sample exactly as in E8/E8b (fit 10 000 samples, score
on the held-out 2 000, ridge lambda = 1e-4, AUC over all N(N-1) ordered pairs),
on one graph and one protocol, with three axes moved one at a time:

  A. second oscillator    R"osslner network at the couplings of Table IX;
  B. coupling law         the families of Table VIII, at their own matched
                          strength rms(eps*c)/rms(f) = 0.2;
  C. phase oscillators    Kuramoto in the (sin, cos) coordinates of item 2 of
                          Sec. IV.D, so the node state is d = 2 not d = 3;
  D. controls             the paper's own diffusive coupling at the baseline
                          strength, and the same coupling removed entirely.

Same graph throughout: the N = 7 adjacency of the repository, the one every
result of Sec. IV.F is computed on.  Reported per row, besides the AUC:

  sync   rms over time of the across-node spread of x_i.  Where a network
         synchronises, the inference task is degenerate and no AUC measures
         anything (the saturating family of Table VIII is that case);
  e0     the baseline errors one_step_err(i, empty), whose spread is what the
         ratio g_ij = (e0 - e1)/e0 divides by.  A column whose e0 is nearly
         zero makes g_ij arbitrarily large while carrying no information, and
         the magnitudes below are only interpretable against this.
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

OUT = f"{_ROOT}/results"
K, Q0 = 3, 100
N, N_TR, N_VA, LAM = 7, 10000, 2000, 1e-4
W0 = exp.load_repo(N)[0]                       # graph of every Sec. IV.F result
CC0 = exp.cc_of(W0)


# ------------------------------------------------------------------ score
def one_step_err(tr, va, i, neigh, lam, d):
    """Same statistic as E8, generalised to a d-dimensional node state."""
    def V(X):
        cols = [np.roll(X[:, i * d:(i + 1) * d], s, axis=0) for s in range(K)]
        for j in neigh:
            cols += [np.roll(X[:, j * d:(j + 1) * d], s, axis=0) for s in range(K)]
        return np.concatenate(cols, axis=1)

    Ftr = core.design(V(tr), "scng", d, K, len(neigh))
    Fva = core.design(V(va), "scng", d, K, len(neigh))
    ytr = tr[Q0 + 1:, i * d:(i + 1) * d]
    yva = va[Q0 + 1:, i * d:(i + 1) * d]
    G, B = exp.gram_bank(Ftr[Q0:-1], ytr)
    w = core.solve_from_gram(G, B, lam)
    sd = yva.std(0)
    return float(np.mean(((Fva[Q0:-1] @ w.T - yva) / sd) ** 2))


def auc(scores, labels):
    labels = np.asarray(labels, bool)
    s = np.asarray(scores, float)
    pos, neg = s[labels], s[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float((np.sum(pos[:, None] > neg[None, :]) +
                  0.5 * np.sum(pos[:, None] == neg[None, :])) / (len(pos) * len(neg)))


def best_f1(Gm, W):
    lab, m = (W > 0.01), ~np.eye(len(W), dtype=bool)
    best = (0.0, {})
    for rho in np.linspace(-0.05, 0.6, 66):
        p = (Gm >= rho) & m
        tp = int((p & lab & m).sum()); fp = int((p & ~lab & m).sum())
        fn = int((~p & lab & m).sum())
        prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-12, prec + rec)
        if f1 > best[0]:
            best = (f1, dict(rho=float(rho), tp=tp, fp=fp, fn=fn))
    return best


def evaluate(tag, W, X, d, extra=None, lams=(LAM,), truth=True):
    N_ = W.shape[0]
    m = ~np.eye(N_, dtype=bool)
    lab = (W > 0.01)[m]
    tr, va = X[:N_TR], X[N_TR:N_TR + N_VA]
    spread = float(np.mean(np.std(X.reshape(len(X), -1, d)[:, :, 0], axis=1)))
    rows = []
    for lam in lams:
        t0 = time.perf_counter()
        Gm = np.zeros((N_, N_))
        e0 = np.array([one_step_err(tr, va, i, [], lam, d) for i in range(N_)])
        for i in range(N_):
            for j in range(N_):
                if i != j:
                    Gm[i, j] = (e0[i] - one_step_err(tr, va, i, [j], lam, d)) / e0[i]
        cost = time.perf_counter() - t0
        finite = bool(np.isfinite(Gm[m]).all())
        a = auc(Gm[m], lab) if (finite and truth) else float("nan")
        f1, yo = best_f1(Gm, W) if (finite and truth) else (float("nan"), {})
        row = dict(case=tag, N=N_, d=d, lam=lam, auc=a, f1=f1, finite=finite,
                   sync=spread, e0_min=float(e0.min()), e0_max=float(e0.max()),
                   g_absmax=float(np.abs(Gm[m]).max()), cost=round(cost, 1),
                   n=int(len(X)), **yo)
        if extra:
            row.update(extra)
        rows.append(row)
        print(f"{tag:26s} lam={lam:.0e} AUC={a:6.3f} F1={f1:5.2f} "
              f"TP/FP/FN={yo.get('tp','-')}/{yo.get('fp','-')}/{yo.get('fn','-')} "
              f"sync={spread:.4f} e0=[{row['e0_min']:.1e},{row['e0_max']:.1e}] "
              f"|g|max={row['g_absmax']:.1f} ({cost:.1f}s)", flush=True)
        np.save(f"{OUT}/scopeG_{tag}_lam{lam:.0e}.npy", Gm)
    return rows


# ------------------------------------------------------- A. second oscillator
def rossler(eps, nsteps=40000):
    X = core.integrate(W0, eps=eps, dt=0.01, nsteps=nsteps, kind="rossler",
                       dt_int=0.0025, transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::2]                                   # dt_eff = 0.02
    return X / np.ceil(X.max() + 1)


# ------------------------------------------------------------ B/D. Lorenz law
def coupling_unit(X, W, nl):
    out = np.empty_like(X)
    for t in range(len(X)):
        Xr = X[t].reshape(-1, 3)
        xi = Xr[:, 0]
        S, deg = xi @ W.T, W.sum(1)
        if nl == 1:
            c = (xi ** 2) @ W.T - (xi ** 2) * deg
        elif nl == 4:
            c = xi * S - (xi ** 2) * deg
        elif nl == 6:
            c = xi * S ** 2 - (xi ** 3) * deg ** 2
        elif nl == 7:
            c = (np.tanh(xi[None, :] - xi[:, None]) * W).sum(-1)
        else:
            c = S - xi * deg
        y = np.zeros_like(Xr)
        y[:, 1] = c
        out[t] = y.reshape(-1)
    return out


def field_unit(X, W):
    out = np.empty_like(X)
    for t in range(len(X)):
        Xr = X[t].reshape(-1, 3)
        xi, yi, zi = Xr[:, 0], Xr[:, 1], Xr[:, 2]
        out[t] = np.stack([10.0 * (yi - xi), -yi + 28.0 * xi - xi * zi,
                           xi * yi - (8.0 / 3.0) * zi], axis=-1).reshape(-1)
    return out


def lorenz(eps=0.30, nl=0, matched=None):
    """integrate at a fixed eps, or at the matched strength of Table VIII."""
    if matched is not None:
        X0 = core.integrate(W0, eps=0.0, dt=0.01, nsteps=3000, dt_int=0.005,
                            transient=40.0)
        eps = matched * np.sqrt(np.mean(field_unit(X0, W0) ** 2)) / \
            np.sqrt(np.mean(coupling_unit(X0, W0, nl) ** 2))
    X = core.integrate(W0, eps=eps, dt=0.01, nsteps=40000, nl=nl, dt_int=0.005,
                       transient=40.0)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::2]
    return eps, X / np.ceil(X.max() + 1)


# ------------------------------------------------------- C. phase oscillators
KURO_EPS, KURO_OM, KURO_SD, DT_INT = 0.20, 1.0, 0.80, 1e-3


def kuramoto(every=20, n_store=None):
    n_store = n_store or (N_TR + N_VA + 500)
    rng = np.random.default_rng(7)
    om = KURO_OM + rng.normal(0.0, KURO_SD, N)

    def rhs(y):
        d = y[None, :] - y[:, None]
        return om + KURO_EPS * (W0 * np.sin(d)).sum(1)

    def step(y):
        k1 = rhs(y); k2 = rhs(y + .5 * DT_INT * k1)
        k3 = rhs(y + .5 * DT_INT * k2); k4 = rhs(y + DT_INT * k3)
        return y + DT_INT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    x = np.random.default_rng(11).uniform(0, 2 * np.pi, N)
    for _ in range(2000):
        x = step(x)
    th = np.empty((n_store, N))
    for t in range(len(th)):
        for _ in range(every):
            x = step(x)
        th[t] = x
    E = np.empty((len(th), 2 * N))
    E[:, 0::2], E[:, 1::2] = np.sin(th), np.cos(th)
    r = float(np.mean(np.abs(np.exp(1j * th).mean(1))))
    return E, r


if __name__ == "__main__":
    rows = []

    print("--- D. controls on the paper's own coupling ---", flush=True)
    for eps in (0.30, 0.0):
        _, X = lorenz(eps=eps)
        rows += evaluate(f"lorenz_eps{eps}", W0, X, 3,
                         extra=dict(axis="control", kind="lorenz", eps=eps),
                         truth=(eps > 0))

    print("--- A. second oscillator (same graph, dt = 0.02) ---", flush=True)
    for eps in (0.02, 0.05):
        rows += evaluate(f"rossler_eps{eps}", W0, rossler(eps), 3,
                         extra=dict(axis="oscillator", kind="rossler", eps=eps))

    print("--- B. coupling families of Table VIII (matched strength 0.2) ---",
          flush=True)
    for name, nl in (("diffusive", 0), ("quad_diffusive", 1), ("multiplicative", 4),
                     ("cubic", 6), ("saturating_tanh", 7)):
        eps, X = lorenz(matched=0.2, nl=nl)
        rows += evaluate(f"fam_{name}", W0, X, 3,
                         extra=dict(axis="coupling", family=name, eps=eps))

    print("--- C. Kuramoto, (sin,cos) coordinates, d = 2 ---", flush=True)
    Ek, r = kuramoto()
    rows += evaluate("kuramoto", W0, Ek, 2,
                     extra=dict(axis="oscillator", kind="kuramoto", order_r=r),
                     lams=(1e-2, LAM, 1e-6))

    json.dump(rows, open(f"{OUT}/infer_scope.json", "w"), indent=1)
    print("done")
