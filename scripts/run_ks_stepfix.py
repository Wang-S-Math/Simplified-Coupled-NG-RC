# -*- coding: utf-8 -*-
"""Audit of TABLE VII (tab:ks): does the closed-loop rollout honour the delay step?

run_ks_unified.py builds its fit-side features with lag s (lag(X,k,s) uses s*l)
but rolls out through exp.rollout_multi, whose feedback window is

    H = np.stack([hist_src[starts - s] for s in range(k)], axis=1)

i.e. delays 0, 1, ..., k-1 at UNIT spacing regardless of the s it was fitted
with.  For the s=1 column that is exactly right.  For s>=2 the rollout feeds
the readout a vector spaced differently from the one it was trained on, which
by itself should destroy a closed-loop horizon.

This script re-runs the same cells through a rollout that reads the feedback
window at lags 0, s, ..., (k-1)s from an absolute-time buffer (real trajectory
before the start, the model's own predictions afterwards).  Nothing else moves:
same data, same normalisation, same lambda bank, same validation starts, same
20 test starts, same cap, same VPS rule, same lambda grid.

Cell (k=3, s=1) is the control: the delay-aware rollout must reproduce the
recorded 371.5.  If it does, any change in the s>=2 cells is the bug and not
the protocol.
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
import sys

import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp

D, Q0, N = 3, 100, 7
NT, NV, CAP, N_ST = 10000, 4000, 600, 20
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]   # r420: 19-point grid
OUT = f"{_ROOT}/results/ks_stepfix_full.json"


def lag(X, k, s):
    """Identical to run_ks_unified.lag --- the fit-side features."""
    T, M = X.shape
    out = np.empty((T, M // D * D * k))
    for j in range(M // D):
        for l in range(k):
            out[:, j * D * k + l * D: j * D * k + (l + 1) * D] = np.roll(
                X[:, j * D:(j + 1) * D], s * l, axis=0)
    return out


def rollout_step(wouts, starts, hist_full, n_steps, cc, ii_list, jj_list,
                 d, k, s, cap=1e4):
    """Closed-loop rollout that honours the delay step s.

    starts are ABSOLUTE indices into hist_full.  buf holds absolute time: rows
    0..maxlag are the real trajectory ending at the start, later rows are the
    model's own predictions.  The window at every step is [t, t-s, ..., t-(k-1)s]
    --- the same construction the fit used.  At s == 1 this is exp.rollout_multi.
    """
    R, NN = len(starts), len(cc)
    maxlag = s * (k - 1)
    buf = np.empty((n_steps + maxlag + 1, R, NN * d))
    idx = np.clip(starts[:, None] - np.arange(maxlag, -1, -1)[None, :],
                  0, len(hist_full) - 1)
    buf[:maxlag + 1] = hist_full[idx].transpose(1, 0, 2)
    out = np.empty((n_steps, R, NN * d))
    for t in range(n_steps):
        cur = maxlag + t
        Ht = np.stack([buf[cur - l * s] for l in range(k)],
                      axis=1).reshape(R, k, NN, d)
        nxt = np.empty((R, NN * d))
        for i in range(NN):
            nodes = [i] + cc[i]
            V = Ht[:, :, nodes, :].transpose(0, 2, 1, 3).reshape(R, -1)
            F = np.empty((R, V.shape[1] + len(ii_list[i]) + 1))
            F[:, :V.shape[1]] = V
            F[:, V.shape[1]:-1] = V[:, ii_list[i]] * V[:, jj_list[i]]
            F[:, -1] = 1.0
            nxt[:, i * d:(i + 1) * d] = F @ wouts[i].T
        bad = (~np.isfinite(nxt)).any(1) | (np.abs(nxt) > cap).any(1)
        nxt[bad] = cap
        buf[cur + 1] = nxt
        out[t] = nxt
    return out


def run(k, s, cc, trf, va, te, hist_full, mode):
    """mode = 'orig' (exp.rollout_multi) | 'step' (delay-aware rollout)."""
    Lt, Lv = lag(trf, k, s), lag(va, k, s)
    Vt = core.local_matrix(Lt, cc, D, k)
    bank, iil, jjl, Gs, Bs, nf = [], [], [], [], [], []
    for i in range(N):
        F = core.design(Vt[i], "scng", D, k, len(cc[i]))
        ii, jj = core.index_pairs(len(cc[i]), D, k, "scng")
        G, B = exp.gram_bank(F[Q0:-1], trf[Q0 + 1:, i * D:(i + 1) * D])
        bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii); jjl.append(jj); Gs.append(G); Bs.append(B)
        nf.append(F.shape[1])

    # starts: identical local positions in both modes; the delay-aware rollout
    # reads an absolute-time buffer, so its starts are shifted into it
    vs = np.arange(200, len(va) - 400, 200)   # r420: same 17 validation starts as the baseline
    ts = np.linspace(5, len(te) - CAP - 5, N_ST).astype(int)
    off_v = NT                                  # va starts at NT inside tr
    off_t = len(trf) + NV                       # te follows tr in hist_full

    def call(wo, local, block):
        if mode == "orig":
            src = va if block == "v" else te
            return exp.rollout_multi(wo, local - 1, src, CAP, cc, iil, jjl,
                                     D, k, masks=["scng"] * N)
        g = local + (off_v if block == "v" else off_t) - 1
        # last argument is the divergence threshold on |state|, as in
        # exp.rollout_multi --- NOT the horizon cap, which is n_steps
        return rollout_step(wo, g, hist_full, CAP, cc, iil, jjl, D, k, s, 1e4)

    tv = np.stack([va[z:z + CAP] for z in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        pv = call([b[lam] for b in bank], vs, "v")
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(trf, axis=0))))
        if v > bv:
            bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]

    tt = np.stack([te[z:z + CAP] for z in ts], axis=1)
    pt = call(wo, ts, "t")
    v = exp.vps_multi(pt, tt, 0.5, scale=np.std(trf, axis=0))
    return dict(k=k, s=s, mode=mode, lam=best, val=bv, median=float(np.median(v)),
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                mean=float(v.mean()), nmax=int(v.max()), F=float(np.mean(nf)))


if __name__ == "__main__":
    W, tr, te = exp.load_repo(N)
    cc = exp.cc_of(W)
    trf, va = tr[:NT], tr[NT:NT + NV]
    hist_full = np.vstack([tr, te])            # X[1000:20000], contiguous
    cells = [(k, s) for k in (1, 2, 3, 4) for s in (1, 2, 3)]
    MODES = ("step",)   # orig already recorded in ks_unified.json
    out = []
    for (k, s) in cells:
        for mode in MODES:
            r = run(k, s, cc, trf, va, te, hist_full, mode)
            out.append(r)
            print(f"k={k} s={s} {mode:4s} F={r['F']:5.0f} lam*={r['lam']:.1e} "
                  f"val={r['val']:6.1f} med={r['median']:6.1f} "
                  f"IQR=[{r['q1']:.1f},{r['q3']:.1f}] mean={r['mean']:6.1f} "
                  f"max={r['nmax']}", flush=True)
            json.dump(out, open(OUT, "w"), indent=1)
    print("done")
