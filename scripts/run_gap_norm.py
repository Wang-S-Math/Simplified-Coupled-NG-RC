# -*- coding: utf-8 -*-
"""Gap 2: mechanistic evidence for the false-positive / false-negative asymmetry.

Sec. IV.H explains the asymmetry qualitatively --- "L2 regularisation shrinks
all coefficients, so features with weak covariance acquire small weights" ---
but never measures the readout.  This script measures it.

For W_7 and W_10 under the Table IV protocol (fit 10 000, lambda selected on
validation rollouts as long as the reported horizon, median over 20 test
starts, 600-step cap), the SCNG library is built for

  * the ground-truth in-neighbours,
  * the truth plus 2 / 5 / 10 spurious candidates (the same perturbation the
    ZCNG-RC row of TABLE IV uses: candidates that are not edges),
  * the truth minus one true edge,

and for each case we report the Frobenius energy of the readout split by
candidate block.  Because `perturbed` appends a candidate as the LAST block,
blocks [deg_true[i]+1 .. ] of node i are exactly the spurious ones.

Prediction to be tested: spurious blocks carry a vanishing share of the
readout energy per candidate, while removing a true edge changes the horizon
materially.  If that fails, the sentence in Sec. IV.H must be weakened rather
than repeated.

Output: results/gap_norm.json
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

OUT = os.path.join(_ROOT, "results")
D, K, Q0 = 3, 3, 100
LS = D * K
N_TR, N_ROLL, N_ST = 10000, 600, 20
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]


def log(*a, **kw):
    print(*a, flush=True)


def perturbed(cc, N, add, rng):
    """cc plus `add` spurious candidates drawn from the non-edges."""
    c = [list(x) for x in cc]
    free = [(i, j) for i in range(N) for j in range(N)
            if j != i and j not in cc[i]]
    for t in rng.choice(len(free), min(add, len(free)), replace=False):
        i, j = free[t]
        c[i].append(j)
    return c


def drop_one(cc, N, rng):
    c = [list(x) for x in cc]
    edges = [(i, j) for i in range(N) for j in c[i]]
    i, j = edges[int(rng.integers(len(edges)))]
    c[i].remove(j)
    return c, (i, j)


def fit_eval(Xtr, Xte, cc, kind="scng"):
    """Fit, select lambda on validation, report horizon + readout diagnostics."""
    N = len(cc)
    tr, va = Xtr[:N_TR], Xtr[N_TR:]
    ds = exp.build_node_design(tr, cc, kind, D, K)
    bank, iil, jjl, Gs, Bs, nfs = [], [], [], [], [], []
    for i in range(N):
        Fi, ii, jj = ds[i]
        G, B = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
        bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii); jjl.append(jj); Gs.append(G); Bs.append(B)
        nfs.append(Fi.shape[1])
    vs = np.arange(200, len(va) - N_ROLL, 200)
    tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
    best, bv = None, -1.0
    for lam in LAMS:
        wo = [b[lam] for b in bank]
        pv = exp.rollout_multi(wo, (vs - 1), va, N_ROLL, cc, iil, jjl, D, K,
                               masks=[kind] * N)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bv:
            bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
    ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_ST).astype(int)
    pt = exp.rollout_multi(wo, (ts - 1), Xte, N_ROLL, cc, iil, jjl, D, K,
                           masks=[kind] * N)
    tt = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)
    vps = exp.vps_multi(pt, tt, 0.5, scale=np.std(tr, axis=0))

    # ---- readout diagnostics ------------------------------------------------
    # Column layout of core.design: (1+M)*Ls linear columns, then the retained
    # quadratic monomials, then the bias.  Linear block b is node b's own delay
    # block; a candidate added by perturbed() is the LAST block of that node.
    node_norm, block_energy, e1s = [], [], []
    for i in range(N):
        W = wo[i]                                   # (d, F_i)
        Fi, ii, jj = ds[i]
        m = len(cc[i])
        nlin = LS * (1 + m)
        blk = np.repeat(np.arange(1 + m), LS)
        shares = []
        for b in range(1 + m):
            cols = np.arange(b * LS, (b + 1) * LS)
            qcols = nlin + np.nonzero((blk[ii] == b) | (blk[jj] == b))[0]
            sub = W[:, np.concatenate([cols, qcols])]
            shares.append(float(np.sum(sub ** 2)))
        bias = float(np.sum(W[:, -1] ** 2))
        node_norm.append(float(np.sqrt(sum(shares) + bias)))
        block_energy.append(shares)
        tgt = tr[Q0 + 1:, i * D:(i + 1) * D]
        e1s.append(float(np.sqrt(np.mean((((Fi[Q0:-1] @ W.T) - tgt)
                                          / tgt.std(0)) ** 2))))
    return dict(lam=float(best), vps=float(np.median(vps)),
                vps_mean=float(np.mean(vps)),
                q1=float(np.percentile(vps, 25)),
                q3=float(np.percentile(vps, 75)),
                nfeat=float(np.mean(nfs)), e1=float(np.mean(e1s)),
                node_norm=node_norm, block_energy=block_energy)


def shares_for(block_energy, deg_true):
    """Split each node's readout energy into target / true-neighbour / spurious."""
    out = []
    for sh, deg in zip(block_energy, deg_true):
        sh = np.asarray(sh, float)
        tot = sh.sum()
        deg = min(deg, len(sh) - 1)             # a dropped edge shrinks the row
        nb = sh[1 + deg:]                      # blocks appended after the true ones
        out.append(dict(target=float(sh[0] / tot),
                        true_neighbours=float(sh[1:1 + deg].sum() / tot),
                        spurious=float(nb.sum() / tot) if nb.size else 0.0,
                        n_spurious=int(nb.size),
                        per_true=float(sh[1:1 + deg].mean() / tot) if deg else 0.0,
                        per_spurious=float(nb.mean() / tot) if nb.size else 0.0))
    return out


def main():
    res = {}
    for N in (7, 10):
        Wm, Xtr, Xte = exp.load_repo(N)
        cc = exp.cc_of(Wm)
        deg_true = [int((Wm[i] > 0.01).sum()) for i in range(N)]
        cases = {"truth": cc}
        for a in (2, 5, 10):
            cases[f"truth+{a}spurious"] = perturbed(cc, N, a,
                                                   np.random.default_rng(42))
        c1, dropped = drop_one(cc, N, np.random.default_rng(7))
        cases[f"truth-1edge[{dropped[0]}<-{dropped[1]}]"] = c1
        rows = {}
        base = None
        for name, c in cases.items():
            t0 = time.perf_counter()
            r = fit_eval(Xtr, Xte, c)
            rep = shares_for(r.pop("block_energy"), deg_true)
            r["energy_share"] = rep
            r["mean_norm"] = float(np.mean(r["node_norm"]))
            r["node_norm"] = [float(x) for x in r["node_norm"]]
            rows[name] = r
            if base is None:
                base = r["vps"]
            spur = float(np.mean([q["spurious"] for q in rep]))
            per_t = float(np.mean([q["per_true"] for q in rep]))
            ps = [q["per_spurious"] for q in rep if q["n_spurious"] > 0]
            per_s = float(np.mean(ps)) if ps else float("nan")
            log(f"N={N} {name:26s} F={r['nfeat']:6.1f} lam={r['lam']:.0e} "
                f"VPS={r['vps']:6.1f} [{r['q1']:.0f},{r['q3']:.0f}] "
                f"dVPS={r['vps'] - base:+7.1f} E1={r['e1']:.2e} "
                f"|W|F={r['mean_norm']:7.2f} "
                f"spur-energy={spur:.4f} per-true-block={per_t:.4f} "
                f"per-spurious={per_s:.4f}  [{time.perf_counter() - t0:.0f}s]",
                flush=True)
        res[str(N)] = dict(edges=int((Wm > 0.01).sum()), base_vps=base,
                           cases=rows)
        json.dump(res, open(f"{OUT}/gap_norm.json", "w"), indent=1)
    log("wrote results/gap_norm.json")


if __name__ == "__main__":
    main()
