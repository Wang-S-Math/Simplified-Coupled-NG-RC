# -*- coding: utf-8 -*-
"""E13 : full Lyapunov spectrum of the LEARNED closed-loop map (Reviewer 3 follow-up).

Benettin QR on the window map of the fitted SCNG-RC closed loop:
    state S = [h_t, h_{t-1}, h_{t-2}] in R^{63}  (k=3 lags of the 21-dim network)
    F(S)    = [f(S), h_t, h_{t-1}]
Jacobian: top 21 rows analytic (ridge map is quadratic in the window), the two
shift blocks are exact; checked against central finite differences.

Protocol matches run_attractor.py / Table XIV row sigma=0 exactly:
same data (repo llzc7), same fit block, same validation lambda rule.
True spectrum is NOT recomputed - read from out/ks.json (eps=0.3, lyap_rk4,
n_iter=12000) which is what Fig. 10 already plots.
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
D, K, Q0, DT = 3, 3, 100, 0.02
N = 7
NS = N * D          # 21
NW = K * NS         # 63
CAP = 1e3


def window_layout(cc, iil):
    """For each node: list of window-column indices of its V, in V order (p,l,c)."""
    cols = []
    for i in range(N):
        nodes = [i] + cc[i]
        col = []
        for p in range(len(nodes)):
            for l in range(K):
                for c in range(D):
                    col.append(l * NS + nodes[p] * D + c)
        cols.append(np.array(col))
    return cols


def step(S, wo, cc, iil, jjl):
    Ht = S.reshape(K, NS).reshape(K, N, D)
    nxt = np.empty(NS)
    for i in range(N):
        nodes = [i] + cc[i]
        V = Ht[:, nodes, :].transpose(1, 0, 2).reshape(-1)
        F = np.concatenate([V, V[iil[i]] * V[jjl[i]], [1.0]])
        nxt[i * D:(i + 1) * D] = F @ wo[i].T
    return np.concatenate([nxt, S[0:NS], S[NS:2 * NS]])


def jac(S, wo, cc, iil, jjl, cols):
    Ht = S.reshape(K, NS).reshape(K, N, D)
    J = np.zeros((NW, NW))
    for i in range(N):
        nodes = [i] + cc[i]
        Lv = len(nodes) * D * K
        ii, jj = iil[i], jjl[i]
        V = Ht[:, nodes, :].transpose(1, 0, 2).reshape(-1)
        w = wo[i]                      # (3, Fdim)
        for c in range(D):
            g = w[c, :Lv].copy()
            wa = w[c, Lv:Lv + len(ii)]
            np.add.at(g, ii, wa * V[jj])
            np.add.at(g, jj, wa * V[ii])
            J[i * D + c, cols[i]] = g  # cols already in V order
    J[N * D:N * D + NS, 0:NS] = np.eye(NS)
    J[N * D + NS:NW, NS:2 * NS] = np.eye(NS)
    return J


def check_jac(S, wo, cc, iil, jjl, cols, h=1e-6):
    J = jac(S, wo, cc, iil, jjl, cols)
    err = 0.0
    rng = np.random.default_rng(0)
    for _ in range(8):
        e = rng.normal(size=NW)
        fd = (step(S + h * e, wo, cc, iil, jjl) - step(S - h * e, wo, cc, iil, jjl)) / (2 * h)
        an = J @ e
        err = max(err, np.max(np.abs(fd - an)) / max(1e-12, np.max(np.abs(fd))))
    return err


def benettin(S0, wo, cc, iil, jjl, cols, n_trans, checkpoints):
    """One orbit; snapshot of the running spectrum at each checkpoint."""
    S = S0.copy()
    for _ in range(n_trans):
        S = step(S, wo, cc, iil, jjl)
        if not np.isfinite(S).all() or np.abs(S).max() > CAP:
            return None, "blowup in transient", 0
    Q = np.eye(NW)
    acc = np.zeros(NW)
    snaps, used = {}, 0
    nmax = max(checkpoints)
    while used < nmax:
        J = jac(S, wo, cc, iil, jjl, cols)
        S = step(S, wo, cc, iil, jjl)
        if not np.isfinite(S).all() or np.abs(S).max() > CAP:
            break
        Q = J @ Q
        Q, R = np.linalg.qr(Q)
        acc += np.log(np.maximum(np.abs(np.diag(R)), 1e-300))
        used += 1
        if used in checkpoints:
            snaps[used] = np.sort(acc / (used * DT))[::-1].copy()
    return snaps, used, nmax


def main():
    t0 = time.time()
    W, Xtr, Xte = exp.load_repo(7)
    cc = exp.cc_of(W)
    tr, va = Xtr[:10000], Xtr[10000:]
    LAMS = [10 ** p for p in np.arange(-1, -10.01, -0.5)]

    ds = exp.build_node_design(tr, cc, "scng", D, K)
    bank, iil, jjl = [], [], []
    for i in range(N):
        F, ii, jj = ds[i]
        G, B = exp.gram_bank(F[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
        bank.append(exp.solve_all(G, B, LAMS, mode="eig"))
        iil.append(ii)
        jjl.append(jj)

    # lambda* exactly as run_attractor.pick_lam
    best, bestv, lam = None, -1, None
    vv = np.arange(2 * K + 2, len(va) - 300 - 2, max(1, (len(va) - 300) // 6))
    for l_ in LAMS:
        wo_ = [b[l_] for b in bank]
        pv = exp.rollout_multi(wo_, vv, va, 300, cc, iil, jjl, D, K)
        tv = np.stack([va[s:s + 300] for s in vv], axis=1)
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=np.std(tr, axis=0))))
        if v > bestv:
            bestv, lam = v, l_
    wo = [b[lam] for b in bank]
    print(f"lambda* = {lam:g} (val {bestv:.1f})", flush=True)

    cols = window_layout(cc, iil)
    S0c = np.concatenate([Xte[4000], Xte[3999], Xte[3998]])

    # guard 1: the window step must reproduce the reference closed-loop rollout
    ref = exp.rollout_multi(wo, np.array([4000]), Xte, 5, cc, iil, jjl, D, K)  # (5,1,21)
    S = S0c.copy()
    md = 0.0
    for t in range(5):
        S = step(S, wo, cc, iil, jjl)
        md = max(md, float(np.max(np.abs(S[0:NS] - ref[t, 0]))))
    print(f"window-step vs rollout_multi max abs diff = {md:.2e}", flush=True)
    assert md < 1e-12, "window map disagrees with reference rollout"

    # guard 2: analytic Jacobian vs central finite differences
    err = check_jac(S0c, wo, cc, iil, jjl, cols)
    print(f"jac finite-diff rel.err = {err:.2e}", flush=True)
    assert err < 1e-4, "analytic Jacobian wrong"

    CKPT = (1000, 2000, 4000, 8000, 12000)
    starts = [4000, 1500, 2500, 3300, 600]
    rows = []
    for s in starts:
        S0 = np.concatenate([Xte[s], Xte[s - 1], Xte[s - 2]])
        snaps, used, _ = benettin(S0, wo, cc, iil, jjl, cols, n_trans=2000, checkpoints=CKPT)
        rec = dict(start=s, used=used)
        if snaps is None or not snaps:
            rec["err"] = used if isinstance(used, str) else "no steps"
        else:
            for n_, sp in snaps.items():
                rec[f"n{n_}"] = [float(v) for v in sp[:21]]
                rec[f"sum{n_}"] = float(sp.sum())
                rec[f"npos{n_}"] = int((sp > 1e-3).sum())
        print(f"start {s}: used={used} lmax12k=" +
              (f"{rec['n12000'][0]:.4f} npos={rec['npos12000']} sum={rec['sum12000']:.2f}"
               if "n12000" in rec else str(rec.get("err"))), flush=True)
        rows.append(rec)

    true_spec = json.load(open(f"{OUT}/ks.json"))["lyap"][3]["spectrum"]
    out = dict(protocol=dict(lam=lam, sigma=0.0, dt=DT, k=K, n=NS, n_win=NW,
                             n_trans=2000, cap=CAP, jac_fd_err=err,
                             data="repo/llzc7, fit block = run_attractor sigma=0"),
               true=dict(eps=0.3, source="out/ks.json lyap lyap_rk4 n_iter=12000",
                         spectrum=true_spec),
               runs=rows)
    json.dump(out, open(f"{OUT}/lyap_model.json", "w"), indent=1)
    print("saved out/lyap_model.json  (%.1f s)" % (time.time() - t0))


if __name__ == "__main__":
    main()
