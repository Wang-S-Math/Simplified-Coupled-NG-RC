"""Kuramoto topology axis (ZCNG / JCNG) and the permissive-retention tension.

Adds the ZCNG (+2) and JCNG (-2) rows to the Table XI topology panel on the
same record and construction (``cc_sets``, seed 42) as ACNG and RCNG, with
true-SCNG checks (train-window median 253.0 at dt = 0.02, 90.0 for ACNG).
A ladder P1 -> P2 (extended penalty bank) -> P3 (2000-step protocol)
separates protocol, network and record-placement explanations for why the
permissive library retains 81-86% on the scope row but collapses the horizon
in Sec. IV.D.2.  Writes results/kuramoto_zj.json.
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scngrc import core, exp
import run_kuramoto as RK

OUT = f"{_ROOT}/results/kuramoto_zj.json"
N, D, K, Q0 = RK.N, RK.D, RK.K, RK.Q0
NST = RK.NST                                   # 20 test starts
N_TR = RK.NT                                   # 10000
BANK_PUB = RK.LAMS                             # 1e-1 .. 1e-11 (21 pts)
BANK_EXT = [10.0 ** e for e in np.arange(2, -11.01, -0.5)]   # 1e2 .. 1e-11
CAP_S, CAP_L = 600, 2000
EPS, OMEGA0, OMEGA_SD, DT_INT = RK.EPS, RK.OMEGA0, RK.OMEGA_SD, RK.DT_INT


def net_repo():
    """W0: the graph every Sec. IV.F result uses (run_infer_scope)."""
    return exp.load_repo(N)[0]


def integrate(W, om, n_store, every=20, x0_seed=11, burn=2000):
    """Same integrator as run_kuramoto.integrate, explicit W/x0 seed."""
    x = np.random.default_rng(x0_seed).uniform(0, 2 * np.pi, N)

    def rhs(y):
        d = y[None, :] - y[:, None]
        return om + EPS * (W * np.sin(d)).sum(1)

    def step(y):
        k1 = rhs(y); k2 = rhs(y + .5 * DT_INT * k1)
        k3 = rhs(y + .5 * DT_INT * k2); k4 = rhs(y + DT_INT * k3)
        return y + DT_INT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    for _ in range(burn):
        x = step(x)
    th = np.empty((n_store, N))
    for t in range(n_store):
        for _ in range(every):
            x = step(x)
        th[t] = x
    return th


def embed(th):
    out = np.empty((th.shape[0], 2 * N))
    out[:, 0::2] = np.sin(th)
    out[:, 1::2] = np.cos(th)
    return out


def cc_sets(cc, seed=42):
    """Topology variants, construction copied from r128_kur_ab4.py."""
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(N) for j in cc[i]]
    free = [(i, j) for i in range(N) for j in range(N)
            if j != i and j not in cc[i]]
    out = {"acng": [[j for j in range(N) if j != i] for i in range(N)]}
    c = [list(x) for x in cc]                       # ZCNG: +2 redundant
    for k in rng.choice(len(free), min(2, len(free)), replace=False):
        c[free[k][0]].append(free[k][1])
    out["z"] = c
    c = [list(x) for x in cc]                       # JCNG: -2 true edges
    for k in rng.choice(len(edges), min(2, len(edges)), replace=False):
        c[edges[k][0]].remove(edges[k][1])
    out["j"] = c
    return out


def windows(X, va_len, n_roll):
    """Blocks and rollout windows; the two selection rules kept separate:
    P1 (Table XI): validation starts every 200 samples; windows at index s.
    P3 (fit_score protocol): four linspace starts; windows at s+1."""
    tr, va, te = X[:N_TR], X[N_TR:N_TR + va_len], X[N_TR + va_len:]
    if n_roll == CAP_S:
        vs = np.arange(200, len(va) - n_roll - 400, 200)
        tv = np.stack([va[s:s + n_roll] for s in vs], axis=1)
        ts = np.linspace(5, len(te) - n_roll - 5, NST).astype(int)
        tt = np.stack([te[s:s + n_roll] for s in ts], axis=1)
    else:
        vs = np.linspace(2 * K + 2, len(va) - n_roll - 3, 4).astype(int)
        tv = np.stack([va[s + 1:s + 1 + n_roll] for s in vs], axis=1)
        ts = np.linspace(2 * K + 2, len(te) - n_roll - 3, NST).astype(int)
        tt = np.stack([te[s + 1:s + 1 + n_roll] for s in ts], axis=1)
    return tr, va, te, vs, tv, ts, tt


def run(X, ccl, kind, bank, n_roll, va_len, scale_fit):
    tr, va, te, vs, tv, ts, tt = windows(X, va_len, n_roll)
    s_tr = np.std(tr, axis=0)
    ds = exp.build_node_design(tr, ccl, kind, D, K)
    banks, iil, jjl, Gs, Bs, nfa = [], [], [], [], [], []
    for i in range(N):
        Fi, ii, jj = ds[i]
        G, B = exp.gram_bank(Fi[Q0:-1], tr[Q0 + 1:, i * D:(i + 1) * D])
        banks.append(exp.solve_all(G, B, bank, mode="eig"))
        iil.append(ii); jjl.append(jj); Gs.append(G); Bs.append(B)
        nfa.append(Fi.shape[1])
        del Fi, G, B
    best, bv = None, -1.0
    for lam in bank:
        wo = [b[lam] for b in banks]
        pv = exp.rollout_multi(wo, (vs - 1), va, n_roll, ccl, iil, jjl, D, K,
                               masks=[kind] * N)
        sc = s_tr if scale_fit else None
        v = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=sc)))
        if v > bv:
            bv, best = v, lam
    wo = [core.solve_from_gram(Gs[i], Bs[i], best) for i in range(N)]
    pt = exp.rollout_multi(wo, (ts - 1), te, n_roll, ccl, iil, jjl, D, K,
                           masks=[kind] * N)
    vt = exp.vps_multi(pt, tt, 0.5)
    vr = exp.vps_multi(pt, tt, 0.5, scale=s_tr)
    return dict(F=float(np.mean(nfa)), lam=float(best), cap=n_roll,
                testS_med=float(np.median(vt)),
                trainS_med=float(np.median(vr)),
                trainS_mean=float(vr.mean()),
                trainS_q1=float(np.percentile(vr, 25)),
                trainS_q3=float(np.percentile(vr, 75)),
                capped=float(np.mean(vr >= n_roll - 1)))


def main():
    W_uniform, om = RK.net()
    W0 = net_repo()
    assert not np.array_equal(W_uniform, W0)
    # run_infer_scope_rep.kuramoto() draws omega from a fresh rng(7) WITHOUT
    # the graph draws RK.net() consumes first -- same seed, different stream.
    om_0 = OMEGA0 + np.random.default_rng(7).normal(0.0, OMEGA_SD, N)
    cc_u = [[j for j in range(N) if W_uniform[i, j] > 0] for i in range(N)]
    cc_0 = [[j for j in range(N) if W0[i, j] > 0.01] for i in range(N)]

    th_s = integrate(W_uniform, om, 16000)             # Table XI record
    th_l = integrate(W_uniform, om, 20000)             # long, fits cap 2000
    th_0 = integrate(W0, om_0, 17000, x0_seed=11)      # inferscope seed 0
    X_s, X_l, X_0 = embed(th_s), embed(th_l), embed(th_0)
    cs_s, cs_0 = cc_sets(cc_u), cc_sets(cc_0)
    print("graphs:", [len(c) for c in cc_u], "|", [len(c) for c in cc_0],
          flush=True)

    # cases: (name, record, cc, bank, cap, va_len, scale_fit)
    # scale_fit=True  -> lambda selected on fit-block-s S (run_kuramoto.fit_eval
    #                     and fit_score protocol; the published 253.0 / 572.8 /
    #                     480.8 anchors);
    # scale_fit=False -> window-std selection (r128_kur_ab4.py, the three
    #                     topology perturbations 63.0 / 90.0 / 73.0 the RL
    #                     quotes) -- Z/J must be run under this to be directly
    #                     comparable with them.
    cases = []

    def add(name, X, cc_, bank, cap, va_len, scale_fit):
        cases.append((name, X, cc_, bank, cap, va_len, scale_fit))

    add("true_P1_ab4proto", X_s, cc_u, BANK_PUB, CAP_S, 4000, False)
    add("true_P1_pubproto", X_s, cc_u, BANK_PUB, CAP_S, 4000, True)
    add("z_plus2_P1", X_s, cs_s["z"], BANK_PUB, CAP_S, 4000, False)
    add("j_minus2_P1", X_s, cs_s["j"], BANK_PUB, CAP_S, 4000, False)
    add("acng_all_P1", X_s, cs_s["acng"], BANK_PUB, CAP_S, 4000, False)
    # Q2 ladder on the same uniform graph (published selection scale)
    add("true_P2", X_s, cc_u, BANK_EXT, CAP_S, 4000, True)
    add("acng_all_P2", X_s, cs_s["acng"], BANK_EXT, CAP_S, 4000, True)
    add("true_P3", X_l, cc_u, BANK_EXT, CAP_L, 4000, True)
    add("acng_all_P3", X_l, cs_s["acng"], BANK_EXT, CAP_L, 4000, True)
    # Q2 reproduction: repository graph under the fit_score protocol
    add("true_W0_P3", X_0, cc_0, BANK_EXT, CAP_L, 3000, True)
    add("all_W0_P3", X_0, cs_0["acng"], BANK_EXT, CAP_L, 3000, True)

    out = {}
    for name, X, ccl, bank, cap, va_len, sf in cases:
        t0 = time.perf_counter()
        r = run(X, ccl, "scng", bank, cap, va_len, sf)
        r["secs"] = round(time.perf_counter() - t0, 1)
        out[name] = r
        json.dump(out, open(OUT, "w"), indent=1)
        print(f"{name:14s} F={r['F']:6.0f} lam*={r['lam']:.0e} "
              f"trainS med={r['trainS_med']:7.1f} mean={r['trainS_mean']:7.1f} "
              f"[{r['trainS_q1']:.0f},{r['trainS_q3']:.0f}] "
              f"cap={r['capped']*100:3.0f}% ({r['secs']:.0f}s)", flush=True)

    def m(k):
        return out[k]["trainS_med"]
    def mn(k):
        return out[k]["trainS_mean"]
    chk = {
        "selfcheck_true_ab4proto_must_be_244.5": m("true_P1_ab4proto"),
        "selfcheck_true_pubproto_must_be_253.0": m("true_P1_pubproto"),
        "selfcheck_acng_P1_must_be_90.0": m("acng_all_P1"),
        "selfcheck_W0_true_must_be_572.8_mean": mn("true_W0_P3"),
        "selfcheck_W0_all_must_be_480.8_mean": mn("all_W0_P3"),
        "Q1_retention_vs_ab4proto_true": {
            k: round(m(k) / m("true_P1_ab4proto"), 3)
            for k in ("z_plus2_P1", "j_minus2_P1", "acng_all_P1")},
        "Q2_retention_uniform_P1_pubproto_ref": round(
            m("acng_all_P1") / m("true_P1_pubproto"), 3),
        "Q2_retention_uniform_P2": round(m("acng_all_P2") / m("true_P2"), 3),
        "Q2_retention_uniform_P3": round(m("acng_all_P3") / m("true_P3"), 3),
        "Q2_retention_W0_P3_mean": round(mn("all_W0_P3") / mn("true_W0_P3"), 3),
    }
    out["derived"] = chk
    json.dump(out, open(OUT, "w"), indent=1)
    print("\n" + json.dumps(chk, indent=1), flush=True)


if __name__ == "__main__":
    main()
