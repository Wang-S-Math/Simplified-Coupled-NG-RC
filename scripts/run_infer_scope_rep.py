# -*- coding: utf-8 -*-
"""E8k : replicate run for the scope question, with the horizon cap removed.

E8i showed two things that a single draw cannot separate from noise:

  * several horizons sit on the rollout cap (40-75% of starts reach it on the
    coherent rows), which flattens the ratio between the true-graph and the
    permissive library toward one by construction;
  * a single trajectory per system gives one AUC, and the paper already says
    an AUC is a property of the particular graph, so one number per system
    cannot distinguish "this system ranks poorly" from "this draw ranks
    poorly".

Here every case is run over three integration seeds, and every horizon is
rolled out to 2 000 steps, long enough that no row is cap-bound on either
side of the ratio (the cap is reported so this can be checked).  The cubic
family is generated at the coupling constant printed in Table VIII so its row
is the same dataset as the table's.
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
from run_infer_scope_final import fit_score, order_param, true_cc, all_cc

OUT = f"{_ROOT}/results"
SEEDS = (0, 1, 2)
N_ROLL = 2000
EPS_CUBIC = 0.00436                 # the value printed in Table VIII


def lorenz(eps=0.30, nl=0, seed=0):
    X = core.integrate(S.W0, eps=eps, dt=0.01, nsteps=40000, nl=nl,
                       dt_int=0.005, transient=40.0, seed=seed)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::2]
    return X / np.ceil(X[:10000].max() + 1)   # r420: fitting-block scalar


def rossler(eps, seed=0):
    X = core.integrate(S.W0, eps=eps, dt=0.01, nsteps=40000, kind="rossler",
                       dt_int=0.0025, transient=40.0, seed=seed)
    if np.isnan(X).any():
        X = X[:int(np.argmax(np.isnan(X[:, 0]))) - 1]
    X = X[::2]
    return X / np.ceil(X[:10000].max() + 1)   # r420: fitting-block scalar


def kuramoto(every=20, n_store=17000, seed=11):
    rng = np.random.default_rng(7)
    om = S.KURO_OM + rng.normal(0.0, S.KURO_SD, S.N)

    def rhs(y):
        d = y[None, :] - y[:, None]
        return om + S.KURO_EPS * (S.W0 * np.sin(d)).sum(1)

    def step(y):
        k1 = rhs(y); k2 = rhs(y + .5 * S.DT_INT * k1)
        k3 = rhs(y + .5 * S.DT_INT * k2); k4 = rhs(y + S.DT_INT * k3)
        return y + S.DT_INT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    x = np.random.default_rng(seed).uniform(0, 2 * np.pi, S.N)
    for _ in range(2000):
        x = step(x)
    th = np.empty((n_store, S.N))
    for t in range(n_store):
        for _ in range(every):
            x = step(x)
        th[t] = x
    E = np.empty((n_store, 2 * S.N))
    E[:, 0::2], E[:, 1::2] = np.sin(th), np.cos(th)
    r = float(np.mean(np.abs(np.exp(1j * th).mean(1))))
    return E, r


def one(X, W, d, tag, seed, axis, extra=None):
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
    a = S.auc(G[m], (W > 0.01)[m])
    pred = (G > 0) & m
    cov = float((pred & lab).sum() / max(1, lab.sum()))
    trn, van, ten = X[:10000], X[10000:13000], X[13000:]
    p_t = fit_score(trn, van, ten, true_cc(W), d=d, n_roll=N_ROLL)
    p_a = fit_score(trn, van, ten, all_cc(W), d=d, n_roll=N_ROLL)
    rec = dict(case=tag, axis=axis, seed=seed, auc=a, cov_at_zero=cov,
               r=order_param(X, d), vps_true=p_t["vps"], vps_all=p_a["vps"],
               cap_true=p_t["capped"], cap_all=p_a["capped"],
               ratio=p_a["vps"] / max(1e-9, p_t["vps"]),
               **(extra or {}))
    print(f"{tag:20s} s{seed} AUC={a:5.3f} r={rec['r']:4.2f} cov={cov:4.2f} "
          f"VPS true={p_t['vps']:6.1f}({p_t['capped']*100:3.0f}%) "
          f"all={p_a['vps']:6.1f}({p_a['capped']*100:3.0f}%) "
          f"ratio={rec['ratio']:.2f}", flush=True)
    return rec


if __name__ == "__main__":
    import os
    rows = []
    print('--- Rossler network, three records per coupling ---', flush=True)
    for eps in (0.02, 0.05):
        for sd in SEEDS:
            rows.append(one(rossler(eps, sd), S.W0, 3, f"rossler_eps{eps}", sd,
                            "oscillator", dict(kind="rossler", eps=eps)))

    print("--- coupling families of Table VIII, matched rms strength 0.2 ---",
          flush=True)
    for name, nl, eps_fix in (("diffusive", 0, None), ("quad_diffusive", 1, None),
                              ("multiplicative", 4, None), ("cubic", 6, EPS_CUBIC),
                              ("saturating_tanh", 7, None)):
        if eps_fix is None:
            eps_fix, _ = S.lorenz(matched=0.2, nl=nl)
        for sd in SEEDS:
            rows.append(one(lorenz(eps=eps_fix, nl=nl, seed=sd), S.W0, 3,
                            f"fam_{name}", sd, "coupling",
                            dict(family=name, eps=eps_fix)))

    print("--- Kuramoto, (sin,cos), d = 2 ---", flush=True)
    for sd in SEEDS:
        Ek, rk = kuramoto(seed=11 + sd)
        rows.append(one(Ek, S.W0, 2, "kuramoto", sd, "oscillator",
                        dict(kind="kuramoto", r_phase=rk)))

    print("--- baseline control (the paper's regime) ---", flush=True)
    for sd in SEEDS[:2]:
        rows.append(one(lorenz(0.30, seed=sd), S.W0, 3, "lorenz_eps0.30", sd,
                        "control", dict(eps=0.30)))

    json.dump(rows, open(f"{OUT}/infer_scope_rep.json", "w"), indent=1)

    print("\n--- summary over seeds (min..max) ---", flush=True)
    by = {}
    for r in rows:
        by.setdefault(r["case"], []).append(r)
    for k, v in by.items():
        au = [x["auc"] for x in v]
        ra = [x["ratio"] for x in v]
        print(f"{k:22s} AUC {min(au):.2f}-{max(au):.2f} (mean {np.mean(au):.2f})  "
              f"ratio {min(ra):.2f}-{max(ra):.2f}  "
              f"capped true {max(x['cap_true'] for x in v)*100:.0f}%")
