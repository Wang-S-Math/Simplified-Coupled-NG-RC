"""Screened-library (g_ij > 0) VPS for every row of Table XVIII.

Table XVIII contrasts the ground-truth library with the permissive
all-neighbour library, but no column reports what the criterion's own
selected graph is worth for forecasting.  This adds it: the deployable
zero-threshold graph ``W_hat = {g_ij > 0}`` (Sec. IV.F.1: the absolute rule
does not depend on the row maximum), fitted through each row's own fit
channel.  Every case first recomputes VPS on the true and permissive
libraries and asserts agreement with the stored artifact (<1e-6); a failing
case is flagged and excluded from the table.  ``--out=`` selects a shard
dump.  Writes results/scope_screened.json and results/scope_scr_*.json.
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
import run_infer_scope as S
import run_infer_scope_final as F
import run_scope_bank_ext as BX
from run_infer_scope_rep import lorenz, rossler
import run_infer_scope_rep as R
from run_infer_scope_topo import record as topo_record
from run_infer_topo import ba_network, dense_network
from run_kuramoto_uniform_scope import kuramoto_uniform
from run_infer_scope_cubic_p3 import fit_score_deg, EPS_CUBIC, NL_TRIPLET
from run_infer_scope_ross002_long import rossler as ross_long

OUT = f"{_ROOT}/results/scope_screened.json"
for _a in sys.argv:
    if _a.startswith("--out="):
        OUT = _a.split("=", 1)[1]


def gmat(X, W, d):
    """The Sec IV.F.1 score matrix, verbatim the loop of rep.one / topo.row."""
    N_ = W.shape[0]
    tr, va = X[:S.N_TR], X[S.N_TR:S.N_TR + S.N_VA]
    G = np.zeros((N_, N_))
    for i in range(N_):
        e0 = S.one_step_err(tr, va, i, [], S.LAM, d)
        for j in range(N_):
            if i != j:
                G[i, j] = (e0 - S.one_step_err(tr, va, i, [j], S.LAM, d)) / e0
    return G


def cc_from_G(G):
    N_ = G.shape[0]
    m = ~np.eye(N_, dtype=bool)
    return [[j for j in range(N_) if m[i, j] and G[i, j] > 0] for i in range(N_)]


def cov0(G, W):
    N_ = W.shape[0]
    m = ~np.eye(N_, dtype=bool)
    lab = (W > 0.01) & m
    return float((((G > 0) & m) & lab).sum() / max(1, lab.sum()))


def run_row(fit, X, W, d, seed, tag, split, n_roll, stored, want_t, want_a):
    t0 = time.perf_counter()
    G = gmat(X, W, d)
    cc_s = cc_from_G(G)
    trn, van, ten = X[:split[0]], X[split[0]:split[1]], X[split[1]:]
    p_t = fit(trn, van, ten, F.true_cc(W), d, n_roll)
    p_a = fit(trn, van, ten, F.all_cc(W), d, n_roll)
    p_s = fit(trn, van, ten, cc_s, d, n_roll)
    ok_t = abs(p_t["vps"] - stored[want_t]) < 1e-6
    ok_a = abs(p_a["vps"] - stored[want_a]) < 1e-6
    rec = dict(case=tag, seed=seed, auc=None, cov_zero=cov0(G, W),
               n_screened=int(sum(len(c) for c in cc_s)),
               edges_true=int(((W > 0.01)).sum()),
               vps_true=p_t["vps"], vps_all=p_a["vps"], vps_screened=p_s["vps"],
               lam_s=p_s["lam"], cap_s=p_s["capped"],
               ret_scr=p_s["vps"] / max(1e-9, p_t["vps"]),
               ret_all=p_a["vps"] / max(1e-9, p_t["vps"]),
               selfcheck=bool(ok_t and ok_a),
               dev_true=p_t["vps"] - stored[want_t],
               dev_all=p_a["vps"] - stored[want_a],
               secs=round(time.perf_counter() - t0, 1))
    flag = "OK " if rec["selfcheck"] else "MOVED!"
    print(f"{tag:22s} s{seed} {flag} true={p_t['vps']:7.1f} all={p_a['vps']:7.1f} "
          f"screened={p_s['vps']:7.1f} ({p_s['capped']*100:3.0f}%cap, lam={p_s['lam']:.0e}) "
          f"cov@0={rec['cov_zero']:.2f} scr_edges={rec['n_screened']}/{rec['edges_true']} "
          f"ret {rec['ret_scr']:.2f} | {rec['ret_all']:.2f}  [{rec['secs']}s]",
          flush=True)
    return rec


def main():
    out = []

    # Optional row filter:  --only tag1,tag2   (matched on case prefix)
    # optional seed filter: --seeds 1,2        (parallel sharding)
    only = None
    for _a in sys.argv:
        if _a.startswith("--only="):
            only = tuple(_a.split("=", 1)[1].split(","))
        elif _a == "--only":
            only = tuple(sys.argv[sys.argv.index(_a) + 1].split(","))
    seeds = None
    for _a in sys.argv:
        if _a.startswith("--seeds="):
            seeds = set(int(x) for x in _a.split("=", 1)[1].split(","))

    def skip(tag):
        return only is not None and not any(tag.startswith(o) for o in only)

    def sd_ok(sd):
        return seeds is None or sd in seeds

    def save():
        json.dump(out, open(OUT, "w"), indent=1)

    def f_std(tr, va, te, cc, d, n_roll):
        return F.fit_score(tr, va, te, cc, d=d, n_roll=n_roll)

    rep = {(r["case"], r["seed"]): r for r in json.load(open(f"{_ROOT}/results/infer_scope_rep.json"))}
    kur_u = {(r["case"], r["seed"]): r for r in json.load(open(f"{_ROOT}/results/infer_scope_kuro_uniform.json"))}
    ross = {(r["case"], r["seed"]): r for r in json.load(open(f"{_ROOT}/results/infer_scope_ross002_long.json"))}
    cub3 = {(r["case"], r["seed"]): r for r in json.load(open(f"{_ROOT}/results/infer_scope_cubic_p3.json"))}
    topo = {(r["case"], r["seed"]): r for r in json.load(open(f"{_ROOT}/results/infer_scope_topo.json"))}

    # --- baseline (2 seeds, default bank) ---
    for sd in (0, 1):
        if skip("baseline"):
            break
        if not sd_ok(sd):
            continue
        st = rep[("lorenz_eps0.30", sd)]
        out.append(run_row(f_std, lorenz(0.30, seed=sd), S.W0, 3, sd,
                           "baseline_eps0.30", (10000, 13000), 2000, st,
                           "vps_true", "vps_all"))
        save()

    # --- coupling families, matched rms 0.2 (cubic handled at p=2 later if ever needed) ---
    for name, nl in (("diffusive", 0), ("quad_diffusive", 1),
                     ("multiplicative", 4), ("saturating_tanh", 7)):
        if skip("fam_" + name):
            continue
        eps_fix, _ = S.lorenz(matched=0.2, nl=nl)
        for sd in (0, 1, 2):
            if not sd_ok(sd):
                continue
            st = rep[(f"fam_{name}", sd)]
            out.append(run_row(f_std, lorenz(eps=eps_fix, nl=nl, seed=sd), S.W0, 3,
                               sd, f"fam_{name}", (10000, 13000), 2000, st,
                               "vps_true", "vps_all"))
            save()

    # --- Kuramoto on the uniform graph, extended penalty bank ---
    orig = F.LAMS
    F.LAMS = BX.BANK_EXT
    try:
        for sd in (0, 1, 2):
            if skip("kuramoto"):
                break
            if not sd_ok(sd):
                continue
            st = kur_u[("kuramoto_uniform", sd)]
            E, Wg, rk = kuramoto_uniform(seed=11 + sd)
            out.append(run_row(f_std, E, Wg, 2, sd, "kuramoto_uniform",
                               (10000, 13000), 2000, st, "vps_true", "vps_all"))
            save()
    finally:
        F.LAMS = orig

    # --- cubic family at library degree three (E8q channel) ---
    def f_p3(tr, va, te, cc, d, n_roll):
        return fit_score_deg(tr, va, te, cc, 3)
    for sd in (0, 1, 2):
        if skip("fam_cubic"):
            break
        if not sd_ok(sd):
            continue
        st = cub3[("fam_cubic_p3", sd)]
        X = lorenz(eps=EPS_CUBIC, nl=NL_TRIPLET, seed=sd)
        out.append(run_row(f_p3, X, S.W0, 3, sd, "fam_cubic_p3",
                           (10000, 13000), 2000, st, "vps_true", "vps_all"))
        save()

    # --- Rossler eps=0.02 long records (E8r protocol: 6000 rollout, 17000 split) ---
    # E8r's own generator integrates 100 000 steps -- NOT rep.rossler's 40 000.
    for sd in (0, 1, 2):
        if skip("rossler"):
            break
        if not sd_ok(sd):
            continue
        st = ross[("rossler_eps0.02_long", sd)]
        out.append(run_row(f_std, ross_long(sd), S.W0, 3, sd, "rossler_eps0.02_long",
                           (10000, 17000), 6000, st, "vps_true", "vps_all"))
        save()

    # --- graph axis: BA and dense at N=7 ---
    for tag, W in (("ba7", ba_network(7)), ("dense7", dense_network(7))):
        if skip(tag):
            continue
        for sd in (0, 1, 2):
            if not sd_ok(sd):
                continue
            st = topo[(tag, sd)]
            out.append(run_row(f_std, topo_record(W, seed=sd), W, 3, sd, tag,
                               (10000, 13000), 2000, st, "vps_true", "vps_all"))
            save()

    bad = [r for r in out if not r["selfcheck"]]
    print(f"\nselfchecks: {len(out)} rows, {len(bad)} moved", flush=True)
    by = {}
    for r in out:
        by.setdefault(r["case"], []).append(r)
    print("\n--- per-row screened retention (min..max over seeds) ---", flush=True)
    for k, v in by.items():
        rs = [x["ret_scr"] for x in v]
        print(f"{k:22s} scr {min(rs):.2f}-{max(rs):.2f}   "
              f"vps {min(x['vps_screened'] for x in v):6.1f}-"
              f"{max(x['vps_screened'] for x in v):6.1f}   "
              f"selfcheck {'OK' if all(x['selfcheck'] for x in v) else 'FAILED'}",
              flush=True)
    out.append(dict(selfchecks="OK" if not bad else str([(r['case'], r['seed']) for r in bad])))
    save()
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()
