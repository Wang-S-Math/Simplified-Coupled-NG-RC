# -*- coding: utf-8 -*-
"""r274 : threshold-free ZCNG/JCNG perturbation for every row of the scope table.

Table 16 (tab:inferscope) currently carries a "VPS tau=0" column obtained by
applying the absolute rule g_ij >= tau of Eq. (20) at tau = 0.  This driver
replaces that threshold-rule column with a purely constructive comparison that
uses no score and no threshold at all:

  SCNG : the TRUE graph of the row            (already the "VPS true" column)
  ZCNG : true graph + 2 uniformly drawn non-edges   (redundant candidates)
  JCNG : true graph - 2 uniformly drawn true edges  (missing in-neighbours)

Construction follows the main ablation and r128_kur_ab4 / run_zj_table_r274:
uniform sampling without replacement of 2 ordered pairs from the free set
(add) or the true-edge set (drop); one draw per (row, seed), rng seed
2740 + seed, so the five data seeds of a row get draws 2740..2744.

The fit channel is each row's own: F.fit_score (penalty bank with window
scaling, lambda selected on four validation rollouts, VPS = mean over twenty
test starts, cap 2000) for the lorenz/graph rows and
run_infer_scope_cubic_p3.fit_score_deg(...,3) for the cubic p=3 row -- exactly
the routines that produced results/scope_screened_merged.json.  Every (row,
seed) first refits the TRUE library and checks against that archived artifact
(<1e-6 on the r200 seeds, honest dev reported for the r266 seeds), so the
SCNG/ZCNG/JCNG triple of a seed comes from one identical protocol.

Usage:
    python run_scope_zj_r274.py                     # every row, every seed
    python run_scope_zj_r274.py --rows=ba7,dense7   # row sharding (parallel)
    python run_scope_zj_r274.py --rows=fam_cubic_p3 --seeds=1
Writes results/scope_zj_<tag>.json shards (one per invocation), merged later.
"""
from __future__ import annotations

# --- repository layout -------------------------------------------------------
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import json
import sys
import time

import numpy as np

HERE = _os.path.dirname(_os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_infer_scope as S
import run_infer_scope_final as F
from run_infer_scope_rep import lorenz
from run_infer_scope_topo import record as topo_record
from run_infer_topo import ba_network, dense_network
from run_infer_scope_cubic_p3 import fit_score_deg, EPS_CUBIC, NL_TRIPLET

MERGED = f"{_ROOT}/results/scope_screened_merged.json"
DRAW_BASE = 2740

# row definitions: seeds 0-2 come from run_scope_screened (r200, assert-backed),
# seeds 3-4 from run_scope_screened_ext (r266); the cubic row has seeds 0-2.
ROWS = {
    "baseline_eps0.30": dict(kind="lorenz", eps=0.30, nl=0, W="W0",
                             d=3, n_roll=2000, seeds=(0, 1, 2, 3, 4)),
    "fam_diffusive": dict(kind="fam", nl=0, W="W0", d=3, n_roll=2000,
                          seeds=(0, 1, 2, 3, 4)),
    "fam_quad_diffusive": dict(kind="fam", nl=1, W="W0", d=3, n_roll=2000,
                               seeds=(0, 1, 2, 3, 4)),
    "fam_multiplicative": dict(kind="fam", nl=4, W="W0", d=3, n_roll=2000,
                               seeds=(0, 1, 2, 3, 4)),
    "fam_cubic_p3": dict(kind="cubic", W="W0", d=3, seeds=(0, 1, 2)),
    "ba7": dict(kind="topo", net="ba", d=3, n_roll=2000,
                seeds=(0, 1, 2, 3, 4)),
    "dense7": dict(kind="topo", net="dense", d=3, n_roll=2000,
                   seeds=(0, 1, 2, 3, 4)),
}


def record_for(case, sd):
    """Exactly the case construction of run_scope_screened[_ext]."""
    r = ROWS[case]
    if r["kind"] == "lorenz":
        return lorenz(r["eps"], seed=sd), S.W0
    if r["kind"] == "fam":
        eps_fix, _ = S.lorenz(matched=0.2, nl=r["nl"])
        return lorenz(eps=eps_fix, nl=r["nl"], seed=sd), S.W0
    if r["kind"] == "cubic":
        return lorenz(eps=EPS_CUBIC, nl=NL_TRIPLET, seed=sd), S.W0
    W = ba_network(7) if r["net"] == "ba" else dense_network(7)
    return topo_record(W, seed=sd), W


def fit_for(case):
    """The row's archived fit channel: (tr, va, te, cc) -> dict(vps=...)."""
    r = ROWS[case]
    if r["kind"] == "cubic":
        return lambda tr, va, te, cc: fit_score_deg(tr, va, te, cc, 3)
    return lambda tr, va, te, cc: F.fit_score(tr, va, te, cc, d=r["d"],
                                              n_roll=r["n_roll"])


def perturbed(Wtrue, mode, seed):
    """+2 random non-edges (z) or -2 random true edges (j); 0/1 matrix."""
    W = (Wtrue > 0.01).astype(float)
    n = W.shape[0]
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(n) for j in range(n) if W[i, j] > 0]
    free = [(i, j) for i in range(n) for j in range(n)
            if j != i and W[i, j] == 0]
    pool = free if mode == "z" else edges
    assert len(pool) >= 2
    for k in rng.choice(len(pool), 2, replace=False):
        i, j = pool[k]
        W[i, j] = 1.0 if mode == "z" else 0.0
    return W


def cc_of(W):
    return [list(np.nonzero(W[i] > 0.01)[0]) for i in range(W.shape[0])]


def main():
    only = None
    seeds = None
    out_path = None
    for _a in sys.argv:
        if _a.startswith("--rows="):
            only = tuple(_a.split("=", 1)[1].split(","))
        elif _a.startswith("--seeds="):
            seeds = set(int(x) for x in _a.split("=", 1)[1].split(","))
        elif _a.startswith("--out="):
            out_path = _a.split("=", 1)[1]
    if out_path is None:
        tag = "-".join(only) if only else "all"
        if seeds is not None:
            tag += "-s" + "-".join(map(str, sorted(seeds)))
        out_path = f"{_ROOT}/results/scope_zj_{tag}.json"

    ref = {}
    for r in json.load(open(MERGED)):
        if isinstance(r, dict) and "case" in r:
            ref[(r["case"], r["seed"])] = r

    out = []

    def save():
        json.dump(out, open(out_path, "w"), indent=1)

    for case in ROWS:
        if only is not None and case not in only:
            continue
        fit = fit_for(case)
        for sd in ROWS[case]["seeds"]:
            if seeds is not None and sd not in seeds:
                continue
            X, W = record_for(case, sd)
            trn, van, ten = X[:10000], X[10000:13000], X[13000:]
            base = ref.get((case, sd))
            t0 = time.perf_counter()
            p_t = fit(trn, van, ten, cc_of(W))
            dev = None if base is None else p_t["vps"] - base["vps_true"]
            rec_t = dict(case=case, seed=sd, mode="scng", draw_seed=None,
                         edges=int((W > 0.01).sum()), nfeat=p_t["nfeat"],
                         lam=p_t["lam"], capped=p_t["capped"],
                         vps=p_t["vps"], ref=base["vps_true"] if base else None,
                         dev=dev, secs=round(time.perf_counter() - t0, 1))
            out.append(rec_t)
            save()
            # seeds 0-2 (run_scope_screened, r200) reproduce the archived
            # vps_true to the last digit; seeds 3-4 (run_scope_screened_ext,
            # r266) define their own reference (selfcheck None) and only round
            # to it, so a sub-0.1 last-digit difference is expected there.  A
            # deviation beyond 0.5 would mean the protocol itself moved.
            strict = sd <= 2
            flag = "OK" if (dev is None or abs(dev) < 1e-6) else \
                   ("MOVED!" if strict else "r266-round")
            print(f"{case:22s} s{sd} SCNG {flag} vps={p_t['vps']:8.1f} "
                  f"(ref={rec_t['ref']}) dev={dev} lam={p_t['lam']:.0e} "
                  f"[{rec_t['secs']}s]", flush=True)
            if dev is not None and abs(dev) >= 0.5:
                print(f"  note: {case} s{sd} moved by {dev:+.2f} vs pre-S archive", flush=True)
            dk = DRAW_BASE + sd
            for mode in ("z", "j"):
                Wp = perturbed(W, mode, dk)
                assert int((Wp > 0).sum()) == rec_t["edges"] + (2 if mode == "z" else -2)
                t0 = time.perf_counter()
                p = fit(trn, van, ten, cc_of(Wp))
                rec = dict(case=case, seed=sd, mode=mode, draw_seed=dk,
                           edges=int((Wp > 0).sum()), nfeat=p["nfeat"],
                           lam=p["lam"], capped=p["capped"], vps=p["vps"],
                           ret=p["vps"] / max(1e-9, p_t["vps"]),
                           secs=round(time.perf_counter() - t0, 1))
                out.append(rec)
                save()
                print(f"{case:22s} s{sd} {mode.upper()}  vps={p['vps']:8.1f} "
                      f"ret={rec['ret']:.3f} lam={p['lam']:.0e} "
                      f"({rec['capped']*100:3.0f}%cap) [{rec['secs']}s]",
                      flush=True)

    print("\nsaved", out_path, flush=True)
    by = {}
    for r in out:
        by.setdefault((r["case"], r["seed"]), {})[r["mode"]] = r["vps"]
    for (c, s), v in sorted(by.items()):
        print(f"{c:22s} s{s} scng={v.get('scng', float('nan')):8.1f} "
              f"z={v.get('z', float('nan')):8.1f} "
              f"j={v.get('j', float('nan')):8.1f}", flush=True)


if __name__ == "__main__":
    main()
