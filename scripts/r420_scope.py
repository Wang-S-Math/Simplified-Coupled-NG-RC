# -*- coding: utf-8 -*-
"""r420: Table XIV (tab:inferscope) under the unified protocol.

Rows / records as in run_scope_screened / run_scope_zj_r274; protocol updated:
  * fitting-block rescaling already applied by lorenz()/topo_record();
  * 19-point lambda grid (F.LAMS and the cubic fit's LAMS);
  * validation starts np.arange(200, len(va)-n_roll+1, 200); test starts
    np.linspace(5, len(te)-n_roll-5, 20); alignment va[s:s+R] (baseline);
  * perturbation draws rng(42+seed) (canonical set 42,43,44), +2 non-edges /
    -2 true edges;
  * report mean and median over the 20 test starts per (case, seed, column).

Writes results/scope_r420.json.
"""
import os, sys, json, time
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_ROOT, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np
from scngrc import core, exp
import run_infer_scope as S
import run_infer_scope_final as F
from run_infer_scope_rep import lorenz
from run_infer_scope_topo import record as topo_record
from run_infer_scope_cubic_p3 import fit_score_deg, EPS_CUBIC, NL_TRIPLET
from run_infer_topo import ba_network, dense_network
from run_scope_zj_r274 import perturbed, cc_of

OUT = os.path.join(_ROOT, "results", "scope_r420.json")
SEEDS = (0, 1, 2)
DRAW_BASE = 42

CASES = [
    ("baseline_eps0.30", "lorenz", 0.30, 0),
    ("fam_diffusive", "fam", None, 0),
    ("fam_quad_diffusive", "fam", None, 1),
    ("fam_multiplicative", "fam", None, 4),
    ("fam_cubic_p3", "cubic", None, 0),
    ("ba7", "ba", None, 0),
    ("dense7", "dense", None, 0),
]


def make_record(kind, eps, nl, sd):
    if kind == "lorenz":
        return lorenz(eps, seed=sd), S.W0
    if kind == "fam":
        ep, _ = S.lorenz(matched=0.2, nl=nl)
        return lorenz(eps=ep, nl=nl, seed=sd), S.W0
    if kind == "cubic":
        return lorenz(eps=EPS_CUBIC, nl=NL_TRIPLET, seed=sd), S.W0
    W = ba_network(7) if kind == "ba" else dense_network(7)
    return topo_record(W, seed=sd), W


def fit_col(X, kind, d, n_roll, cc):
    if kind == "cubic":
        return fit_score_deg(X[:10000], X[10000:13000], X[13000:], cc, 3)
    return F.fit_score(X[:10000], X[10000:13000], X[13000:], cc, d=d,
                       n_roll=n_roll)


def main():
    out = []
    for tag, kind, eps, nl in CASES:
        for sd in SEEDS:
            t0 = time.time()
            X, W = make_record(kind, eps, nl, sd)
            rec = {"case": tag, "seed": sd, "vps": {}, "med": {}, "lam": {}}
            cols = {"scng": cc_of(W), "acng": F.all_cc(W)}
            cols["z"] = cc_of(perturbed(W, "z", DRAW_BASE + sd))
            cols["j"] = cc_of(perturbed(W, "j", DRAW_BASE + sd))
            for col, cc in cols.items():
                r = fit_col(X, kind, 3, 2000, cc)
                rec["vps"][col] = r["vps"]
                rec["med"][col] = r.get("med")
                rec["lam"][col] = r["lam"]
            rec["secs"] = round(time.time() - t0, 1)
            out.append(rec)
            print("%-20s s%d  scng=%6.1f z=%6.1f j=%6.1f acng=%6.1f  (%.0fs)" % (
                tag, sd, rec["vps"]["scng"], rec["vps"]["z"], rec["vps"]["j"],
                rec["vps"]["acng"], rec["secs"]), flush=True)
            json.dump(out, open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
