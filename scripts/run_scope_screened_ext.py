"""Extended seeds for the cheap rows of Table XVI.

The archived screened-library run (run_scope_screened.py) covers seeds 0-2
(baseline 0-1).  Reviewers read the per-seed "true edges kept" column as a
distribution, and three draws per row cannot show whether full or partial
coverage is seed-wise or system-wise.  This driver adds seeds 3 and 4 to every
cheap lorenz-based row of the table and brings the baseline to the same count
(seeds 2, 3, 4), using the identical score loop and fit channel:

  baseline_eps0.30        seeds 2, 3, 4   (default bank, W0, eps 0.30)
  fam_diffusive           seeds 3, 4      (matched rms 0.2, nl 0)
  fam_quad_diffusive      seeds 3, 4      (matched rms 0.2, nl 1)
  fam_multiplicative      seeds 3, 4      (matched rms 0.2, nl 4)
  ba7 / dense7            seeds 3, 4      (topo record, own graph)

No archived reference exists for a new seed, so the selfcheck field is None
(honest bookkeeping: these runs define the reference for their seeds).  The
cubic p=3 row is NOT extended here -- one seed costs ~2 h at 16 555 features.

Writes results/scope_scr_ext.json; fold into the merged artifact with
collect_screened.py.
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
import run_scope_screened as Q
from run_infer_scope_rep import lorenz
from run_infer_scope_topo import record as topo_record
from run_infer_topo import ba_network, dense_network

OUT = f"{_ROOT}/results/scope_scr_ext.json"
for _a in sys.argv:
    if _a.startswith("--out="):
        OUT = _a.split("=", 1)[1]


def run_row(X, W, d, seed, tag, split, n_roll):
    """run_scope_screened.run_row without the archived-reference assert."""
    t0 = time.perf_counter()
    G = Q.gmat(X, W, d)
    cc_s = Q.cc_from_G(G)
    trn, van, ten = X[:split[0]], X[split[0]:split[1]], X[split[1]:]
    p_t = F.fit_score(trn, van, ten, F.true_cc(W), d=d, n_roll=n_roll)
    p_a = F.fit_score(trn, van, ten, F.all_cc(W), d=d, n_roll=n_roll)
    p_s = F.fit_score(trn, van, ten, cc_s, d=d, n_roll=n_roll)
    rec = dict(case=tag, seed=seed, auc=None, cov_zero=Q.cov0(G, W),
               n_screened=int(sum(len(c) for c in cc_s)),
               edges_true=int((W > 0.01).sum()),
               vps_true=p_t["vps"], vps_all=p_a["vps"], vps_screened=p_s["vps"],
               lam_s=p_s["lam"], cap_s=p_s["capped"],
               ret_scr=p_s["vps"] / max(1e-9, p_t["vps"]),
               ret_all=p_a["vps"] / max(1e-9, p_t["vps"]),
               selfcheck=None, dev_true=None, dev_all=None,
               ext="r266", secs=round(time.perf_counter() - t0, 1))
    ch = int(round(rec["cov_zero"] * rec["edges_true"]))
    print(f"{tag:22s} s{seed} NEW  true={p_t['vps']:7.1f} all={p_a['vps']:7.1f} "
          f"screened={p_s['vps']:7.1f} ({p_s['capped']*100:3.0f}%cap, lam={p_s['lam']:.0e}) "
          f"cov@0={rec['cov_zero']:.3f} kept_true={ch}/{rec['edges_true']} "
          f"scr_edges={rec['n_screened']} ret {rec['ret_scr']:.2f} | {rec['ret_all']:.2f} "
          f"[{rec['secs']}s]", flush=True)
    return rec


def main():
    out = []

    def save():
        json.dump(out, open(OUT, "w"), indent=1)

    # --- baseline: bring to five seeds ---
    for sd in (2, 3, 4):
        out.append(run_row(lorenz(0.30, seed=sd), S.W0, 3, sd,
                           "baseline_eps0.30", (10000, 13000), 2000))
        save()

    # --- coupling families at matched rms 0.2 ---
    for name, nl in (("diffusive", 0), ("quad_diffusive", 1),
                     ("multiplicative", 4)):
        eps_fix, _ = S.lorenz(matched=0.2, nl=nl)
        for sd in (3, 4):
            out.append(run_row(lorenz(eps=eps_fix, nl=nl, seed=sd), S.W0, 3,
                               sd, f"fam_{name}", (10000, 13000), 2000))
            save()

    # --- graph axis ---
    for tag, W in (("ba7", ba_network(7)), ("dense7", dense_network(7))):
        for sd in (3, 4):
            out.append(run_row(topo_record(W, seed=sd), W, 3, sd, tag,
                               (10000, 13000), 2000))
            save()

    print("\nsaved", OUT, flush=True)
    by = {}
    for r in out:
        by.setdefault(r["case"], []).append(r)
    print("--- new-seed coverage summary ---", flush=True)
    for k, v in sorted(by.items()):
        ct = [int(round(x["cov_zero"] * x["edges_true"])) for x in v]
        print(f"{k:22s} kept_true={ct}", flush=True)


if __name__ == "__main__":
    main()
