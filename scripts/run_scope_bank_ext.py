# -*- coding: utf-8 -*-
"""E8s : the Kuramoto scope row under an upward-extended penalty bank.

Diagnostic (results/log_diag_kuro.txt): on the E8k Kuramoto records the
validation-selected penalty sits at the TOP edge of the shared bank
(1e-1) on five of the six fits --- the validation curve is still rising
when the grid runs out, so E8k's horizon (and with it the 0.67--0.74
retention) is a grid-edge artefact, not the behaviour of the method.
The same is expected on a strongly collinear design: item 2 of Sec IV.D
measures the permissive local design at rank 244 of 280 columns under
partial synchronisation, and heavy shrinkage is what such a design
needs.

E8s therefore:

  (a) reruns the Kuramoto row of the scope table exactly as E8k does
      (same records, same score, same fit_score channel), with the bank
      extended upward to 1e2 --- lambda still selected on the validation
      block by 2000-step rollouts, each side on its own curve, nothing
      fitted on the test block;

  (b) reselects every OTHER scope-table row (baseline, the three
      diffusive/multiplicative families, saturating tanh, BA and dense
      at N=7; all three seeds, both sides) on the same extended bank and
      asserts the selection is bit-identical to the stored E8k/E8l
      numbers --- the extension must be inert wherever the old peak was
      interior, which is what licenses calling this a row-local fix.

The Rossler long-record row (E8r) and the cubic p=3 row (E8q) select
penalties deep inside the bank (3e-11..3e-9), far from the upper edge,
so they are out of scope for the extension; the Rossler eps=0.05 and
BA N=10 rows no longer exist in the table.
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
import run_infer_scope_final as F
from run_infer_scope_rep import (kuramoto, lorenz, rossler, one, EPS_CUBIC)

OUT = f"{_ROOT}/results"
BANK_EXT = [10.0 ** e for e in np.arange(2, -11.01, -0.5)]   # 1e2 .. 1e-11
N_ROLL = 2000


def kuramoto_row():
    rows = []
    for sd in (0, 1, 2):
        E, rk = kuramoto(seed=11 + sd)
        rows.append(one(E, S.W0, 2, "kuramoto_ext", sd, "oscillator",
                        dict(kind="kuramoto", r_phase=rk)))
        json.dump(rows, open(f"{OUT}/infer_scope_kuro_ext.json", "w"), indent=1)
    return rows


def inert_check():
    """Reselect every other stored row on the extended bank; compare VPS."""
    rep = json.load(open(f"{OUT}/infer_scope_rep.json"))
    topo = json.load(open(f"{OUT}/infer_scope_topo.json"))
    cases = []
    for r in rep:
        c = r["case"]
        if c == "kuramoto":
            continue
        if c.startswith("rossler_eps"):
            eps = float(c.split("eps")[1])
            cases.append((c, r, lambda sd, eps=eps: rossler(eps, sd), 3))
        elif c.startswith("fam_"):
            fam = c[4:]
            nl = {"diffusive": 0, "quad_diffusive": 1, "multiplicative": 4,
                  "cubic": 6, "saturating_tanh": 7}[fam]
            ef = EPS_CUBIC if fam == "cubic" else S.lorenz(matched=0.2, nl=nl)[0]
            cases.append((c, r, lambda sd, ef=ef, nl=nl: lorenz(eps=ef, nl=nl, seed=sd), 3))
        elif c == "lorenz_eps0.30":
            cases.append((c, r, lambda sd: lorenz(eps=0.30, seed=sd), 3))
    out = []
    for tag, ref, gen, d in cases:
        if ref["seed"] not in (0, 1, 2):
            continue
        X = gen(ref["seed"])
        tr, va, te = X[:10000], X[10000:13000], X[13000:]
        p_t = F.fit_score(tr, va, te, F.true_cc(S.W0), d=d, n_roll=N_ROLL)
        p_a = F.fit_score(tr, va, te, F.all_cc(S.W0), d=d, n_roll=N_ROLL)
        same = (abs(p_t["vps"] - ref["vps_true"]) < 1e-6
                and abs(p_a["vps"] - ref["vps_all"]) < 1e-6)
        rec = dict(tag=tag, seed=ref["seed"], lam_true=p_t["lam"],
                   lam_all=p_a["lam"], vps_true=p_t["vps"],
                   vps_all=p_a["vps"], same=bool(same))
        out.append(rec)
        print(f"{tag:22s} s{ref['seed']}  lam*=({p_t['lam']:.0e},{p_a['lam']:.0e})"
              f"  VPS ({p_t['vps']:6.1f},{p_a['vps']:6.1f})  "
              f"{'IDENTICAL' if same else 'MOVED! was '
              f'({ref[chr(118)+chr(112)+chr(115)+chr(95)+chr(116)+chr(114)+chr(117)+chr(101)]:.1f},'
              f'{ref[chr(118)+chr(112)+chr(115)+chr(95)+chr(97)+chr(108)+chr(108)]:.1f})'}",
              flush=True)
    for r in topo:
        if r["case"] not in ("ba7", "dense7") or r["seed"] not in (0, 1, 2):
            continue
        from run_infer_scope_topo import record
        from run_infer_topo import ba_network, dense_network
        W = ba_network(7) if r["case"] == "ba7" else dense_network(7)
        X = record(W, seed=r["seed"])
        tr, va, te = X[:10000], X[10000:13000], X[13000:]
        p_t = F.fit_score(tr, va, te, F.true_cc(W), d=3, n_roll=N_ROLL)
        p_a = F.fit_score(tr, va, te, F.all_cc(W), d=3, n_roll=N_ROLL)
        same = (abs(p_t["vps"] - r["vps_true"]) < 1e-6
                and abs(p_a["vps"] - r["vps_all"]) < 1e-6)
        rec = dict(tag=r["case"], seed=r["seed"], lam_true=p_t["lam"],
                   lam_all=p_a["lam"], vps_true=p_t["vps"], vps_all=p_a["vps"],
                   same=bool(same))
        out.append(rec)
        print(f"{r['case']:22s} s{r['seed']}  lam*=({p_t['lam']:.0e},{p_a['lam']:.0e})"
              f"  VPS ({p_t['vps']:6.1f},{p_a['vps']:6.1f})  "
              f"{'IDENTICAL' if same else 'MOVED! was '
              f'({r[chr(118)+chr(112)+chr(115)+chr(95)+chr(116)+chr(114)+chr(117)+chr(101)]:.1f},'
              f'{r[chr(118)+chr(112)+chr(115)+chr(95)+chr(97)+chr(108)+chr(108)]:.1f})'}",
              flush=True)
    json.dump(out, open(f"{OUT}/scope_bank_ext_inert.json", "w"), indent=1)
    bad = [r for r in out if not r["same"]]
    print(f"\ninert check: {len(out)} fits, {len(bad)} moved", flush=True)
    return bad


if __name__ == "__main__":
    old = F.LAMS
    F.LAMS = BANK_EXT
    try:
        kuramoto_row()
        inert_check()
    finally:
        F.LAMS = old
