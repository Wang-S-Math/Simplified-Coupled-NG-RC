# -*- coding: utf-8 -*-
"""Robustness of the cubic rescue: VPS against lambda, and the conditioning of
the design at the selected penalty.

Table VIII already reports that the p=3 gain on the *diffusive* network comes
at lambda = 3.2e-10, where the local Gram matrix sits near the round-off level,
and calls the gain "observed but not numerically robust".  The cubic-coupling
rows of the new table must be judged by the same standard, so this script
evaluates the test VPS at a fixed list of penalties (no re-selection) and
records the condition number of the local Gram matrix at each.

Usage: python run_fam_cubic_lam.py <family> <deg> <mask>
       families: control | triplet | nbr3local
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

sys.path.insert(0, _ROOT)
from scngrc import core, exp
from run_p3_unified import design, make_idx, rollout, solve_all

import run_fam_cubic as R

D, K, Q0 = 3, 3, 100
# Full-decade grid over the range where a cubic fit can survive: the question
# is whether the rescue is a plateau or a spike next to a collapse, not the
# location of a maximum (run_fam_cubic.py answers that).  The cap is 800 rather
# than 2000 so that ten penalties per cell fit in a reasonable time; no entry
# in the reported range approaches either cap.
LAMS = [10.0 ** e for e in range(-6, -12, -1)]
N_ROLL, N_ST = 800, 20
OUT = os.path.join(_ROOT, "results", "families_cubic_lam.json")


def curve(tr, va, te, cc, deg, mask, cap=N_ROLL):
    tr_l = core.local_matrix(core.make_lagged(tr, D, K), cc, D, K)
    bank, idxs_list, nf, kappas = [], [], [], {}
    for i in range(len(cc)):
        Ls = D * K
        L = tr_l[i].shape[1]
        idl = make_idx(L, Ls, deg, mask)
        idxs_list.append(idl)
        F = design(tr_l[i], idl)
        G = F[Q0:-1].T @ F[Q0:-1]
        B = F[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
        ev = np.linalg.eigvalsh(G)         # ascending
        for lam in LAMS:
            # condition number of the *regularised* system G + lambda I
            kappas.setdefault(lam, []).append((ev[-1] + lam) / (ev[0] + lam))
        bank.append(solve_all(G, B, LAMS))
        nf.append(F.shape[1])
        del F, G, B
    ts = np.linspace(2 * K + 2, len(te) - cap - 3, N_ST).astype(int)
    tt = np.stack([te[s + 1:s + 1 + cap] for s in ts], axis=1)
    rows = {}
    for lam in LAMS:
        pt = rollout([b[lam] for b in bank], ts, te, cap, cc, idxs_list)
        v = np.nan_to_num(exp.vps_multi(pt, tt, 0.5), nan=0.0)
        rows[f"{lam:.1e}"] = dict(vps=float(v.mean()),
                                  med=float(np.median(v)),
                                  kap=float(np.median(kappas[lam])),
                                  diverged=bool(np.isnan(pt).any()))
        print(f"  lam={lam:.1e}  VPS={v.mean():7.1f} med={np.median(v):7.1f} "
              f"kap={np.median(kappas[lam]):.2e}"
              f"{'  DIVERGED' if np.isnan(pt).any() else ''}", flush=True)
        json.dump({"deg": deg, "mask": mask, "cap": cap,
                   "nfeat": float(np.mean(nf)), "curve": rows},
                  open(OUT + ".tmp", "w"), indent=1)
    return dict(nfeat=float(np.mean(nf)), curve=rows)


if __name__ == "__main__":
    fam, deg, mask = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    tr, va, te, cc, W, eps, ns = (R.control_split() if fam == "control"
                                  else R.split(fam))
    print(f"{fam} deg={deg} mask={mask} eps={eps:.4f}", flush=True)
    t0 = time.perf_counter()
    r = curve(tr, va, te, cc, deg, mask)
    store = json.load(open(OUT)) if os.path.exists(OUT) else {}
    store[f"{fam}_p{deg}_{mask}"] = r
    json.dump(store, open(OUT, "w"), indent=1)
    if os.path.exists(OUT + ".tmp"):
        os.remove(OUT + ".tmp")
    print(f"  F={r['nfeat']:.0f}  ({time.perf_counter()-t0:.0f}s)  wrote {OUT}",
          flush=True)
