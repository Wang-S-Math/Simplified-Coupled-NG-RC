# -*- coding: utf-8 -*-
"""Is the cubic gain robust in lambda, and does it survive at N=10?"""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import sys
import numpy as np

sys.path.insert(0, _ROOT)
import run_p3 as M
from scngrc import core, exp

D, K, Q0 = M.D, M.K, M.Q0


def bank_of(N, deg, mask, tr, cc):
    Lg = core.make_lagged(tr, D, K)
    V = core.local_matrix(Lg, cc, D, K)
    bank, idxs_list, nf = [], [], []
    for i in range(N):
        idl = M.make_idx(V[i].shape[1], D * K, deg, mask)
        idxs_list.append(idl)
        F = M.design(V[i], idl)
        G = F[Q0:-1].T @ F[Q0:-1]
        B = F[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
        bank.append(M.solve_all(G, B, M.LAMS))
        nf.append(F.shape[1])
        del F, G, B
    return bank, idxs_list, float(np.mean(nf))


def test_vps(bank, idxs_list, cc, te, lam, N_ROLL=700, N_ST=20):
    ts = np.linspace(2 * K + 2, len(te) - N_ROLL - 3, N_ST).astype(int)
    tt = np.stack([te[s + 1:s + 1 + N_ROLL] for s in ts], axis=1)
    pt = M.rollout([b[lam] for b in bank], ts, te, N_ROLL, cc, idxs_list)
    v = exp.vps_multi(pt, tt, 0.5)
    return float(v.mean()), float(np.percentile(v, 25)), float(np.percentile(v, 75))


if __name__ == "__main__":
    for N in (7, 10):
        W, Xtr, Xte = exp.load_repo(N)
        cc = exp.cc_of(W)
        tr = Xtr[:10000]
        print(f"=== N={N}")
        for deg in (2, 3):
            bank, idxs_list, nf = bank_of(N, deg, "scng", tr, cc)
            row = []
            for lam in (1e-7, 1e-8, 1e-9, 1e-10):
                m, q1, q3 = test_vps(bank, idxs_list, cc, Xte, lam)
                row.append(f"1e{int(np.log10(lam))}: {m:6.1f} [{q1:.0f},{q3:.0f}]")
            print(f"  deg={deg} F={nf:6.1f}  " + "  ".join(row), flush=True)
