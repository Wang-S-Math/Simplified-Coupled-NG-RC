# -*- coding: utf-8 -*-
"""Polynomial degree p=2 vs p=3 on the N=7 Lorenz baseline: cap-extension check
from the 600-step baseline test cap to a 1,000-step window (Table V and Fig. 4 /
fig08_p2p3.pdf).

Unified fitting-block input rescaling (Sec. III.B), common validation starts
on a 1,000-step validation window (15 starts; the 600-step baseline window
reached its length limit for several small penalties, so the validation
window is extended to match the test window and every validation rollout
crosses inside it), 20 held-out test starts, 19-point half-decade penalty
grid, and the validation-selected penalty of the same run used for the
reported statistics.  The last two test starts keep the 600-step baseline
window (the truncated reference block offers no more samples) and cross
inside it.  Rollout calls pass (starts - 1) so that the first predicted
frame matches the first reference frame (Eq. 13).

Run single-threaded (deterministic; the small-penalty region of the Gram
matrix is ill-conditioned and multi-threaded BLAS shifts the validation
argmax within the flat tail of the curve):
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        python scripts/run_p2p3_cap1000.py
"""
import os as _os
import sys as _sys

_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import json
import numpy as np
from scngrc import core, exp
import run_p3 as P

D, K, Q0 = 3, 3, 100
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]
N_TR = 10000
N_VAL_CAP = 1000   # validation window (extended from the 600-step baseline)
N_TAIL = 600       # window of the last two test starts (baseline, no more samples)
N_TEST_CAP = 1000
N_ST = 20


def main():
    W, Xtr, Xte = exp.load_repo(7)
    cc = exp.cc_of(W)
    tr, va = Xtr[:N_TR], Xtr[N_TR:]
    vs = np.arange(200, len(va) - N_VAL_CAP + 1, 200)       # 15 starts, 1,000-step window
    # same 20 baseline test starts; the last two have <1,000 steps available
    ts = np.linspace(5, len(Xte) - N_TAIL - 5, N_ST).astype(int)
    n18 = int((ts + N_TEST_CAP <= len(Xte)).sum())
    tv = np.stack([va[s:s + N_VAL_CAP] for s in vs], axis=1)
    tt18 = np.stack([Xte[s:s + N_TEST_CAP] for s in ts[:n18]], axis=1)
    tt_tail = np.stack([Xte[s:s + N_TAIL] for s in ts[n18:]], axis=1)
    S = np.std(tr, axis=0)                                  # fitting-block normaliser
    Lg = core.make_lagged(tr, D, K)
    Vm = core.local_matrix(Lg, cc, D, K)

    def test_vps(wo, idl_all):
        # starts - 1 so out[0] = u_hat(starts), matching tt[0] = u(starts)
        pr18 = P.rollout(wo, ts[:n18] - 1, Xte, N_TEST_CAP, cc, idl_all)
        v18 = exp.vps_multi(pr18, tt18, 0.5, scale=S)
        pr_tail = P.rollout(wo, ts[n18:] - 1, Xte, N_TAIL, cc, idl_all)
        v_tail = exp.vps_multi(pr_tail, tt_tail, 0.5, scale=S)
        return np.concatenate([v18, v_tail])

    res = {}
    for deg in (2, 3):
        bank, nf, idl_all = [], [], []
        for i in range(7):
            idl = P.make_idx(Vm[i].shape[1], D * K, deg, "scng")
            idl_all.append(idl)
            F = P.design(Vm[i], idl)
            G = F[Q0:-1].T @ F[Q0:-1]
            B = F[Q0:-1].T @ tr[Q0 + 1:, i * D:(i + 1) * D]
            sol = exp.solve_all(G, B, LAMS, mode="eig")
            bank.append({lam: np.ascontiguousarray(Ws.T) for lam, Ws in sol.items()})
            nf.append(F.shape[1])
            del F, G, B
        best, bv = None, -1.0
        curve, vcurve = [], []
        for lam in LAMS:
            wo = [b[lam] for b in bank]
            pv = P.rollout(wo, vs - 1, va, N_VAL_CAP, cc, idl_all)
            vv = float(np.mean(exp.vps_multi(pv, tv, 0.5, scale=S)))
            if vv > bv:
                bv, best = vv, lam
            v = test_vps(wo, idl_all)
            curve.append(round(float(np.median(v)), 1))
            vcurve.append(round(vv, 1))

        # Table V statistics: the validation-selected penalty of this run
        # (no fixed legacy penalty), with the 600-step baseline extended to
        # 1,000 steps only where additional reference samples are available.
        def stats(lam):
            wo = [b[lam] for b in bank]
            v = test_vps(wo, idl_all)
            return dict(lam=lam,
                        med=float(np.median(v)),
                        q1=float(np.percentile(v, 25)),
                        q3=float(np.percentile(v, 75)),
                        mean=float(np.mean(v)),
                        n_at_600=int((v >= N_TAIL).sum()),
                        n_at_1000=int((v >= N_TEST_CAP).sum()),
                        vps_list=[float(x) for x in v])

        s = stats(best)
        # r481: the last two test starts roll out only N_TAIL = 600 steps
        # (their window ends at the record end), so a cap hit must be judged
        # against each start's own window, not against the global 1 000.
        windows = np.where(ts + N_TEST_CAP <= len(Xte), N_TEST_CAP, N_TAIL)
        n_at_cap = int(np.sum(np.asarray(s["vps_list"]) >= windows))
        res[str(deg)] = dict(
            nfeat=float(np.mean(nf)), lam_best=best, val_best=bv,
            selected=s,
            fixed_med=s["med"], fixed_q1=s["q1"], fixed_q3=s["q3"],
            n_at_cap=n_at_cap,
            curve=curve, val_curve=vcurve,
        )
        print(f"p={deg} F={np.mean(nf):.1f} lam_best={best:.2e} val={bv:.1f} "
              f"med={s['med']:.1f} [{s['q1']:.2f},{s['q3']:.2f}] "
              f"cap600={s['n_at_600']} cap1000={s['n_at_1000']}", flush=True)
    out_dir = _os.path.join(_ROOT, "results")
    with open(_os.path.join(out_dir, "p2p3_cap1000.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(_os.path.join(out_dir, "p2p3_curves.json"), "w") as f:
        json.dump({k: dict(nfeat=v["nfeat"], vps=v["curve"]) for k, v in res.items()},
                  f, indent=1)
    print("wrote results/p2p3_cap1000.json and results/p2p3_curves.json")


if __name__ == "__main__":
    main()
