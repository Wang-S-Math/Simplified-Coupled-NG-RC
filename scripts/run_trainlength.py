# -*- coding: utf-8 -*-
"""E9d : how the horizon depends on the NUMBER of training samples.

The robustness section varies the training WINDOW (which part of the record)
and the network realisation; the complementary question is:
how does the method degrade when the training record is merely SHORTER?
Run the main protocol of tab:ablation on N=7 SCNG-RC with the fit block cut
to n_train in {2000, 5000, 10000} (the stored value), validation and test
slices unchanged, penalty selected on the same validation rollout, VPS the
median over the same 20 test starts under the 600-step cap.
Writes results/trainlength_n7.json.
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
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import sys, json, time
import numpy as np

sys.path.insert(0, _ROOT)
from scngrc import core, exp

D, K, Q0 = 3, 3, 100
N, MASK = 7, "scng"
N_ROLL, N_ST = 600, 20
LAMS = [10.0 ** e for e in np.arange(-1, -10.01, -0.5)]
NS = (2000, 5000, 10000)
OUT = os.path.join(_ROOT, "results")

W, Xtr, Xte = exp.load_repo(N)
# r472: each truncated fitting block determines its own rescaling scalar
# C = ceil(max(fitting block) + 1); validation and test use the same C.
_raw = np.load(os.path.join(exp.REPO, "data", f"llzc{N}.npz"))["arr_1"][::2]
C0 = float(np.ceil(np.max(_raw[1000:11000]) + 1.0))
cc = exp.cc_of(W)
va = Xtr[10000:]                       # validation slice as in the main protocol
vs = np.arange(200, len(va) - N_ROLL + 1, 200)
ts = np.linspace(5, len(Xte) - N_ROLL - 5, N_ST).astype(int)
tv = np.stack([va[s:s + N_ROLL] for s in vs], axis=1)
tt = np.stack([Xte[s:s + N_ROLL] for s in ts], axis=1)

res = {}
for n_train in NS:
    Cl = float(np.ceil(np.max(Xtr[:n_train] * C0) + 1.0))
    f = C0 / Cl
    tr, va_c, Xte_c = Xtr[:n_train] * f, va * f, Xte * f
    tv_c, tt_c = tv * f, tt * f
    print(f"n_train={n_train:6d}: C={Cl:g} (C0={C0:g})", flush=True)
    ds = exp.build_node_design(tr, cc, MASK, D, K)
    Ys = [tr[Q0 + 1:, i * D:(i + 1) * D] for i in range(N)]
    iil = [ds[i][1] for i in range(N)]
    jjl = [ds[i][2] for i in range(N)]

    def rollout(bk, starts, hist):
        return exp.rollout_multi(bk, (starts - 1), hist, N_ROLL, cc, iil, jjl, D, K,
                                 masks=[MASK] * N)

    t0 = time.perf_counter()
    banks = []
    for lam in LAMS:
        bk = []
        for i in range(N):
            G, B = exp.gram_bank(ds[i][0][Q0:-1], Ys[i])
            bk.append(core.solve_from_gram(G, B, lam))
        banks.append(bk)
    t_fit = time.perf_counter() - t0

    curve = [float(np.mean(exp.vps_multi(rollout(b, vs, va_c), tv_c, 0.5, scale=np.std(tr, axis=0))))
             for b in banks]
    k = int(np.argmax(curve))
    vps = exp.vps_multi(rollout(banks[k], ts, Xte_c), tt_c, 0.5, scale=np.std(tr, axis=0))
    res[str(n_train)] = dict(lam=LAMS[k], val=curve[k],
                             vps=float(np.median(vps)),
                             q1=float(np.percentile(vps, 25)),
                             q3=float(np.percentile(vps, 75)),
                             C=float(Cl),
                             t_fit=float(t_fit))
    print(f"n_train={n_train:6d}: lam={LAMS[k]:.1e} VPS={res[str(n_train)]['vps']:6.1f} "
          f"[{res[str(n_train)]['q1']:.0f},{res[str(n_train)]['q3']:.0f}]"
          f"  t_fit={t_fit:.3f}s", flush=True)

json.dump(res, open(f"{OUT}/trainlength_n7.json", "w"), indent=1)
print("wrote", f"{OUT}/trainlength_n7.json", flush=True)
