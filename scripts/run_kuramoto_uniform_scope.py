"""Kuramoto scope record on the uniform in-degree-2 graph (auxiliary).

Sec. II defines the Kuramoto network as a fresh random directed graph in
which every node has exactly two in-neighbours (Table XI, ``run_kuramoto.net``).
The scope study's Kuramoto case is instead run on the repository graph W0;
rerunning it on the uniform graph through the published inference pipeline
(``run_infer_scope_rep.one`` with the extended penalty bank of
``run_scope_bank_ext.py``), three seeds, gives AUC, cov+, r, VPS on the true /
permissive libraries and the retention from one code path.  Writes
results/infer_scope_kuro_uniform.json.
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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from scngrc import core, exp
import run_infer_scope as S
import run_infer_scope_final as F
import run_kuramoto as RK
from run_infer_scope_rep import one
import run_scope_bank_ext as BX

OUT = f"{_ROOT}/results/infer_scope_kuro_uniform.json"
N = RK.N


def kuramoto_uniform(every=20, n_store=17000, seed=11):
    """Record builder for the scope study, on the uniform graph of eq. (kuramoto)."""
    W, om = RK.net()

    def rhs(y):
        d = y[None, :] - y[:, None]
        return om + S.KURO_EPS * (W * np.sin(d)).sum(1)

    def step(y):
        k1 = rhs(y); k2 = rhs(y + .5 * S.DT_INT * k1)
        k3 = rhs(y + .5 * S.DT_INT * k2); k4 = rhs(y + S.DT_INT * k3)
        return y + S.DT_INT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    x = np.random.default_rng(seed).uniform(0, 2 * np.pi, N)
    for _ in range(2000):
        x = step(x)
    th = np.empty((n_store, N))
    for t in range(n_store):
        for _ in range(every):
            x = step(x)
        th[t] = x
    E = np.empty((n_store, 2 * N))
    E[:, 0::2], E[:, 1::2] = np.sin(th), np.cos(th)
    # order parameter as computed by run_infer_scope_rep.order_param on E
    rk = float(np.abs(np.exp(1j * th).mean(1)).mean())
    return E, W, rk


def main():
    W, _ = RK.net()
    print("uniform in-degrees", [int(x) for x in W.sum(0)], flush=True)
    rows = []
    orig = F.LAMS
    F.LAMS = BX.BANK_EXT           # extended bank, as in run_scope_bank_ext
    try:
        for sd in (0, 1, 2):
            E, Wg, rk = kuramoto_uniform(seed=11 + sd)
            rows.append(one(E, Wg, 2, "kuramoto_uniform", sd, "oscillator",
                            dict(kind="kuramoto", r_phase=rk)))
            json.dump(rows, open(OUT, "w"), indent=1)
    finally:
        F.LAMS = orig
    print("\n" + json.dumps(rows, indent=1), flush=True)
    print("\nsaved", OUT, flush=True)


if __name__ == "__main__":
    main()
