# -*- coding: utf-8 -*-
"""Sec. III.A quantity: RMS(coupling) / RMS(natural frequency) on the Kuramoto network.

The manuscript says the root-mean-square magnitude of the coupling term in the
phase equation is approximately 21.5% of the RMS natural frequency.  This audit
recomputes that ratio from the two complete sampling records used by Table XI,
with the same network construction (``run_kuramoto_mean.net``, RNG seed 7) and
the same integrator (RNG seed 11, RK4 at dt = 1e-3, 2 000 burn-in steps, 16 000
stored samples) as the published driver, so the quoted number is auditable
without re-running any fit or rollout.

Definitions (both are pooled root-mean-square values):
  C[t, i] = eps * sum_j W[i, j] sin(theta_j - theta_i)
  RMS(C)   over nodes and stored samples of the record
  RMS(om)  over the N natural frequencies om_i
  ratio    = RMS(C) / RMS(om)

Expected output (float-environment dependent in the last digits):
  dt = 0.02  -> 21.49%      dt = 0.05  -> 21.41%
which is what the text rounds to "approximately 21.5%".  Writes nothing.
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
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_kuramoto_mean as KM

N, EPS, DT_INT = KM.N, KM.EPS, KM.DT_INT
NT, NV = KM.NT, KM.NV
NSTORE = 16000          # stored record length used by run_kuramoto_mean.py


def integrate(W, om, n_store, every, burn=2000):
    """Same integrator as run_kuramoto_mean.integrate (RNG seed 11)."""
    rng = np.random.default_rng(11)
    x = rng.uniform(0, 2 * np.pi, N)

    def rhs(y):
        d = y[None, :] - y[:, None]
        return om + EPS * (W * np.sin(d)).sum(1)

    def step(y):
        k1 = rhs(y); k2 = rhs(y + .5 * DT_INT * k1)
        k3 = rhs(y + .5 * DT_INT * k2); k4 = rhs(y + DT_INT * k3)
        return y + DT_INT / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

    for _ in range(burn):
        x = step(x)
    th = np.empty((n_store, N))
    for t in range(n_store):
        for _ in range(every):
            x = step(x)
        th[t] = x
    return th


def coupling(th, W):
    d = th[:, None, :] - th[:, :, None]          # [t, i, j] = theta_j - theta_i
    return EPS * (np.sin(d) * W[None, :, :]).sum(-1)


def rms(v):
    return float(np.sqrt(np.mean(np.asarray(v) ** 2)))


def main():
    W, om = KM.net()
    rms_om = rms(om)
    print(f"N = {N}   eps = {EPS}   RMS(omega) = {rms_om:.6f}   "
          f"mean(omega) = {om.mean():.4f}   sd(omega) = {om.std(ddof=0):.4f}",
          flush=True)
    for every, tag in ((50, "dt0.05"), (20, "dt0.02")):
        th = integrate(W, om, NSTORE, every)
        C = coupling(th, W)
        blocks = {name: rms(C[a:b]) / rms_om for name, a, b in
                  (("fit", 0, NT), ("val", NT, NT + NV), ("test", NT + NV, NSTORE))}
        print(f"{tag}: whole record {rms(C) / rms_om:.4%}   "
              f"fit {blocks['fit']:.4%}   val {blocks['val']:.4%}   "
              f"test {blocks['test']:.4%}", flush=True)
    print("Sec. III.A quotes the pooled whole-record value as 'approximately "
          "21.5%'.", flush=True)


if __name__ == "__main__":
    main()
