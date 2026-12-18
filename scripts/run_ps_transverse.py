"""Transverse Lyapunov exponent and order parameter for the gamma_21 network.

The Sec. IV.D synchronised-regimes paragraph locates phase synchronisation
at eps ~ 3 and complete synchronisation at eps ~ 8 by the sign of the
transverse Lyapunov exponent.  Because results/ps.json holds the laplacian
block of ``run_ps2.py``, the gamma_21 rows are measured here at
eps = 0.3 / 1 / 3 / 8 and deposited separately.  Writes
results/ps_transverse_gamma21.json.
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

sys.path.insert(0, _ROOT)
from scngrc import core, exp                      # noqa: E402
from run_ps2 import order_parameter, sync_error, transverse_rate  # noqa: E402

W = exp.load_repo(7)[0]
rows = []
for eps in (0.3, 1.0, 3.0, 8.0):
    X = core.integrate(W, eps=eps, dt=0.01, nsteps=40000, dt_int=0.005,
                       transient=40.0, gamma=0)
    bad = bool((X != X).any() or abs(X).max() > 1e4)
    r = float(order_parameter(X))
    s = float(sync_error(X))
    lam = float(transverse_rate(W, eps, gamma=0))
    rows.append(dict(kind="gamma21", eps=eps, r=r, sync=s, lam_t=lam,
                     diverged=bad))
    print(f"gamma21 eps={eps:5.2f}  r={r:.3f}  sync_err={s:.4f}  "
          f"lambda_perp={lam:+.3f}  diverged={bad}", flush=True)
json.dump(rows, open(os.path.join(_ROOT, "results", "ps_transverse_gamma21.json"), "w"),
          indent=1)
print("done -> results/ps_transverse_gamma21.json")
