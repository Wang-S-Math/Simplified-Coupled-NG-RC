"""Self-check of the Kuramoto topology axis at dt = 0.05.

Repeats the ZCNG / JCNG / ACNG / RCNG measurements of ``run_kuramoto_zj.py``
on the dt = 0.05 record; the true-SCNG value must return 107.0 [76, 110] as
published in Table XI.  Writes results/kuramoto_zj_dt05.json.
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

import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np
import run_kuramoto as RK
sys.path.insert(0, HERE)
from run_kuramoto_graph import integrate, embed, cc_sets, run
N = RK.N
W, om = RK.net()
cc = [[j for j in range(N) if W[i,j] > 0] for i in range(N)]
th = integrate(W, om, 16000, every=50)
X = embed(th)
s_tr = np.std(X[:RK.NT], axis=0)
cs = cc_sets(cc)
out = {}
# self-check: scng true at dt0.05 must be 107.0 [76,110]
out['true'] = run(X, cc, 'scng', s_tr)
for nm, ccl in (('z_plus2', cs['z']), ('j_minus2', cs['j']),
                ('acng_all', cs['acng']), ('r_scrambled', cs['r'])):
    out[nm] = run(X, ccl, 'scng', s_tr)
    r = out[nm]
    print("%-12s F=%6.0f lam*=%.0e med=%7.1f [%.0f,%.0f]" % (nm, r['F'], r['lam'], r['med'], r['q1'], r['q3']), flush=True)
print("true(dt0.05) =", out['true'], flush=True)
json.dump(out, open(os.path.join(_ROOT, "results", 'kuramoto_zj_dt05.json'), 'w'), indent=1)
