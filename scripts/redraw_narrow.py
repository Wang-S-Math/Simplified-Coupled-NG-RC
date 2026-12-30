# -*- coding: utf-8 -*-
"""Redraw the eight VPS / timing figures at single-column size, without
per-panel legends, plus the two shared legends for Fig. 5 and Fig. 6.

The manuscript inserts these single-column panels side by side and the shared
legend below them; the wide full-text-width variants remain available from
draw_data_figs.py (narrow=False, legend=True).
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
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import draw_data_figs as d

OUTDIR = os.path.join(_ROOT, "figures")
os.makedirs(OUTDIR, exist_ok=True)
d.FIG = OUTDIR

for N in (7, 10, 20, 50):
    d.fig_vps(N, narrow=True, legend=False)
    d.fig_time(N, narrow=True, legend=False)

d.legend_vps()
d.legend_time()

print("done ->", OUTDIR)
