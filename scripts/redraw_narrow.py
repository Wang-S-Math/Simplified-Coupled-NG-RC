# -*- coding: utf-8 -*-
"""Redraw the eight VPS / timing figures at single-column size.

The wide versions in figs_paper/paper are left untouched; the narrow PDFs go to
figs_paper/narrow and are then copied into the LaTeX build tree.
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

OUTDIR = os.path.join(HERE, "figs_paper", "narrow")
os.makedirs(OUTDIR, exist_ok=True)
d.FIG = OUTDIR

for N in (7, 10, 20, 50):
    d.fig_vps(N, narrow=True)
    d.fig_time(N, narrow=True)

print("done ->", OUTDIR)
