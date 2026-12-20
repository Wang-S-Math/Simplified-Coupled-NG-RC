"""Per-row summary for the restructured Table XVI.

Folds results/scope_screened.json and the results/scope_scr_*.json shards
into one record per (case, seed), so that the true, all and screened VPS
columns are same-round and mutually comparable.  Prints coverage hits,
selected-candidate counts, VPS ranges and retention diagnostics used to
check the table caption, then writes results/scope_screened_merged.json.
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
import json, glob, os
rows = []
files = [os.path.join(_ROOT, "results", "scope_screened.json")] + sorted(glob.glob(os.path.join(_ROOT, "results", "scope_scr_*.json")))
recs = []
for f in files:
    for r in json.load(open(f, encoding='utf-8')):
        if 'case' in r:
            # store the provenance path relative to the repo root, with forward
            # slashes, so the artifact is portable across checkouts and machines
            r['_src'] = _os.path.relpath(f, _ROOT).replace(_os.sep, '/')
            recs.append(r)
print('records collected:', len(recs))
by = {}
for r in recs:
    by.setdefault((r['case'], r['seed']), r)
print('unique (case,seed):', len(by))
cases = ['baseline_eps0.30', 'fam_diffusive', 'fam_quad_diffusive',
         'fam_multiplicative', 'fam_cubic_p3', 'fam_saturating_tanh',
         'ba7', 'dense7', 'kuramoto_uniform', 'rossler_eps0.02_long']
for c in cases:
    rs = sorted([r for k, r in by.items() if k[0] == c], key=lambda x: x['seed'])
    if not rs:
        continue
    def mm(k):
        return min(r[k] for r in rs), max(r[k] for r in rs)
    ct = [int(round(r['cov_zero'] * r['edges_true'])) for r in rs]
    et = rs[0]['edges_true']
    ns = [r['n_screened'] for r in rs]
    allfull = all(r['cov_zero'] >= 1 - 1e-12 for r in rs)
    print('%-24s n=%d edges=%2d  cov_hits=%s all_full=%s  nsel=%s' % (c, len(rs), et, ct, allfull, ns))
    for k in ('vps_true', 'vps_all', 'vps_screened'):
        lo, hi = mm(k)
        print('      %-12s %8.2f .. %8.2f' % (k, lo, hi))
    print('      ret_all  %s' % ['%.3f' % r['ret_all'] for r in rs])
    print('      ret_scr  %s' % ['%.3f' % r['ret_scr'] for r in rs])
    def dfmt(v):
        return 'n/a' if v is None else '%+.1f' % v
    print('      dev_true %s  dev_all %s  selfcheck %s' % (
        [dfmt(r['dev_true']) for r in rs], [dfmt(r['dev_all']) for r in rs],
        [r['selfcheck'] for r in rs]))
json.dump(sorted(by.values(), key=lambda r: (r['case'], r['seed'])),
          open(os.path.join(_ROOT, "results", "scope_screened_merged.json"), "w"), indent=1)
print("wrote results/scope_screened_merged.json")
