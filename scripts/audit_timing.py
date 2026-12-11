# -*- coding: utf-8 -*-
"""Audit every timing number quoted in the manuscript, from the JSONs only.

Definitions used throughout (and stated in the paper):
    single pass  = t_build + t_gram + t_solve            (one lambda, 1e-6)
    sweep        = t_build + t_gram + 19 * t_solve       (nineteen lambdas)
Nothing here is typed by hand; if a number in the text disagrees with this
printout, the text is wrong.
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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
NLAM = 19


def load(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else {}


def passes(r):
    b, g, s = r["t_build"], r["t_gram"], r.get("t_solve", 0.0) + r.get("t_back", 0.0)
    return b, g, s, b + g + s, b + g + NLAM * s


def main():
    print("=" * 78)
    print("per-pass and per-sweep cost, all methods, all sizes")
    print("=" * 78)
    tab = {}
    for N in (7, 10, 20, 50):
        rec = load(f"timing_{N}.json")
        if N == 50:
            for m, r in load("timing_extra50.json").items():
                rec.setdefault(m, r)
        if not rec:
            continue
        tab[N] = rec
        print(f"\nN = {N}")
        print(f"{'method':9s} {'F':>8s} {'build':>9s} {'gram':>9s} {'solve':>9s} "
              f"{'pass':>9s} {'sweep':>10s}")
        for m, r in sorted(rec.items(), key=lambda kv: passes(kv[1])[3]):
            b, g, s, pas, sw = passes(r)
            F = r.get("F", float("nan"))
            print(f"{m:9s} {F:8.0f} {b:9.3f} {g:9.3f} {s:9.3f} {pas:9.3f} {sw:10.2f}")

    print("\n" + "=" * 78)
    print("ratios quoted in the text")
    print("=" * 78)
    for N in (7, 10, 20):
        rec = tab.get(N, {})
        if not all(k in rec for k in ("NG-RC", "CNG-RC", "SCNG-RC")):
            continue
        ng, cng, scng = (passes(rec[k]) for k in ("NG-RC", "CNG-RC", "SCNG-RC"))
        print(f"\nN = {N}")
        print(f"  single pass  NG={ng[3]:8.3f}  CNG={cng[3]:7.3f}  SCNG={scng[3]:6.3f}")
        print(f"    NG/SCNG        = {ng[3] / scng[3]:6.2f}")
        print(f"    localisation   = NG/CNG   = {ng[3] / cng[3]:6.2f}")
        print(f"    pruning        = CNG/SCNG = {cng[3] / scng[3]:6.2f}")
        print(f"  sweep (19 lam) NG={ng[4]:8.2f}  CNG={cng[4]:7.2f}  SCNG={scng[4]:6.2f}")
        print(f"    NG/SCNG        = {ng[4] / scng[4]:6.2f}")
        print(f"    localisation   = NG/CNG   = {ng[4] / cng[4]:6.2f}")
        print(f"    pruning        = CNG/SCNG = {cng[4] / scng[4]:6.2f}")
        for m in ("ING-RC", "ZCNG-RC", "JCNG-RC", "RCNG-RC", "ACNG-RC"):
            if m in rec:
                print(f"    {m:8s} pass={passes(rec[m])[3]:7.3f} "
                      f"ratio to SCNG={passes(rec[m])[3] / scng[3]:5.2f}")

    print("\n" + "=" * 78)
    print("stage shares (single pass)")
    print("=" * 78)
    for N in (7, 20, 50):
        rec = tab.get(N, {})
        for m in ("NG-RC", "CNG-RC", "SCNG-RC"):
            if m in rec:
                b, g, s, pas, _ = passes(rec[m])
                print(f"  N={N:3d} {m:8s} build={100 * b / pas:5.1f}%  "
                      f"gram={100 * g / pas:5.1f}%  solve={100 * s / pas:5.1f}%")

    print("\n" + "=" * 78)
    print("broken-axis windows used by fig_time (lo_lim, hi_lo, hi_hi)")
    print("=" * 78)
    for N, num in ((7, None), (20, None)):
        rec = tab.get(N, {})
        if not rec:
            continue
        tot = sorted(passes(r)[3] for r in rec.values())
        n_hi = 1
        while n_hi < len(tot) - 1 and tot[-n_hi - 1] * 3 >= tot[-n_hi]:
            n_hi += 1
        lo = tot[-n_hi - 1]
        print(f"  N={N}: tot={['%.2f' % t for t in tot]}")
        print(f"        n_hi={n_hi}  break {lo * 1.35:.2f} .. {tot[-1] * 0.80:.2f}  "
              f"top={tot[-1] * 1.12:.2f}")

    print("\n" + "=" * 78)
    print("topology table")
    print("=" * 78)
    for r in load("topo.json"):
        print(f"  N={r['N']:3d} {r['topo']:5s} F={r['F_mean']:6.0f}(max {r['F_max']:4d}) "
              f"build={r['t_build']:7.2f} gram={r['t_gram']:6.2f} "
              f"solve={r['t_solve']:6.2f} fit={r['t_fit']:8.2f}")


if __name__ == "__main__":
    main()
