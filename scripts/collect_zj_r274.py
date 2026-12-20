# -*- coding: utf-8 -*-
"""r274 : fold the scope ZCNG/JCNG shards into one table-view artifact.

Reads every results/scope_zj_*.json written by run_scope_zj_r274.py, keeps one
record per (case, seed, mode) (scng duplicates resolved by the smallest |dev|),
and prints the per-row SCNG / ZCNG / JCNG horizons in seed order together with
the ZCNG and JCNG retention ranges -- the columns that replace the Eq.(20)
"VPS tau=0" and "true edges in tau lib" columns of tab:inferscope.

Writes results/scope_zj_table.json and a console summary of the per-seed
retention (vps_z / vps_scng, vps_j / vps_scng) that the text will quote.
"""
from __future__ import annotations
import glob as _g
import json
import os as _os
import sys

ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
SHARDS = _os.path.join(ROOT, "results", "scope_zj_*.json")

ROW_ORDER = ["fam_diffusive", "fam_quad_diffusive", "fam_multiplicative",
             "fam_cubic_p3", "baseline_eps0.30", "ba7", "dense7"]

# (case, seed, mode) -> rec ; scng kept by min |dev|
best = {}
for path in sorted(_g.glob(SHARDS)):
    if path.endswith("scope_zj_table.json"):
        continue
    for r in json.load(open(path)):
        if not isinstance(r, dict) or "mode" not in r:
            continue
        key = (r["case"], r["seed"], r["mode"])
        if r["mode"] == "scng":
            cur = best.get(key)
            dv = 1e9 if r.get("dev") is None else abs(r["dev"])
            if cur is None or dv < (1e9 if cur.get("dev") is None else abs(cur["dev"])):
                best[key] = r
        else:
            best[key] = r

cases = sorted({k[0] for k in best})
table = []
for case in ROW_ORDER + [c for c in cases if c not in ROW_ORDER]:
    seeds = sorted({k[1] for k in best if k[0] == case})
    if not seeds:
        continue
    rows = []
    for sd in seeds:
        sc = best.get((case, sd, "scng"))
        zz = best.get((case, sd, "z"))
        jj = best.get((case, sd, "j"))
        if sc is None:
            continue
        rows.append(dict(seed=sd, scng=sc["vps"], dev=sc.get("dev"),
                         z=None if zz is None else zz["vps"],
                         j=None if jj is None else jj["vps"],
                         ret_z=None if zz is None else zz["vps"] / max(1e-9, sc["vps"]),
                         ret_j=None if jj is None else jj["vps"] / max(1e-9, sc["vps"])))
    table.append(dict(case=case, rows=rows,
                      complete=all(x["z"] is not None and x["j"] is not None
                                   for x in rows)))

json.dump(table, open(_os.path.join(ROOT, "results", "scope_zj_table.json"), "w"),
          indent=1)

print(f"{'case':22s} {'comp':4s}  scng / zcng / jcng (seed order)   "
      f"ret_z(range)   ret_j(range)")
for row in table:
    sc = ", ".join(f"{x['scng']:.0f}" for x in row["rows"])
    z = ", ".join("--" if x["z"] is None else f"{x['z']:.0f}" for x in row["rows"])
    j = ", ".join("--" if x["j"] is None else f"{x['j']:.0f}" for x in row["rows"])
    rz = [x["ret_z"] for x in row["rows"] if x["ret_z"] is not None]
    rj = [x["ret_j"] for x in row["rows"] if x["ret_j"] is not None]
    rz = f"{min(rz)*100:.0f}-{max(rz)*100:.0f}%" if rz else "--"
    rj = f"{min(rj)*100:.0f}-{max(rj)*100:.0f}%" if rj else "--"
    print(f"{row['case']:22s} {'Y' if row['complete'] else 'N':4s}  "
          f"[{sc}] / [{z}] / [{j}]  z:{rz}  j:{rj}")
print("\nwrote results/scope_zj_table.json")
