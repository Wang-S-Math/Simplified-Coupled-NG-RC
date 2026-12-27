# -*- coding: utf-8 -*-
"""r406: ACNG-RC (all-candidate) horizons for Table XIV rows, fitting-block S."""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import json, time, numpy as np
import run_scope_zj_r274 as Q
from run_infer_scope_final import all_cc
out=[]
for case in Q.ROWS:
    fit=Q.fit_for(case)
    for sd in (0,1,2):
        X,W=Q.record_for(case,sd)
        trn,van,ten=X[:10000],X[10000:13000],X[13000:]
        t0=time.perf_counter()
        p=fit(trn,van,ten,all_cc(W))
        rec=dict(case=case,seed=sd,mode="acng",vps=p["vps"],lam=p["lam"],
                 nfeat=p["nfeat"],capped=p["capped"],secs=round(time.perf_counter()-t0,1))
        out.append(rec)
        print(case,sd,round(p["vps"],1),round(time.perf_counter()-t0,1),flush=True)
        json.dump(out,open(_os.path.join(_ROOT,"results","scope_acng_s.json"),"w"),indent=1)
print("done")
