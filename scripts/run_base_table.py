# -*- coding: utf-8 -*-
"""E8p : tabulate the external inference baselines against the proposed criterion.

Pure post-processing of the score matrices already stored by run_baselines.py and
run_infer.py -- no re-simulation.  For every method and size it reports
  * the ROC-AUC over the N(N-1) ordered pairs (the number the text quotes),
  * the operating point of point (iv): the highest threshold whose false-positive
    rate is at most 5%, and the edges covered / true edges missed there,
  * the wall-clock seconds the screening took in that same run.
The operating-point rule is stated in the table caption; it is the rule the
manuscript already uses for its own criterion, so the comparison is like for like.
"""

# --- repository layout -------------------------------------------------------
# Drivers live in scripts/; the package `scngrc` and the datasets in `data/`
# live at the repository root, so paths are resolved against it and both
# directories go on sys.path (the drivers also import each other by name).
import os
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
for _p in (_ROOT, _os.path.dirname(_os.path.abspath(__file__))):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)
import json
import numpy as np

OUT = os.path.join(_ROOT, "results")


def auc(s, lab):
    pos, neg = s[lab], s[~lab]
    return float((np.sum(pos[:, None] > neg[None, :])
                  + 0.5 * np.sum(pos[:, None] == neg[None, :]))
                 / (len(pos) * len(neg)))


def operating_point(S, W, alpha=0.05):
    """Highest threshold with FP rate <= alpha; returns (tp, fp, fn, cov, theta)."""
    N = S.shape[0]
    m = ~np.eye(N, dtype=bool)
    lab = (W > 0.01) & m
    s = S[m]
    y = lab[m]
    n_neg, n_pos = int((~y).sum()), int(y.sum())
    allow = int(np.floor(alpha * n_neg))
    # lower the threshold from the top; keep the LARGEST admitted set that still
    # respects the false-positive budget (this is the rule of point (iv): the
    # threshold is the most permissive one the budget allows, theta = 0.0058 and
    # -0.0115 in the manuscript)
    order = np.argsort(-s, kind="mergesort")
    best = None
    for k in range(len(s)):
        fp = int((~y[order[:k + 1]]).sum())
        if fp > allow:
            break
        tp = int((y[order[:k + 1]]).sum())
        best = (tp, fp, n_pos - tp, tp / n_pos, float(s[order[k]]))
    if best is None:                      # even the top score alone breaks the budget
        best = (0, 0, n_pos, 0.0, float(s[order[0]]) + 1.0)
    return best, n_pos, n_neg


if __name__ == "__main__":
    import sys
    sys.path.insert(0, _ROOT)
    from scngrc import exp

    bas = json.load(open(f"{OUT}/baselines.json"))
    inf = json.load(open(f"{OUT}/infer.json"))
    res = {}
    for N in (7, 10):
        W = np.array(inf[str(N)]["W"], float)
        m = ~np.eye(N, dtype=bool)
        lab = (W > 0.01)[m]
        rows = {}
        rows["criterion"] = dict(AUC=inf[str(N)]["AUC_out"], t=inf[str(N)]["cost"])
        for k in ("pcmci", "te", "lasso"):
            rows[k] = dict(AUC=bas[str(N)][k]["AUC"], t=bas[str(N)][k]["t"])
        out = {}
        for name, r in rows.items():
            S = (np.array(inf[str(N)]["G_out"], float) if name == "criterion"
                 else np.array(bas[str(N)][name]["S"], float))
            chk = auc(S[m], lab)
            (tp, fp, fn, cov, thr), n_pos, n_neg = operating_point(S, W)
            prec = tp / max(tp + fp, 1)
            f1 = 2 * prec * cov / max(prec + cov, 1e-12)
            out[name] = dict(AUC_stored=r["AUC"], AUC_recomputed=chk,
                             t_stored=r["t"], theta=thr, TP=tp, FP=fp, FN=fn,
                             covered=cov, F1=f1, n_pos=n_pos, n_neg=n_neg)
            print(f"N={N:2d} {name:10s} AUC {chk:.3f} (stored {r['AUC']:.3f})  "
                  f"FPR<=5%%: cover {tp}/{n_pos}={cov:.2f} miss {fn}  FP {fp}  "
                  f"F1 {f1:.2f}  theta {thr:+.4f}  t {r['t']:.1f}s")
        res[str(N)] = out
    json.dump(res, open(f"{OUT}/base_table.json", "w"), indent=1)
    print("written base_table.json")
