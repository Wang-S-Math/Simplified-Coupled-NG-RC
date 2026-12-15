# -*- coding: utf-8 -*-
"""E1/E2/E3 : pruning ladder + protocol (lambda chosen on validation) + timing.

For every method and network size:
  * fit on train block, select lambda on a held-out validation block,
  * report the *test* VPS distribution over many starting points,
  * record a timing breakdown (features / Gram / solve / rollout).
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
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import core, exp

OUT = os.path.join(_ROOT, "results", "trainscale")
os.makedirs(OUT, exist_ok=True)
LAMS = [10 ** p for p in np.arange(-1, -10.01, -0.5)]
METHODS = ["global", "full", "local_nn", "scng", "self_lin", "ing"]


def split(Xtr, Xte, n_tr=10000, k=3):
    tr = Xtr[:n_tr]
    va = Xtr[n_tr:]
    return tr, va, Xte


def run(N, methods=METHODS, n_roll=600, n_starts=20, seed=0, verbose=True):
    W, Xtr, Xte = exp.load_repo(N)
    cc = exp.cc_of(W)
    d, k = 3, 3
    tr, va, te = split(Xtr, Xte)
    q0 = 100
    rec = {}
    for mask in methods:
        t_build = t_gram = t_solve = 0.0
        t0 = time.perf_counter()
        if mask == "global":
            F, ii, jj = exp.build_global_design(tr, d, k)
            Y = tr[q0 + 1:, :]
            Ff = F[q0:-1]
            t_build = time.perf_counter() - t0
            t0 = time.perf_counter()
            G, B = exp.gram_bank(Ff, Y)
            t_gram = time.perf_counter() - t0
            t0 = time.perf_counter()
            ws = exp.solve_all(G, B, LAMS, mode="eig" if G.shape[0] < 6000 else "chol")
            t_solve = time.perf_counter() - t0
            bank = {"all": ws}
            nf = G.shape[0]
        else:
            ds = exp.build_node_design(tr, cc, mask, d, k)
            t_build = time.perf_counter() - t0
            bank = {}
            nfs = []
            for i in range(N):
                Fi, ii, jj = ds[i]
                t0 = time.perf_counter()
                G, B = exp.gram_bank(Fi[q0:-1], tr[q0 + 1:, i * d:(i + 1) * d])
                t_gram += time.perf_counter() - t0
                t0 = time.perf_counter()
                bank[i] = (exp.solve_all(G, B, LAMS, mode="eig" if G.shape[0] < 6000 else "chol"), ii, jj)
                t_solve += time.perf_counter() - t0
                nfs.append(G.shape[0])
            nf = float(np.mean(nfs))
        # ---- validation / test evaluation -----------------------------------
        rows = []
        for lam in LAMS:
            if mask == "global":
                w = bank["all"][lam]
                vs = np.arange(200, len(va) - 400, 200)
                pv = exp.rollout_global_multi(w, vs, va, n_roll, d, k)
                v_val = exp.vps_multi(pv, np.stack([va[s:s + n_roll] for s in vs], axis=1), 0.5, scale=np.std(tr, axis=0))
                ts = np.linspace(5, len(te) - n_roll - 5, n_starts).astype(int)
                pt = exp.rollout_global_multi(w, ts, te, n_roll, d, k)
                truth = np.stack([te[s:s + n_roll] for s in ts], axis=1)
            else:
                wouts = [bank[i][0][lam] for i in range(N)]
                iil = [bank[i][1] for i in range(N)]
                jjl = [bank[i][2] for i in range(N)]
                vs = np.arange(200, len(va) - 400, 200)
                pv = exp.rollout_multi(wouts, vs, va, n_roll, cc, iil, jjl, d, k, masks=[mask]*N)
                v_val = exp.vps_multi(pv, np.stack([va[s:s + n_roll] for s in vs], axis=1), 0.5, scale=np.std(tr, axis=0))
                ts = np.linspace(5, len(te) - n_roll - 5, n_starts).astype(int)
                pt = exp.rollout_multi(wouts, ts, te, n_roll, cc, iil, jjl, d, k, masks=[mask]*N)
                truth = np.stack([te[s:s + n_roll] for s in ts], axis=1)
            v_te = exp.vps_multi(pt, truth, 0.5, scale=np.std(tr, axis=0))
            rows.append(dict(lam=lam, val=float(np.mean(v_val)),
                             test=float(np.mean(v_te)),
                             test_med=float(np.median(v_te)),
                             test_q1=float(np.percentile(v_te, 25)),
                             test_q3=float(np.percentile(v_te, 75)),
                             vals=v_te.tolist()))
        # selection on validation
        best = max(rows, key=lambda r: (r["val"], r["lam"]))
        naive = max(rows, key=lambda r: r["test"])
        rec[mask] = dict(nfeat=nf, t_build=t_build, t_gram=t_gram, t_solve=t_solve,
                         lam_val=best["lam"], val=best["val"],
                         test=best["test"], test_q1=best["test_q1"], test_q3=best["test_q3"],
                         vps=best["vals"],
                         lam_test_best=naive["lam"], test_if_oracle=naive["test"],
                         grid=[dict(lam=r["lam"], val=r["val"], test=r["test"]) for r in rows])
        if verbose:
            print(f"N={N} {mask:9s} F={nf:7.0f}  lam*={best['lam']:.1e} "
                  f"val={best['val']:.0f}  TEST={best['test']:.1f} "
                  f"[{best['test_q1']:.0f},{best['test_q3']:.0f}]  oracle={naive['test']:.1f} "
                  f"@{naive['lam']:.0e}", flush=True)
    return rec


if __name__ == "__main__":
    Ns = [int(a) for a in sys.argv[1:]] or [7]
    allrec = {}
    for N in Ns:
        allrec[N] = run(N)
        with open(f"{OUT}/ladder_N{N}.json", "w") as f:
            json.dump(allrec[N], f, indent=1)
    print("done")
