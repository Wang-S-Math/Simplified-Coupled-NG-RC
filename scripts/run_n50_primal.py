# -*- coding: utf-8 -*-
"""Primal normal equations for NG-RC at N=50 on a 128 GB machine.

The global library at N=50 has F = 101 926 columns against n = 13 899 samples,
so the Gram matrix is 101 926^2 x 8 B = 83 GB.  This was out of reach on the
32 GB machine used for the rest of the paper, and the published fit used the
dual (kernel) form instead.  Here the primal matrix is formed explicitly:

  * the quadratic Gram is accumulated straight into a single contiguous
    (P, P) array with SYRK and beta = 1, one block of samples at a time,
    so the (n, P) design matrix is never materialised (peak extra: 0.8 GB);
  * the 451 linear/bias rows are kept as a border, and the ridge solution is
    obtained from the Schur complement, which avoids a second 83 GB copy.

Reported: allocation, per-stage wall time, peak RSS, VPS.  Compare with
results/dual50_k.json and results/n50_full.json.

Usage:  python run_n50_primal.py 20 1e-6      # validation
        python run_n50_primal.py 50 1e-6
"""
from __future__ import annotations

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
import time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.blas import dsyrk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scngrc import exp

OUT = os.path.join(_ROOT, "results")
Q0 = 100
N_START = 8
CAP = {7: 600, 10: 500, 20: 400, 50: 350}


def rss_gb():
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        h = k32.GetCurrentProcess()
        psapi.GetProcessMemoryInfo(ctypes.c_void_p(h), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 1e9
    except Exception:
        return float("nan")


def quad_block(V, ii, jj):
    X = np.empty((V.shape[0], len(ii)))
    step = 8192
    for a in range(0, len(ii), step):
        b = min(a + step, len(ii))
        X[:, a:b] = V[:, ii[a:b]] * V[:, jj[a:b]]
    return X


def primal(Xtr, lam, n_chunk=1000):
    n_x = Xtr.shape[1]
    L = n_x * 3
    iu = np.triu_indices(L, 0)
    ii, jj = iu
    P = len(ii)
    F = L + P + 1
    n = len(Xtr) - Q0 - 1
    R_all = np.concatenate([np.roll(Xtr, s, axis=0) for s in range(3)], axis=1)
    R_all = R_all[Q0:-1]
    U_all = Xtr[Q0 + 1:]

    print(f"  F={F} n={n}  allocating Gram {P}x{P} = {P * P * 8 / 1e9:.1f} GB",
          flush=True)
    t0 = time.perf_counter()
    # LAPACK wants the symmetric accumulator in column-major order; with a
    # C-ordered buffer scipy silently copies and the in-place accumulation is
    # lost, so the Gram is allocated Fortran-ordered.
    Gq = np.zeros((P, P), order="F")
    Gcq = np.zeros((L + 1, P))
    Gll = np.zeros((L + 1, L + 1))
    Bq = np.zeros((P, n_x))
    Bl = np.zeros((L + 1, n_x))
    t_alloc = time.perf_counter() - t0
    print(f"  allocated in {t_alloc:.1f} s, rss={rss_gb():.1f} GB", flush=True)

    t_build = t_kernel = 0.0
    for a in range(0, n, n_chunk):
        b = min(a + n_chunk, n)
        t1 = time.perf_counter()
        R = R_all[a:b]
        A = np.empty((b - a, L + 1))
        A[:, :L] = R
        A[:, -1] = 1.0
        Xc = quad_block(R, ii, jj)
        t_build += time.perf_counter() - t1
        t1 = time.perf_counter()
        dsyrk(1.0, Xc, beta=1.0, c=Gq, trans=1, lower=0, overwrite_c=1)
        Gcq += A.T @ Xc
        Gll += A.T @ A
        Bq += Xc.T @ U_all[a:b]
        Bl += A.T @ U_all[a:b]
        t_kernel += time.perf_counter() - t1
        del A, Xc
        print(f"    rows {b}/{n} kernel {t_kernel:6.1f} s rss={rss_gb():.1f} GB",
              flush=True)
    del R_all, U_all

    t0 = time.perf_counter()
    # border A = Gll + lam I is only 451 x 451, so diagonalise it once and use
    # the square-root form:  A^{-1} = Q diag(1/d) Q^T  =>  X^T X = Gcq^T A^{-1} Gcq
    # with X = diag(d^{-1/2}) Q^T Gcq.
    d, Q = np.linalg.eigh(Gll + lam * np.eye(L + 1))
    QG = Q.T @ Gcq                                    # (L+1, P)
    Xs = QG / np.sqrt(d)[:, None]
    dsyrk(-1.0, Xs, beta=1.0, c=Gq, trans=1, lower=0, overwrite_c=1)
    Gq[np.diag_indices_from(Gq)] += lam
    t_schur = time.perf_counter() - t0
    print(f"  Schur complement done in {t_schur:.1f} s rss={rss_gb():.1f} GB",
          flush=True)

    t0 = time.perf_counter()
    Cq = cho_factor(Gq, lower=False, overwrite_a=1, check_finite=False)
    t_chol = time.perf_counter() - t0
    print(f"  Cholesky done in {t_chol:.1f} s rss={rss_gb():.1f} GB", flush=True)

    t0 = time.perf_counter()
    QBl = Q.T @ Bl
    rhs_q = Bq - QG.T @ (QBl / d[:, None])
    wq = cho_solve(Cq, rhs_q, check_finite=False)
    wl = Q @ ((QBl - QG @ wq) / d[:, None])
    W = np.zeros((n_x, F))
    W[:, :L] = wl[:L].T
    W[:, L:L + P] = wq.T
    W[:, -1] = wl[-1]
    t_rhs = time.perf_counter() - t0
    del Gq, Gcq, Bq, Bl, Xs, QG
    return W, dict(F=F, n=n, lam=lam, t_alloc=t_alloc, t_build=t_build,
                   t_kernel=t_kernel, t_schur=t_schur, t_chol=t_chol,
                   t_rhs=t_rhs)


def run(N, lam):
    _, Xtr, Xte = exp.load_repo(N)
    n_roll = CAP[N]
    W, info = primal(Xtr, lam)
    starts = np.linspace(8, len(Xte) - n_roll - 2, N_START).astype(int)
    t0 = time.perf_counter()
    pred = exp.rollout_global_multi(W, starts, Xte, n_roll, 3, 3)
    t_roll = time.perf_counter() - t0
    truth = np.stack([Xte[s + 1:s + 1 + n_roll] for s in starts], axis=1)
    v = exp.vps_multi(pred, truth, 0.5)
    info.update(N=N, vps=float(np.median(v)), vps_all=[int(x) for x in v],
                q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)),
                t_roll=t_roll, peak_rss=rss_gb())
    print(f"N={N} lam={lam:g}  VPS median={info['vps']:.1f} "
          f"[{info['q1']:.1f},{info['q3']:.1f}] all={info['vps_all']}  "
          f"peak rss={info['peak_rss']:.1f} GB", flush=True)
    p = f"{OUT}/primal_{N}.json"
    old = json.load(open(p)) if os.path.exists(p) else []
    old.append(info)
    json.dump(old, open(p, "w"), indent=1)
    return info


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    lam = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-6
    t = time.perf_counter()
    run(N, lam)
    print(f"== total {time.perf_counter() - t:.0f} s", flush=True)
