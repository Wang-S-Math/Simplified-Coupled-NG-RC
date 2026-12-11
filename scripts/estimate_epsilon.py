# -*- coding: utf-8 -*-
"""Recover the coupling strength epsilon from a stored trajectory.

Model:   du_i/dt = f(u_i) + eps * sum_j w_ij * Gamma (u_j - u_i),  Gamma_21 = 1
so for the second component of every node,

    dy_i/dt - f_y(u_i) = eps * s_i(t),   s_i(t) = sum_j w_ij (x_j(t) - x_i(t))

epsilon is obtained by least squares on each node (nodes with in-degree 0
carry no information and are skipped).  A high-order local-polynomial
derivative keeps the truncation error below the signal.

Usage:
    python scripts/estimate_epsilon.py 7
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.signal import savgol_filter


def estimate(path: str, dt: float = 0.02, window: int = 9, order: int = 5):
    d = np.load(path)
    W, X = d["arr_0"], d["arr_1"][::2]
    N = W.shape[0]
    Yd = np.stack([savgol_filter(X[:, k], window, order, deriv=1, delta=dt)
                   for k in range(X.shape[1])], axis=1)
    x, y, z = X[:, 0::3], X[:, 1::3], X[:, 2::3]
    fy = -y + 28.0 * x - x * z
    S = np.einsum("ij,tij->ti", W, x[:, None, :] - x[:, :, None])
    rows = []
    for i in range(N):
        if W[i].sum() == 0:
            rows.append((i, 0, np.nan, np.nan))
            continue
        resid = Yd[:, 1::3][:, i] - fy[:, i]
        eps = float((S[:, i] * resid).sum() / (S[:, i] ** 2).sum())
        rms = float(np.sqrt(np.mean((resid - eps * S[:, i]) ** 2)))
        rows.append((i, int(W[i].sum()), eps, rms))
    return rows


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    Ns = [int(a) for a in sys.argv[1:]] or [7, 10, 20, 50]
    for N in Ns:
        rows = estimate(os.path.join(root, "data", f"llzc{N}.npz"))
        eps = np.array([r[2] for r in rows], float)
        good = eps[~np.isnan(eps)]
        print(f"N={N:3d}  eps_hat = {good.mean():.4f} +- {good.std():.1e}   "
              f"mean residual rms = {np.nanmean([r[3] for r in rows]):.1e}   "
              f"(skipped {len(eps) - len(good)} node(s) with in-degree 0)")
        if N == 7:
            for i, deg, e, r in rows:
                print(f"    node {i}: in-degree {deg}, eps = {e:.4f}, rms = {r:.1e}")


if __name__ == "__main__":
    main()
