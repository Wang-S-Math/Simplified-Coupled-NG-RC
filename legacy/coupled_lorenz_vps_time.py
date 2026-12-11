# %%
import numpy as np
from numpy import zeros
import matplotlib.pyplot as plt
import time
import random
# fix the random seed so results are reproducible
np.random.seed(42)
random.seed(42)

# import the local modules (make sure the path is correct)

from ngrc_lib.validpt import Vpt
from ngrc_lib.utils import reshape_features
from ngrc_lib.next_gen_rc import NextGenRC
from ngrc_lib.lorenz import LorenzOscillator

# --- paths -----------------------------------------------------------------
# This file lives in legacy/; the datasets live in <repo>/data.  Resolving
# paths against the repository root keeps the script runnable from any working
# directory, and adding legacy/ to sys.path makes `ngrc_lib` findable.
import os
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(_HERE)
DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(_HERE, "outputs")
os.makedirs(RESULTS, exist_ok=True)
import sys
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

vpt = Vpt.vpt3
plt.rcParams.update({'font.size': 6.5})
# #---- generate data for 7 oscillators
xx = np.load(os.path.join(DATA, "llzc7.npz"))
ww1_original, yy = xx['arr_0'], xx['arr_1'][::2]
# #---- generate data for 10 oscillators
# xx = np.load(os.path.join(DATA, "llzc10.npz"))
# ww1_original, yy = xx['arr_0'], xx['arr_1'][::2]

# ----------------------------- load data ---------------------------------
# xx = np.load(os.path.join(DATA, "llzc20.npz"))
# ww1_original, yy = xx['arr_0'], xx['arr_1'][::2]
xx1 = yy[1000:15000]
xx2 = yy[15000:20000]
suo = np.ceil(np.max(xx1) + 1)
xh1 = xx1 / suo
xh2 = xx2 / suo

# global settings (drop the first three regularisation exponents: -0.5, -1.0, -1.5)
alzhishu = np.arange(-1.0, -9.5, -0.5)   # from -2.0 to -9.5, step -0.5
alwhen = 10 ** alzhishu
qstart = 100
l1, l2 = xh1.shape
Sm = int(l2 / 3)
xh1_rs = reshape_features(xh1)

# store summary statistics (mean training time)
stats = {
    'NG-RC': {'train_times': []},
    'ING-RC': {'train_times': []},
    'SCNG-RC': {'train_times': []},
    'ACNG-RC': {'train_times': []},
    'ZCNG-RC': {'train_times': []},
    'JCNG-RC': {'train_times': []},
    'RCNG-RC': {'train_times': []},
    'CNG-RC': {'train_times': []}   # newly added
}

# =============================== 1. NG-RC ===============================
print("\n===== 1. NG-RC =====")
A_ng = NextGenRC()
yc1 = A_ng.run_all(xh1, dt=1, grla=1e-6)
print("NG-RC initial VPT:", vpt(yc1[100:], xh2, 0.5))

qxx = xh1[qstart+1:]
qRR = A_ng.RR[qstart:-1]
rrr = A_ng.RR[-1].copy()
vpt11 = []
train_times_ng = []

for alw in alwhen:
    t_train = time.time()
    wout = A_ng.solve(qxx, qRR, alw)
    t_train_end = time.time()
    train_times_ng.append(t_train_end - t_train)
    yc = A_ng.predict(rrr, wout, 2000)
    af = vpt(yc[100:], xh2, 0.5)
    vpt11.append(af)
    print(alw, ' ', A_ng.wu.max(0), af)

stats['NG-RC']['train_times'] = train_times_ng

# =============================== 2. ING-RC ===============================
print("\n===== 2. ING-RC =====")
A_ing = []
yc2 = zeros((1100, 3*Sm))
for ii in range(Sm):
    A_ing.append(NextGenRC())
    yc2[:, ii*3:(ii+1)*3] = A_ing[ii].run_all(xh1_rs[ii], dt=1, grla=1e-6)
print("ING-RC initial VPT:", vpt(yc2[100:], xh2, 0.5))

vpt12 = []
yc_ing = zeros((2100, 3*Sm))
train_times_ing = []

for alw in alwhen:
    t_train = time.time()
    wouts = []
    for ii in range(Sm):
        qxx_i = xh1_rs[ii][qstart+1:]
        qRR_i = A_ing[ii].RR[qstart:-1]
        wout = A_ing[ii].solve(qxx_i, qRR_i, alw)
        wouts.append(wout)
    t_train_end = time.time()
    train_times_ing.append(t_train_end - t_train)
    for ii in range(Sm):
        rrr_i = A_ing[ii].RR[-1].copy()
        yc_ing[:, ii*3:(ii+1)*3] = A_ing[ii].predict(rrr_i, wouts[ii], 2000)
    af = vpt(yc_ing[100:], xh2, 0.5)
    vpt12.append(af)
    print(alw, ' ', A_ing[0].wu.max(0), af)

stats['ING-RC']['train_times'] = train_times_ing

# =============================== 3. SCNG-RC (original coupling) ===============================
print("\n===== 3. SCNG-RC (original coupling) =====")
cc_sc = []
for ii in range(Sm):
    zz = []
    for jj in range(Sm):
        if ww1_original[ii, jj] > 0.01:
            zz.append(jj)
    cc_sc.append(zz)

dLt, dt, start, qstart, grla, n = 3, 1, 80, 100, 1e-6, 1000
n_lin = dLt * 3
n_quad1 = int((n_lin + 1) * n_lin / 2)
n_quad2_sc = np.zeros(Sm, dtype=int)
n_lin2_sc = np.zeros(Sm, dtype=int)
for ii in range(Sm):
    n_lin2_sc[ii] = len(cc_sc[ii]) * n_lin
    n_quad2_sc[ii] = n_lin * len(cc_sc[ii]) * n_lin
n_total_sc = n_lin + n_lin2_sc + n_quad1 + n_quad2_sc + 1

RR_sc = []
for ii in range(Sm):
    RR_sc.append(np.zeros((l1, n_total_sc[ii])))

for zz in range(Sm):
    olin = np.c_[xh1_rs[zz][start:,:],
                 xh1_rs[zz][start-dt:-dt,:],
                 xh1_rs[zz][start-2*dt:-2*dt,:]]
    RR_sc[zz][start:,:n_lin] = olin

for zz in range(Sm):
    xu = n_lin
    for ij in cc_sc[zz]:
        RR_sc[zz][:, xu:xu+n_lin] = RR_sc[ij][:, :n_lin]
        xu += n_lin
    for i in range(n_lin):
        for j in range(i, n_lin):
            RR_sc[zz][start:, xu] = RR_sc[zz][start:,:n_lin][:,i] * RR_sc[zz][start:,:n_lin][:,j]
            xu += 1
    for i in range(n_lin):
        for ij in cc_sc[zz]:
            for j in range(n_lin):
                RR_sc[zz][:, xu] = RR_sc[zz][:, i] * RR_sc[ij][:, j]
                xu += 1
    RR_sc[zz][:, xu] = 1

qrr_sc = [RR_sc[ii][qstart:-1] for ii in range(Sm)]
qxx_sc = [xh1_rs[ii][qstart+1:] for ii in range(Sm)]
rrzhong_init = [RR_sc[ii][-1].copy() for ii in range(Sm)]

vpt13 = []
train_times_sc = []

for alw in alwhen:
    t_train = time.time()
    wouts_sc = []
    for ii in range(Sm):
        wout = A_ing[ii].solve(qxx_sc[ii], qrr_sc[ii], alw)
        wouts_sc.append(wout)
    t_train_end = time.time()
    train_times_sc.append(t_train_end - t_train)
    rrzhong = [row.copy() for row in rrzhong_init]
    yc_sc = np.zeros((Sm, 100+n, 3))
    yc_sc[:, :100] = xh1_rs[:, -100:]
    for it in range(100, 100+n):
        for zz in range(Sm):
            yc_sc[zz][it] = wouts_sc[zz] @ rrzhong[zz]
        for zz in range(Sm):
            olin = np.r_[yc_sc[zz][it, :], yc_sc[zz][it-dt, :], yc_sc[zz][it-2*dt, :]]
            rrzhong[zz][:n_lin] = olin
        for zz in range(Sm):
            xu = n_lin
            for ij in cc_sc[zz]:
                rrzhong[zz][xu:xu+n_lin] = rrzhong[ij][:n_lin]
                xu += n_lin
            for i1 in range(n_lin):
                for i2 in range(i1, n_lin):
                    rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[zz][i2]
                    xu += 1
            for i1 in range(n_lin):
                for ij in cc_sc[zz]:
                    for jj in range(n_lin):
                        rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[ij][jj]
                        xu += 1
    yct = reshape_features(yc_sc)
    af = vpt(yct[100:], xh2, 0.5)
    vpt13.append(af)
    print(alw, ' ', A_ing[0].wu.max(0), af)

stats['SCNG-RC']['train_times'] = train_times_sc

# =============================== 4. ACNG-RC (fully connected) ===============================
print("\n===== 4. ACNG-RC (fully connected) =====")
ww1_ac = np.ones((Sm, Sm)) - np.eye(Sm)
cc_ac = []
for ii in range(Sm):
    zz = []
    for jj in range(Sm):
        if ww1_ac[ii, jj] > 0.01:
            zz.append(jj)
    cc_ac.append(zz)

n_lin2_ac = np.zeros(Sm, dtype=int)
n_quad2_ac = np.zeros(Sm, dtype=int)
for ii in range(Sm):
    n_lin2_ac[ii] = len(cc_ac[ii]) * n_lin
    n_quad2_ac[ii] = n_lin * len(cc_ac[ii]) * n_lin
n_total_ac = n_lin + n_lin2_ac + n_quad1 + n_quad2_ac + 1

RR_ac = []
for ii in range(Sm):
    RR_ac.append(np.zeros((l1, n_total_ac[ii])))

for zz in range(Sm):
    olin = np.c_[xh1_rs[zz][start:,:],
                 xh1_rs[zz][start-dt:-dt,:],
                 xh1_rs[zz][start-2*dt:-2*dt,:]]
    RR_ac[zz][start:,:n_lin] = olin

for zz in range(Sm):
    xu = n_lin
    for ij in cc_ac[zz]:
        RR_ac[zz][:, xu:xu+n_lin] = RR_ac[ij][:, :n_lin]
        xu += n_lin
    for i in range(n_lin):
        for j in range(i, n_lin):
            RR_ac[zz][start:, xu] = RR_ac[zz][start:,:n_lin][:,i] * RR_ac[zz][start:,:n_lin][:,j]
            xu += 1
    for i in range(n_lin):
        for ij in cc_ac[zz]:
            for j in range(n_lin):
                RR_ac[zz][:, xu] = RR_ac[zz][:, i] * RR_ac[ij][:, j]
                xu += 1
    RR_ac[zz][:, xu] = 1

qrr_ac = [RR_ac[ii][qstart:-1] for ii in range(Sm)]
qxx_ac = [xh1_rs[ii][qstart+1:] for ii in range(Sm)]
rrzhong_ac_init = [RR_ac[ii][-1].copy() for ii in range(Sm)]

vpt14 = []
train_times_ac = []

for alw in alwhen:
    t_train = time.time()
    wouts_ac = []
    for ii in range(Sm):
        wout = A_ing[ii].solve(qxx_ac[ii], qrr_ac[ii], alw)
        wouts_ac.append(wout)
    t_train_end = time.time()
    train_times_ac.append(t_train_end - t_train)
    rrzhong = [row.copy() for row in rrzhong_ac_init]
    yc_ac = np.zeros((Sm, 100+n, 3))
    yc_ac[:, :100] = xh1_rs[:, -100:]
    for it in range(100, 100+n):
        for zz in range(Sm):
            yc_ac[zz][it] = wouts_ac[zz] @ rrzhong[zz]
        for zz in range(Sm):
            olin = np.r_[yc_ac[zz][it, :], yc_ac[zz][it-dt, :], yc_ac[zz][it-2*dt, :]]
            rrzhong[zz][:n_lin] = olin
        for zz in range(Sm):
            xu = n_lin
            for ij in cc_ac[zz]:
                rrzhong[zz][xu:xu+n_lin] = rrzhong[ij][:n_lin]
                xu += n_lin
            for i1 in range(n_lin):
                for i2 in range(i1, n_lin):
                    rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[zz][i2]
                    xu += 1
            for i1 in range(n_lin):
                for ij in cc_ac[zz]:
                    for jj in range(n_lin):
                        rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[ij][jj]
                        xu += 1
    yct = reshape_features(yc_ac)
    af = vpt(yct[100:], xh2, 0.5)
    vpt14.append(af)
    print(alw, ' ', A_ing[0].wu.max(0), af)

stats['ACNG-RC']['train_times'] = train_times_ac

# ========== helper: randomly add/remove edges ==========
def add_edges(matrix, num_edges=2):
    new_mat = matrix.copy()
    Sm = matrix.shape[0]
    possible = [(i, j) for i in range(Sm) for j in range(Sm) if i != j and new_mat[i, j] == 0]
    chosen = np.random.choice(len(possible), size=num_edges, replace=False)
    for idx in chosen:
        i, j = possible[idx]
        new_mat[i, j] = 1.0
    return new_mat

def remove_edges(matrix, num_edges=2):
    new_mat = matrix.copy()
    Sm = matrix.shape[0]
    existing = [(i, j) for i in range(Sm) for j in range(Sm) if i != j and new_mat[i, j] > 0]
    chosen = np.random.choice(len(existing), size=num_edges, replace=False)
    for idx in chosen:
        i, j = existing[idx]
        new_mat[i, j] = 0.0
    return new_mat

# =============================== 5. ZCNG-RC (add 2 edges, average of 5 runs) ===============================
print("\n===== 5. ZCNG-RC (original + 2 random edges, average over 5 runs) =====")
n_runs = 5
vpt15_acc = np.zeros(len(alwhen))
train_times_zc_acc = np.zeros(len(alwhen))
for run in range(n_runs):
    print(f"  Run {run+1}/{n_runs}")
    ww1_zc = add_edges(ww1_original, num_edges=2)
    cc_zc = []
    for ii in range(Sm):
        zz = []
        for jj in range(Sm):
            if ww1_zc[ii, jj] > 0.01:
                zz.append(jj)
        cc_zc.append(zz)
    n_lin2_zc = np.zeros(Sm, dtype=int)
    n_quad2_zc = np.zeros(Sm, dtype=int)
    for ii in range(Sm):
        n_lin2_zc[ii] = len(cc_zc[ii]) * n_lin
        n_quad2_zc[ii] = n_lin * len(cc_zc[ii]) * n_lin
    n_total_zc = n_lin + n_lin2_zc + n_quad1 + n_quad2_zc + 1
    RR_zc = []
    for ii in range(Sm):
        RR_zc.append(np.zeros((l1, n_total_zc[ii])))
    for zz in range(Sm):
        olin = np.c_[xh1_rs[zz][start:,:],
                     xh1_rs[zz][start-dt:-dt,:],
                     xh1_rs[zz][start-2*dt:-2*dt,:]]
        RR_zc[zz][start:,:n_lin] = olin
    for zz in range(Sm):
        xu = n_lin
        for ij in cc_zc[zz]:
            RR_zc[zz][:, xu:xu+n_lin] = RR_zc[ij][:, :n_lin]
            xu += n_lin
        for i in range(n_lin):
            for j in range(i, n_lin):
                RR_zc[zz][start:, xu] = RR_zc[zz][start:,:n_lin][:,i] * RR_zc[zz][start:,:n_lin][:,j]
                xu += 1
        for i in range(n_lin):
            for ij in cc_zc[zz]:
                for j in range(n_lin):
                    RR_zc[zz][:, xu] = RR_zc[zz][:, i] * RR_zc[ij][:, j]
                    xu += 1
        RR_zc[zz][:, xu] = 1
    qrr_zc = [RR_zc[ii][qstart:-1] for ii in range(Sm)]
    qxx_zc = [xh1_rs[ii][qstart+1:] for ii in range(Sm)]
    vpt_run = []
    train_run = []
    for idx, alw in enumerate(alwhen):
        t_train = time.time()
        wouts_zc = []
        for ii in range(Sm):
            wout = A_ing[ii].solve(qxx_zc[ii], qrr_zc[ii], alw)
            wouts_zc.append(wout)
        t_train_end = time.time()
        train_run.append(t_train_end - t_train)
        rrzhong = [RR_zc[ii][-1].copy() for ii in range(Sm)]
        yc = np.zeros((Sm, 100+n, 3))
        yc[:, :100] = xh1_rs[:, -100:]
        for it in range(100, 100+n):
            for zz in range(Sm):
                yc[zz][it] = wouts_zc[zz] @ rrzhong[zz]
            for zz in range(Sm):
                olin = np.r_[yc[zz][it, :], yc[zz][it-dt, :], yc[zz][it-2*dt, :]]
                rrzhong[zz][:n_lin] = olin
            for zz in range(Sm):
                xu = n_lin
                for ij in cc_zc[zz]:
                    rrzhong[zz][xu:xu+n_lin] = rrzhong[ij][:n_lin]
                    xu += n_lin
                for i1 in range(n_lin):
                    for i2 in range(i1, n_lin):
                        rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[zz][i2]
                        xu += 1
                for i1 in range(n_lin):
                    for ij in cc_zc[zz]:
                        for jj in range(n_lin):
                            rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[ij][jj]
                            xu += 1
        yct = reshape_features(yc)
        af = vpt(yct[100:], xh2, 0.5)
        vpt_run.append(af)
    vpt15_acc += np.array(vpt_run)
    train_times_zc_acc += np.array(train_run)

vpt15 = vpt15_acc / n_runs
train_times_zc = train_times_zc_acc / n_runs
stats['ZCNG-RC']['train_times'] = train_times_zc.tolist()
print("ZCNG-RC average VPS (over 5 runs):", vpt15[:3])

# =============================== 6. JCNG-RC (remove 2 edges, average of 5 runs) ===============================
print("\n===== 6. JCNG-RC (original - 2 random edges, average over 5 runs) =====")
vpt16_acc = np.zeros(len(alwhen))
train_times_jc_acc = np.zeros(len(alwhen))
for run in range(n_runs):
    print(f"  Run {run+1}/{n_runs}")
    ww1_jc = remove_edges(ww1_original, num_edges=2)
    cc_jc = []
    for ii in range(Sm):
        zz = []
        for jj in range(Sm):
            if ww1_jc[ii, jj] > 0.01:
                zz.append(jj)
        cc_jc.append(zz)
    n_lin2_jc = np.zeros(Sm, dtype=int)
    n_quad2_jc = np.zeros(Sm, dtype=int)
    for ii in range(Sm):
        n_lin2_jc[ii] = len(cc_jc[ii]) * n_lin
        n_quad2_jc[ii] = n_lin * len(cc_jc[ii]) * n_lin
    n_total_jc = n_lin + n_lin2_jc + n_quad1 + n_quad2_jc + 1
    RR_jc = []
    for ii in range(Sm):
        RR_jc.append(np.zeros((l1, n_total_jc[ii])))
    for zz in range(Sm):
        olin = np.c_[xh1_rs[zz][start:,:],
                     xh1_rs[zz][start-dt:-dt,:],
                     xh1_rs[zz][start-2*dt:-2*dt,:]]
        RR_jc[zz][start:,:n_lin] = olin
    for zz in range(Sm):
        xu = n_lin
        for ij in cc_jc[zz]:
            RR_jc[zz][:, xu:xu+n_lin] = RR_jc[ij][:, :n_lin]
            xu += n_lin
        for i in range(n_lin):
            for j in range(i, n_lin):
                RR_jc[zz][start:, xu] = RR_jc[zz][start:,:n_lin][:,i] * RR_jc[zz][start:,:n_lin][:,j]
                xu += 1
        for i in range(n_lin):
            for ij in cc_jc[zz]:
                for j in range(n_lin):
                    RR_jc[zz][:, xu] = RR_jc[zz][:, i] * RR_jc[ij][:, j]
                    xu += 1
        RR_jc[zz][:, xu] = 1
    qrr_jc = [RR_jc[ii][qstart:-1] for ii in range(Sm)]
    qxx_jc = [xh1_rs[ii][qstart+1:] for ii in range(Sm)]
    vpt_run = []
    train_run = []
    for idx, alw in enumerate(alwhen):
        t_train = time.time()
        wouts_jc = []
        for ii in range(Sm):
            wout = A_ing[ii].solve(qxx_jc[ii], qrr_jc[ii], alw)
            wouts_jc.append(wout)
        t_train_end = time.time()
        train_run.append(t_train_end - t_train)
        rrzhong = [RR_jc[ii][-1].copy() for ii in range(Sm)]
        yc = np.zeros((Sm, 100+n, 3))
        yc[:, :100] = xh1_rs[:, -100:]
        for it in range(100, 100+n):
            for zz in range(Sm):
                yc[zz][it] = wouts_jc[zz] @ rrzhong[zz]
            for zz in range(Sm):
                olin = np.r_[yc[zz][it, :], yc[zz][it-dt, :], yc[zz][it-2*dt, :]]
                rrzhong[zz][:n_lin] = olin
            for zz in range(Sm):
                xu = n_lin
                for ij in cc_jc[zz]:
                    rrzhong[zz][xu:xu+n_lin] = rrzhong[ij][:n_lin]
                    xu += n_lin
                for i1 in range(n_lin):
                    for i2 in range(i1, n_lin):
                        rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[zz][i2]
                        xu += 1
                for i1 in range(n_lin):
                    for ij in cc_jc[zz]:
                        for jj in range(n_lin):
                            rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[ij][jj]
                            xu += 1
        yct = reshape_features(yc)
        af = vpt(yct[100:], xh2, 0.5)
        vpt_run.append(af)
    vpt16_acc += np.array(vpt_run)
    train_times_jc_acc += np.array(train_run)

vpt16 = vpt16_acc / n_runs
train_times_jc = train_times_jc_acc / n_runs
stats['JCNG-RC']['train_times'] = train_times_jc.tolist()
print("JCNG-RC average VPS (over 5 runs):", vpt16[:3])

# =============================== 7. RCNG-RC (random rewiring, same edge count, average of 5 runs) ===============================
print("\n===== 7. RCNG-RC (random rewiring, same edges, average over 5 runs) =====")
original_edges = np.sum(ww1_original > 0) - np.trace(ww1_original > 0)
print(f"Original graph has {original_edges} directed edges")
vpt17_acc = np.zeros(len(alwhen))
train_times_rc_acc = np.zeros(len(alwhen))
for run in range(n_runs):
    print(f"  Run {run+1}/{n_runs}")
    ww1_rc = np.zeros((Sm, Sm))
    all_positions = [(i, j) for i in range(Sm) for j in range(Sm) if i != j]
    chosen = np.random.choice(len(all_positions), size=original_edges, replace=False)
    for idx in chosen:
        i, j = all_positions[idx]
        ww1_rc[i, j] = 1.0
    cc_rc = []
    for ii in range(Sm):
        zz = []
        for jj in range(Sm):
            if ww1_rc[ii, jj] > 0.01:
                zz.append(jj)
        cc_rc.append(zz)
    n_lin2_rc = np.zeros(Sm, dtype=int)
    n_quad2_rc = np.zeros(Sm, dtype=int)
    for ii in range(Sm):
        n_lin2_rc[ii] = len(cc_rc[ii]) * n_lin
        n_quad2_rc[ii] = n_lin * len(cc_rc[ii]) * n_lin
    n_total_rc = n_lin + n_lin2_rc + n_quad1 + n_quad2_rc + 1
    RR_rc = []
    for ii in range(Sm):
        RR_rc.append(np.zeros((l1, n_total_rc[ii])))
    for zz in range(Sm):
        olin = np.c_[xh1_rs[zz][start:,:],
                     xh1_rs[zz][start-dt:-dt,:],
                     xh1_rs[zz][start-2*dt:-2*dt,:]]
        RR_rc[zz][start:,:n_lin] = olin
    for zz in range(Sm):
        xu = n_lin
        for ij in cc_rc[zz]:
            RR_rc[zz][:, xu:xu+n_lin] = RR_rc[ij][:, :n_lin]
            xu += n_lin
        for i in range(n_lin):
            for j in range(i, n_lin):
                RR_rc[zz][start:, xu] = RR_rc[zz][start:,:n_lin][:,i] * RR_rc[zz][start:,:n_lin][:,j]
                xu += 1
        for i in range(n_lin):
            for ij in cc_rc[zz]:
                for j in range(n_lin):
                    RR_rc[zz][:, xu] = RR_rc[zz][:, i] * RR_rc[ij][:, j]
                    xu += 1
        RR_rc[zz][:, xu] = 1
    qrr_rc = [RR_rc[ii][qstart:-1] for ii in range(Sm)]
    qxx_rc = [xh1_rs[ii][qstart+1:] for ii in range(Sm)]
    vpt_run = []
    train_run = []
    for idx, alw in enumerate(alwhen):
        t_train = time.time()
        wouts_rc = []
        for ii in range(Sm):
            wout = A_ing[ii].solve(qxx_rc[ii], qrr_rc[ii], alw)
            wouts_rc.append(wout)
        t_train_end = time.time()
        train_run.append(t_train_end - t_train)
        rrzhong = [RR_rc[ii][-1].copy() for ii in range(Sm)]
        yc = np.zeros((Sm, 100+n, 3))
        yc[:, :100] = xh1_rs[:, -100:]
        for it in range(100, 100+n):
            for zz in range(Sm):
                yc[zz][it] = wouts_rc[zz] @ rrzhong[zz]
            for zz in range(Sm):
                olin = np.r_[yc[zz][it, :], yc[zz][it-dt, :], yc[zz][it-2*dt, :]]
                rrzhong[zz][:n_lin] = olin
            for zz in range(Sm):
                xu = n_lin
                for ij in cc_rc[zz]:
                    rrzhong[zz][xu:xu+n_lin] = rrzhong[ij][:n_lin]
                    xu += n_lin
                for i1 in range(n_lin):
                    for i2 in range(i1, n_lin):
                        rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[zz][i2]
                        xu += 1
                for i1 in range(n_lin):
                    for ij in cc_rc[zz]:
                        for jj in range(n_lin):
                            rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[ij][jj]
                            xu += 1
        yct = reshape_features(yc)
        af = vpt(yct[100:], xh2, 0.5)
        vpt_run.append(af)
    vpt17_acc += np.array(vpt_run)
    train_times_rc_acc += np.array(train_run)

vpt17 = vpt17_acc / n_runs
train_times_rc = train_times_rc_acc / n_runs
stats['RCNG-RC']['train_times'] = train_times_rc.tolist()
print("RCNG-RC average VPS (over 5 runs):", vpt17[:3])

# =============================== 8. CNG-RC (new) ===============================
print("\n===== 8. CNG-RC (coupling with neighbors' linear and quadratic features) =====")
# use the original coupling matrix ww1_original to define the in-neighbours
cc_cng = []
for ii in range(Sm):
    zz = []
    for jj in range(Sm):
        if ww1_original[ii, jj] > 0.01:
            zz.append(jj)
    cc_cng.append(zz)

# feature-count computation
n_lin_self = dLt * 3
n_quad_self = int((n_lin_self + 1) * n_lin_self / 2)
n_lin_nei = n_lin_self
n_quad_nei = n_quad_self
n_cross = n_lin_self * n_lin_self
n_cross_nei = n_lin_self * n_lin_nei   # between distinct neighbours: u_j*u_j' (j != j')

n_total_cng = []
for ii in range(Sm):
    num_nei = len(cc_cng[ii])
    n_terms = (n_lin_self + n_quad_self +
            num_nei * (n_lin_nei + n_quad_nei + n_cross) +
            num_nei * (num_nei - 1) // 2 * n_cross_nei + 1)   # fix: add the distinct-neighbour cross terms
    n_total_cng.append(n_terms)

RR_cng = []
for ii in range(Sm):
    RR_cng.append(np.zeros((l1, n_total_cng[ii])))

# build the regression matrix
for zz in range(Sm):
    # self linear terms
    olin_self = np.c_[xh1_rs[zz][start:,:],
                      xh1_rs[zz][start-dt:-dt,:],
                      xh1_rs[zz][start-2*dt:-2*dt,:]]
    RR_cng[zz][start:, :n_lin_self] = olin_self
    # self quadratic terms
    xu = n_lin_self
    for i in range(n_lin_self):
        for j in range(i, n_lin_self):
            RR_cng[zz][start:, xu] = olin_self[:, i] * olin_self[:, j]
            xu += 1
    # neighbour features
    for ij in cc_cng[zz]:
        # neighbour linear terms
        olin_nei = np.c_[xh1_rs[ij][start:,:],
                         xh1_rs[ij][start-dt:-dt,:],
                         xh1_rs[ij][start-2*dt:-2*dt,:]]
        RR_cng[zz][start:, xu:xu+n_lin_nei] = olin_nei
        xu += n_lin_nei
        # neighbour quadratic terms
        for i in range(n_lin_nei):
            for j in range(i, n_lin_nei):
                RR_cng[zz][start:, xu] = olin_nei[:, i] * olin_nei[:, j]
                xu += 1
        # cross terms: self linear x neighbour linear
        for i in range(n_lin_self):
            for j in range(n_lin_nei):
                RR_cng[zz][start:, xu] = olin_self[:, i] * olin_nei[:, j]
                xu += 1
    # fix: cross terms between distinct neighbours u_j*u_j' (j < j'); previously
    # missing -- exactly 81 features at the benchmark in-degree M = 2
    for a in range(len(cc_cng[zz])):
        for b in range(a + 1, len(cc_cng[zz])):
            oa = np.c_[xh1_rs[cc_cng[zz][a]][start:,:],
                       xh1_rs[cc_cng[zz][a]][start-dt:-dt,:],
                       xh1_rs[cc_cng[zz][a]][start-2*dt:-2*dt,:]]
            ob = np.c_[xh1_rs[cc_cng[zz][b]][start:,:],
                       xh1_rs[cc_cng[zz][b]][start-dt:-dt,:],
                       xh1_rs[cc_cng[zz][b]][start-2*dt:-2*dt,:]]
            for i in range(n_lin_self):
                for j in range(n_lin_nei):
                    RR_cng[zz][start:, xu] = oa[:, i] * ob[:, j]
                    xu += 1
    # bias
    RR_cng[zz][start:, xu] = 1

qrr_cng = [RR_cng[ii][qstart:-1] for ii in range(Sm)]
qxx_cng = [xh1_rs[ii][qstart+1:] for ii in range(Sm)]
rrzhong_cng_init = [RR_cng[ii][-1].copy() for ii in range(Sm)]

vpt18 = []
train_times_cng = []
for alw in alwhen:
    t_train = time.time()
    wouts_cng = []
    for ii in range(Sm):
        wout = A_ing[ii].solve(qxx_cng[ii], qrr_cng[ii], alw)
        wouts_cng.append(wout)
    t_train_end = time.time()
    train_times_cng.append(t_train_end - t_train)
    # prediction stage
    rrzhong = [row.copy() for row in rrzhong_cng_init]
    yc = np.zeros((Sm, 100+n, 3))
    yc[:, :100] = xh1_rs[:, -100:]
    for it in range(100, 100+n):
        for zz in range(Sm):
            yc[zz][it] = wouts_cng[zz] @ rrzhong[zz]
        # update the regression state of every oscillator
        for zz in range(Sm):
            olin_self = np.r_[yc[zz][it, :], yc[zz][it-dt, :], yc[zz][it-2*dt, :]]
            rrzhong[zz][:n_lin_self] = olin_self
        for zz in range(Sm):
            xu = n_lin_self
            # self quadratic terms
            for i1 in range(n_lin_self):
                for i2 in range(i1, n_lin_self):
                    rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[zz][i2]
                    xu += 1
            # neighbour features
            for ij in cc_cng[zz]:
                # neighbour linear terms
                rrzhong[zz][xu:xu+n_lin_nei] = rrzhong[ij][:n_lin_nei]
                xu += n_lin_nei
                # neighbour quadratic terms
                for i1 in range(n_lin_nei):
                    for i2 in range(i1, n_lin_nei):
                        rrzhong[zz][xu] = rrzhong[ij][i1] * rrzhong[ij][i2]
                        xu += 1
                # cross terms
                for i1 in range(n_lin_self):
                    for jj in range(n_lin_nei):
                        rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[ij][jj]
                        xu += 1
            # fix: cross terms between distinct neighbours (same column order
            # as on the fit side)
            for a in range(len(cc_cng[zz])):
                for b in range(a + 1, len(cc_cng[zz])):
                    ia = cc_cng[zz][a]
                    ib = cc_cng[zz][b]
                    for i1 in range(n_lin_self):
                        for jj in range(n_lin_nei):
                            rrzhong[zz][xu] = rrzhong[ia][i1] * rrzhong[ib][jj]
                            xu += 1
            # bias
            rrzhong[zz][xu] = 1
    yct = reshape_features(yc)
    af = vpt(yct[100:], xh2, 0.5)
    vpt18.append(af)
    print(alw, ' ', A_ing[0].wu.max(0), af)

stats['CNG-RC']['train_times'] = train_times_cng

# =============================== plot: VPS comparison curves (8 curves) ===============================
plt.figure(dpi=300, figsize=(17/2.54, 5/2.54))
plt.plot(vpt11, 'r', label='NG-RC')
plt.plot(vpt12, 'b', label='ING-RC')
plt.plot(vpt13, 'g*-', label='SCNG-RC', markersize=6)   # add star markers
plt.plot(vpt14, 'c', label='ACNG-RC')
plt.plot(vpt15, 'm', label='ZCNG-RC (+2 edges, avg 5 runs)')
plt.plot(vpt16, 'orange', label='JCNG-RC (-2 edges, avg 5 runs)')
plt.plot(vpt17, 'purple', label='RCNG-RC (random same edges, avg 5 runs)')
plt.plot(vpt18, 'brown', label='CNG-RC')
plt.xlabel('$\\lg(\\lambda)$')
plt.ylabel('VPS')
plt.legend(loc='upper left')   # legend in the upper-left corner
plt.xticks(range(len(alzhishu)), alzhishu)
plt.title(f"Comparison of eight methods ({Sm} oscillators) - VPS")
plt.show()

# =============================== training-time comparison ===============================
print("\n" + "="*80)
print("training time of the eight methods (mean, milliseconds)")
print("="*80)
print(f"{'method':<15} {'mean training time (ms)':<20}")
print("-"*80)
for name, data in stats.items():
    avg_train = np.mean(data['train_times']) * 1000 if data['train_times'] else 0
    print(f"{name:<15} {avg_train:<20.2f}")
print("="*80)

plt.figure(dpi=150, figsize=(12, 5))
methods = list(stats.keys())
train_means = [np.mean(stats[m]['train_times']) * 1000 for m in methods]
bars = plt.bar(methods, train_means, color='skyblue')
plt.ylabel('Average Training Time (ms)', fontsize=13)
plt.title('Training Time Comparison of Eight Methods', fontsize=14)
plt.xticks(rotation=45, ha='right', fontsize=12)
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.02 * max(train_means),
             f'{height:.1f}', ha='center', va='bottom', fontsize=12)
plt.tight_layout()
plt.show()
# save the VPS results
ts = time.strftime('%Y%m%d%H%M%S', time.localtime())
np.savez(os.path.join(RESULTS, f"vpt_{Sm}methods_{ts}.npz"),
         alzhishu=alzhishu,
         vpt11=vpt11, vpt12=vpt12, vpt13=vpt13, vpt14=vpt14,
         vpt15=vpt15, vpt16=vpt16, vpt17=vpt17, vpt18=vpt18)
print(f"\nVPS results saved to legacy/outputs/vpt_{Sm}methods_{ts}.npz")