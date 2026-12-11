# ============================================================
# Granger-causality inference + VPT for different false-positive counts
#   thresholds: rho = 0.1, 0.05, 0.01
#   colour-coded topology: TP=green, FP=red, FN=grey, true edge=blue
#   lambda sweep per network, report the best VPT
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
import itertools
import time
import warnings

warnings.filterwarnings('ignore', category=RuntimeWarning)

from ngrc_lib.validpt import Vpt
from ngrc_lib.utils import reshape_features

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
np.random.seed(42)

# ============================================================
# 1. load data
# ============================================================
xx = np.load(os.path.join(DATA, "llzc7.npz"))
ww1, yy = xx['arr_0'], xx['arr_1'][::2]

xx1 = yy[1000:15000]
xx2 = yy[15000:20000]
suo = np.ceil(np.max(xx1) + 1)
xh1 = xx1 / suo
xh2 = xx2 / suo

N = ww1.shape[0]
L_state = 3
xh1_rs = reshape_features(xh1)
print(f'N = {N}, T_train = {xh1_rs.shape[1]}, L_state = {L_state}')

# true undirected edges
W_sym = np.maximum(ww1, ww1.T).astype(int)
np.fill_diagonal(W_sym, 0)
n_edges_true = int(W_sym.sum() / 2)
print(f'True undirected edges: {n_edges_true}')
print(f'Degrees: {W_sym.sum(axis=1)}')

true_edges = set()
for i in range(N):
    for j in range(i+1, N):
        if W_sym[i, j] == 1:
            true_edges.add((i, j))
print(f'True edges: {sorted(true_edges)}')

# ============================================================
# 2. global settings
# ============================================================
dLt = 3
dt = 1
start = 80
qstart = 100
lam_infer = 1e-3
n_pred = 1000

# ============================================================
# 3. build features + train + predict
# ============================================================
def build_features(xh1_rs, cc, grla, start, qstart, n_pred):
    Sm = len(cc)
    l1 = xh1_rs.shape[1]
    n_lin = dLt * 3

    n_total = []
    for ii in range(Sm):
        n_lin_self = n_lin
        n_lin_neigh = len(cc[ii]) * n_lin
        n_quad_self = int((n_lin + 1) * n_lin / 2)
        n_cross = n_lin * len(cc[ii]) * n_lin
        n_total.append(n_lin_self + n_lin_neigh + n_quad_self + n_cross + 1)

    RR = [np.zeros((l1, n_total[ii])) for ii in range(Sm)]
    for zz in range(Sm):
        olin = np.c_[xh1_rs[zz][start:, :],
                     xh1_rs[zz][start-dt:-dt, :],
                     xh1_rs[zz][start-2*dt:-2*dt, :]]
        RR[zz][start:, :n_lin] = olin

    for zz in range(Sm):
        xu = n_lin
        for ij in cc[zz]:
            RR[zz][:, xu:xu+n_lin] = RR[ij][:, :n_lin]
            xu += n_lin
        for i1 in range(n_lin):
            for i2 in range(i1, n_lin):
                RR[zz][start:, xu] = (RR[zz][start:, :n_lin][:, i1] *
                                      RR[zz][start:, :n_lin][:, i2])
                xu += 1
        for i1 in range(n_lin):
            for ij in cc[zz]:
                for jj in range(n_lin):
                    RR[zz][:, xu] = RR[zz][:, i1] * RR[ij][:, jj]
                    xu += 1
        RR[zz][:, xu] = 1

    wout = []
    for ii in range(Sm):
        X = RR[ii][qstart:-1]
        Y = xh1_rs[ii][qstart+1:]
        F = X.shape[1]
        A_mat = X.T @ X + grla * np.eye(F)
        wout.append(np.linalg.solve(A_mat, X.T @ Y))

    rrzhong = [RR[ii][-1].copy() for ii in range(Sm)]
    yc = np.zeros((Sm, 100 + n_pred, 3))
    yc[:, :100] = xh1_rs[:, -100:]

    for ii in range(100, 100 + n_pred):
        for zz in range(Sm):
            yc[zz][ii] = rrzhong[zz] @ wout[zz]
        for zz in range(Sm):
            olin = np.r_[yc[zz][ii, :], yc[zz][ii-dt, :], yc[zz][ii-2*dt, :]]
            rrzhong[zz][:n_lin] = olin
        for zz in range(Sm):
            xu = n_lin
            for ij in cc[zz]:
                rrzhong[zz][xu:xu+n_lin] = rrzhong[ij][:n_lin]
                xu += n_lin
            for i1 in range(n_lin):
                for i2 in range(i1, n_lin):
                    rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[zz][i2]
                    xu += 1
            for i1 in range(n_lin):
                for ij in cc[zz]:
                    for jj in range(n_lin):
                        rrzhong[zz][xu] = rrzhong[zz][i1] * rrzhong[ij][jj]
                        xu += 1

    return yc, n_total[0]


# ============================================================
# 4. stage 1: Granger-causality inference
# ============================================================
def compute_train_error(xh1_rs, target, neighbors, grla, start, qstart):
    l1 = xh1_rs.shape[1]
    n_lin = dLt * 3

    Lin = np.zeros((l1, n_lin * (1 + len(neighbors))))
    Lin[start:, :n_lin] = np.c_[
        xh1_rs[target][start:, :],
        xh1_rs[target][start-dt:-dt, :],
        xh1_rs[target][start-2*dt:-2*dt, :]
    ]
    for k, ij in enumerate(neighbors):
        base = (k + 1) * n_lin
        Lin[start:, base:base+n_lin] = np.c_[
            xh1_rs[ij][start:, :],
            xh1_rs[ij][start-dt:-dt, :],
            xh1_rs[ij][start-2*dt:-2*dt, :]
        ]

    n_quad = int((n_lin + 1) * n_lin / 2)
    quad = np.zeros((l1, n_quad))
    xu = 0
    for i1 in range(n_lin):
        for i2 in range(i1, n_lin):
            quad[start:, xu] = Lin[start:, i1] * Lin[start:, i2]
            xu += 1

    n_cross = n_lin * len(neighbors) * n_lin
    cross = np.zeros((l1, n_cross))
    xu = 0
    for i1 in range(n_lin):
        for k in range(len(neighbors)):
            for jj in range(n_lin):
                cross[:, xu] = Lin[:, i1] * Lin[:, (k+1)*n_lin + jj]
                xu += 1

    RR = np.hstack([Lin, quad, cross, np.ones((l1, 1))])

    X = RR[qstart:-1]
    Y = xh1_rs[target][qstart+1:]
    F = X.shape[1]
    A_mat = X.T @ X + grla * np.eye(F)
    w = np.linalg.solve(A_mat, X.T @ Y)
    pred = X @ w
    return np.mean((Y - pred) ** 2)


print('\n' + '=' * 60)
print('stage 1: Granger-causality inference')
print('=' * 60)

t0 = time.time()
E_self = np.zeros(N)
E_pair = np.zeros((N, N))

for i in range(N):
    E_self[i] = compute_train_error(xh1_rs, i, [], lam_infer, start, qstart)
    for j in range(N):
        if j == i:
            continue
        E_pair[i, j] = compute_train_error(xh1_rs, i, [j], lam_infer,
                                            start, qstart)
    print(f'  node {i}: E_self={E_self[i]:.4e}, '
          f'E_min(≠i)={E_pair[i][np.arange(N)!=i].min():.4e}')

print(f'inference took {time.time()-t0:.1f}s')

gain = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        if j != i:
            gain[i, j] = (E_self[i] - E_pair[i, j]) / E_self[i]

print('\ngain matrix:')
print(np.round(gain, 4))


# ============================================================
# 5. different ratios -> different numbers of false positives
# ============================================================
def infer_ratio(gain, ratio):
    A = np.zeros((N, N))
    for i in range(N):
        row = gain[i].copy()
        row[i] = -np.inf
        tau = ratio * row.max()
        for j in range(N):
            if j != i and row[j] > tau:
                A[i, j] = 1
    A = np.maximum(A, A.T)
    np.fill_diagonal(A, 0)
    return A


def evaluate(A_true, A_infer):
    tp = int(((A_infer == 1) & (A_true == 1)).sum() / 2)
    fp = int(((A_infer == 1) & (A_true == 0)).sum() / 2)
    fn = int(((A_infer == 0) & (A_true == 1)).sum() / 2)
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    F1 = 2 * P * R / max(P + R, 1e-12)
    return P, R, F1, tp, fp, fn


# * keep only the 3 thresholds
ratios = [0.1, 0.05, 0.01]

print('\n' + '=' * 80)
print('inference quality across ratios')
print('=' * 80)
print(f'{"ratio":>8s} | {"edges":>5s} | {"TP":>3s} | {"FP":>3s} | '
      f'{"FN":>3s} | {"P":>5s} | {"R":>5s} | {"F1":>5s}')
print('-' * 80)

infer_results = {}
for ratio in ratios:
    A = infer_ratio(gain, ratio)
    A_sym = np.maximum(A, A.T).astype(int)
    np.fill_diagonal(A_sym, 0)

    P, R, F1, tp, fp, fn = evaluate(W_sym, A_sym)
    n_edges = int(A_sym.sum() / 2)

    cc_use = [[] for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if A_sym[i, j] == 1:
                cc_use[i].append(j)

    infer_results[ratio] = {
        'A': A_sym, 'cc': cc_use,
        'P': P, 'R': R, 'F1': F1,
        'tp': tp, 'fp': fp, 'fn': fn,
        'n_edges': n_edges,
    }
    print(f'{ratio:>8.3f} | {n_edges:>5d} | {tp:>3d} | {fp:>3d} | '
          f'{fn:>3d} | {P:.3f} | {R:.3f} | {F1:.3f}')


# ============================================================
# 6. stage 2: lambda sweep per network, keep the best
# ============================================================
lambdas = np.logspace(-8, -5, 9)
print(f'\nlambda grid: {np.round(lambdas, 12)}')

print('\n' + '=' * 80)
print('lambda sweep per inferred network -> best VPT')
print('=' * 80)

pred_results = {}
for ratio in ratios:
    cc_use = infer_results[ratio]['cc']
    vpts = np.zeros(len(lambdas))
    n_feat = None

    for k, lam in enumerate(lambdas):
        t0 = time.time()
        yc, n_feat = build_features(xh1_rs, cc_use, lam, start,
                                    qstart, n_pred)
        yct = reshape_features(yc)
        vpt_val = vpt(yct[100:], xh2, 0.5)
        vpts[k] = vpt_val
        print(f'  ρ={ratio:.3f} | λ={lam:.2e} | VPT={int(vpt_val):4d} | '
              f'time={time.time() - t0:.1f}s')

    best_idx = np.argmax(vpts)
    best_lam = lambdas[best_idx]
    best_vpt = vpts[best_idx]

    pred_results[ratio] = {
        'vpt': best_vpt, 'best_lam': best_lam,
        'vpts': vpts, 'n_feat': n_feat,
    }
    print(f'  -> best lambda={best_lam:.2e}, VPT={int(best_vpt)}\n')


# ============================================================
# 7. reference: true network (lambda sweep)
# ============================================================
cc_true = []
for ii in range(N):
    cc_true.append([jj for jj in range(N) if ww1[ii, jj] > 0.01])

vpts = np.zeros(len(lambdas))
n_feat = None
for k, lam in enumerate(lambdas):
    yc, n_feat = build_features(xh1_rs, cc_true, lam, start,
                                  qstart, n_pred)
    yct = reshape_features(yc)
    vpts[k] = vpt(yct[100:], xh2, 0.5)

best_idx = np.argmax(vpts)
best_lam = lambdas[best_idx]
best_vpt = vpts[best_idx]

ref_results = {
    'True': {
        'vpt': best_vpt, 'best_lam': best_lam,
        'n_feat': n_feat, 'n_edges': n_edges_true,
        'vpts': vpts,
    }
}
print(f'True | edges={n_edges_true:3d} | λ*={best_lam:.2e} | '
      f'VPT={int(best_vpt):5d} | features={n_feat:5d}')


# ============================================================
# 8. * colour-coded topology (true network + 3 ratios)
# ============================================================
def color_code(A_true, A_infer):
    """Colour coding:
       0 = TN (white), 1 = TP (green), 2 = FP (red), 3 = FN (grey)
    """
    M = np.zeros_like(A_true, dtype=int)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            t = A_true[i, j]
            p = A_infer[i, j]
            if t == 1 and p == 1:
                M[i, j] = 1
            elif t == 0 and p == 1:
                M[i, j] = 2
            elif t == 1 and p == 0:
                M[i, j] = 3
    return M


cmap_edges = mcolors.ListedColormap(['white', '#2ca02c', '#d62728', '#cccccc'])
bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
norm_edges = mcolors.BoundaryNorm(bounds, cmap_edges.N)

n_plots = 1 + len(ratios)   # true network + 3 ratios = 4 panels
fig, axs = plt.subplots(1, n_plots, figsize=(3 * n_plots, 3.2), dpi=300)

# (a) true network
axs[0].imshow(W_sym, cmap='Blues', vmin=0, vmax=1)
axs[0].set_title(f'(a) True\n{n_edges_true} edges', fontsize=9)
axs[0].set_xticks(range(N)); axs[0].set_yticks(range(N))
axs[0].tick_params(labelsize=6)

# (b-d) the 3 ratios
for k, ratio in enumerate(ratios):
    A_sym = infer_results[ratio]['A']
    M = color_code(W_sym, A_sym)
    ax = axs[k + 1]
    ax.imshow(M, cmap=cmap_edges, norm=norm_edges)
    ax.set_title(f'({chr(98+k)}) $\\rho$={ratio}\n'
                 f'{infer_results[ratio]["n_edges"]} edges, '
                 f'FP={infer_results[ratio]["fp"]}, '
                 f'F1={infer_results[ratio]["F1"]:.2f}', fontsize=8)
    ax.set_xticks(range(N)); ax.set_yticks(range(N))
    ax.tick_params(labelsize=6)

# legend
legend_elements = [
    Patch(facecolor='#2ca02c', label='True Positive (TP)'),
    Patch(facecolor='#d62728', label='False Positive (FP)'),
    Patch(facecolor='#cccccc', label='False Negative (FN)'),
    Patch(facecolor='white', edgecolor='black', label='True Negative (TN)'),
]
fig.legend(handles=legend_elements, loc='lower center',
           ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))

plt.suptitle('Adjacency matrices under different inference thresholds',
             fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig('7infer.pdf', bbox_inches='tight')
plt.show()


# ============================================================
# 9. * VPS-vs-lambda curves (3 inferred networks + true-network reference)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)

markers = ['o', 's', '^']
colors = ['b', 'g', 'r']
for (r, mk, c) in zip(ratios, markers, colors):
    ax.semilogx(lambdas, pred_results[r]['vpts'], mk + '-', color=c,
                label=f'ρ={r} (F1={infer_results[r]["F1"]:.2f})',
                markersize=5, lw=1.2)

# true-network reference line
ax.semilogx(lambdas, ref_results['True']['vpts'], 'k--',
            label=f"True (F1=1.00)", lw=1.2)

ax.set_xlabel(r'Regularization parameter $\lambda$')
ax.set_ylabel('Valid Prediction Steps (VPS)')
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('7infer_vpt.pdf', bbox_inches='tight')
plt.show()


# ============================================================
# 10. * VPS vs number of inferred edges (key argument figure)
# ============================================================
fig, ax = plt.subplots(figsize=(7, 5), dpi=300)

edges_arr = np.array([infer_results[r]['n_edges'] for r in ratios])
vpt_arr2 = np.array([pred_results[r]['vpt'] for r in ratios])

ax.plot(edges_arr, vpt_arr2, 'go-', markersize=10, lw=1.5,
        label='Inferred (optimal λ)')

ax.axhline(ref_results['True']['vpt'], color='k', ls='--', lw=1.2,
           label=f"True ({int(ref_results['True']['vpt'])})")

for e, v, r in zip(edges_arr, vpt_arr2, ratios):
    lam_star = pred_results[r]['best_lam']
    ax.annotate(f'ρ={r}\nλ*={lam_star:.0e}', (e, v),
                textcoords='offset points', xytext=(5, -18), fontsize=8)

ax.set_xlabel('Number of inferred edges')
ax.set_ylabel('VPS')
ax.set_title('VPS vs edges (each point uses its optimal λ)')
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('7infer_vpt_vs_edges.pdf', bbox_inches='tight')
plt.show()


# ============================================================
# 11. summary
# ============================================================
print('\n' + '=' * 80)
print('summary')
print('=' * 80)
print(f'{"method":<22s} | {"edges":>5s} | {"FP":>3s} | {"F1":>6s} | '
      f'{"lambda*":>10s} | {"VPS":>5s} | {"features":>6s}')
print('-' * 90)

print(f'{"True":<22s} | {n_edges_true:>5d} | {"—":>3s} | {"1.000":>6s} | '
      f'{ref_results["True"]["best_lam"]:>10.2e} | '
      f'{int(ref_results["True"]["vpt"]):>5d} | '
      f'{ref_results["True"]["n_feat"]:>6d}')

for ratio in ratios:
    name = f'Inferred ρ={ratio}'
    print(f'{name:<22s} | {infer_results[ratio]["n_edges"]:>5d} | '
          f'{infer_results[ratio]["fp"]:>3d} | '
          f'{infer_results[ratio]["F1"]:>6.3f} | '
          f'{pred_results[ratio]["best_lam"]:>10.2e} | '
          f'{int(pred_results[ratio]["vpt"]):>5d} | '
          f'{pred_results[ratio]["n_feat"]:>6d}')