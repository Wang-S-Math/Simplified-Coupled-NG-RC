# ============================================================
# directed-network inference + SCNG-RC prediction
#   key difference: no symmetrisation, the graph stays directed
#   reference: the true directed W (original ww1)
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch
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

# * true network: kept directed
W_true_directed = ww1.astype(int)
n_edges_true_directed = int(W_true_directed.sum())
print(f'True directed edges: {n_edges_true_directed}')

# true undirected edges (for reference)
W_sym = np.maximum(ww1, ww1.T).astype(int)
np.fill_diagonal(W_sym, 0)
n_edges_true_sym = int(W_sym.sum() / 2)
print(f'True undirected edges: {n_edges_true_sym}')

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
        xh1_rs[zz][start - dt:-dt, :],
        xh1_rs[zz][start - 2 * dt:-2 * dt, :]]
        RR[zz][start:, :n_lin] = olin

    for zz in range(Sm):
        xu = n_lin
        for ij in cc[zz]:
            RR[zz][:, xu:xu + n_lin] = RR[ij][:, :n_lin]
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
        Y = xh1_rs[ii][qstart + 1:]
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
            olin = np.r_[yc[zz][ii, :], yc[zz][ii - dt, :], yc[zz][ii - 2 * dt, :]]
            rrzhong[zz][:n_lin] = olin
        for zz in range(Sm):
            xu = n_lin
            for ij in cc[zz]:
                rrzhong[zz][xu:xu + n_lin] = rrzhong[ij][:n_lin]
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
        xh1_rs[target][start - dt:-dt, :],
        xh1_rs[target][start - 2 * dt:-2 * dt, :]
    ]
    for k, ij in enumerate(neighbors):
        base = (k + 1) * n_lin
        Lin[start:, base:base + n_lin] = np.c_[
            xh1_rs[ij][start:, :],
            xh1_rs[ij][start - dt:-dt, :],
            xh1_rs[ij][start - 2 * dt:-2 * dt, :]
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
                cross[:, xu] = Lin[:, i1] * Lin[:, (k + 1) * n_lin + jj]
                xu += 1

    RR = np.hstack([Lin, quad, cross, np.ones((l1, 1))])

    X = RR[qstart:-1]
    Y = xh1_rs[target][qstart + 1:]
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
          f'E_min(≠i)={E_pair[i][np.arange(N) != i].min():.4e}')

print(f'inference took {time.time() - t0:.1f}s')

gain = np.zeros((N, N))
for i in range(N):
    for j in range(N):
        if j != i:
            gain[i, j] = (E_self[i] - E_pair[i, j]) / E_self[i]

print('\ngain matrix:')
print(np.round(gain, 4))


# ============================================================
# 5. * directed inference: no symmetrisation
# ============================================================
def infer_ratio_directed(gain, ratio):
    """Directed inference: threshold each row independently, no symmetrisation"""
    A = np.zeros((N, N))
    for i in range(N):
        row = gain[i].copy()
        row[i] = -np.inf
        tau = ratio * row.max()
        for j in range(N):
            if j != i and row[j] > tau:
                A[i, j] = 1  # the in-neighbours of i include j
    np.fill_diagonal(A, 0)
    return A


def evaluate_directed(A_true, A_infer):
    """Directed network evaluation: compare element-wise directly"""
    tp = int(((A_infer == 1) & (A_true == 1)).sum())
    fp = int(((A_infer == 1) & (A_true == 0)).sum())
    fn = int(((A_infer == 0) & (A_true == 1)).sum())
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    F1 = 2 * P * R / max(P + R, 1e-12)
    return P, R, F1, tp, fp, fn


def evaluate_undirected(A_true_sym, A_infer):
    """Undirected network evaluation: symmetrise before comparing"""
    A_sym = np.maximum(A_infer, A_infer.T).astype(int)
    np.fill_diagonal(A_sym, 0)
    tp = int(((A_sym == 1) & (A_true_sym == 1)).sum() / 2)
    fp = int(((A_sym == 1) & (A_true_sym == 0)).sum() / 2)
    fn = int(((A_sym == 0) & (A_true_sym == 1)).sum() / 2)
    P = tp / max(tp + fp, 1)
    R = tp / max(tp + fn, 1)
    F1 = 2 * P * R / max(P + R, 1e-12)
    return P, R, F1, tp, fp, fn


ratios = [0.1, 0.05, 0.01]

print('\n' + '=' * 80)
print('directed inference result (compared with the true directed W)')
print('=' * 80)
print(f'{"ratio":>8s} | {"edges":>5s} | {"TP":>3s} | {"FP":>3s} | '
      f'{"FN":>3s} | {"P":>5s} | {"R":>5s} | {"F1":>5s}')
print('-' * 80)

infer_results = {}
for ratio in ratios:
    A = infer_ratio_directed(gain, ratio)
    P, R, F1, tp, fp, fn = evaluate_directed(W_true_directed, A)
    n_edges = int(A.sum())

    # also report the undirected evaluation as a reference
    A_sym = np.maximum(A, A.T).astype(int)
    np.fill_diagonal(A_sym, 0)
    P_u, R_u, F1_u, tp_u, fp_u, fn_u = evaluate_undirected(W_sym, A)

    cc_use = [[] for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if A[i, j] == 1:
                cc_use[i].append(j)

    infer_results[ratio] = {
        'A_directed': A,
        'A_sym': A_sym,
        'cc': cc_use,
        'P_directed': P, 'R_directed': R, 'F1_directed': F1,
        'P_undirected': P_u, 'R_undirected': R_u, 'F1_undirected': F1_u,
        'n_edges_directed': n_edges,
        'n_edges_undirected': int(A_sym.sum() / 2),
        'tp': tp, 'fp': fp, 'fn': fn,
    }
    print(f'{ratio:>8.3f} | {n_edges:>5d} | {tp:>3d} | {fp:>3d} | '
          f'{fn:>3d} | {P:.3f} | {R:.3f} | {F1:.3f}')

print('\nreference: F1 under the undirected (symmetrised) evaluation')
print(f'{"ratio":>8s} | {"undirected edges":>8s} | {"P":>5s} | {"R":>5s} | {"F1":>5s}')
print('-' * 50)
for ratio in ratios:
    r = infer_results[ratio]
    print(f'{ratio:>8.3f} | {r["n_edges_undirected"]:>8d} | '
          f'{r["P_undirected"]:.3f} | {r["R_undirected"]:.3f} | '
          f'{r["F1_undirected"]:.3f}')

# ============================================================
# 6. stage 2: lambda sweep for each inferred network
# ============================================================
lambdas = np.logspace(-8, -5, 9)
print(f'\nlambda grid: {np.round(lambdas, 12)}')

print('\n' + '=' * 80)
print('lambda sweep per inferred network -> best VPS')
print('=' * 80)

pred_results = {}
for ratio in ratios:
    cc_use = infer_results[ratio]['cc']
    vpts = np.zeros(len(lambdas))
    n_feat = None

    for k, lam in enumerate(lambdas):
        yc, n_feat = build_features(xh1_rs, cc_use, lam, start,
                                    qstart, n_pred)
        yct = reshape_features(yc)
        vpts[k] = vpt(yct[100:], xh2, 0.5)

    best_idx = np.argmax(vpts)
    best_lam = lambdas[best_idx]
    best_vpt = vpts[best_idx]

    pred_results[ratio] = {
        'vpt': best_vpt, 'best_lam': best_lam,
        'vpts': vpts, 'n_feat': n_feat,
    }
    print(f'ρ={ratio:.3f} | λ*={best_lam:.2e} | VPS={int(best_vpt):4d} | '
          f'features={n_feat:5d}')

# ============================================================
# 7. reference: the true network
# ============================================================
cc_true = [[] for _ in range(N)]
for i in range(N):
    for j in range(N):
        if ww1[i, j] > 0.01:
            cc_true[i].append(j)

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
    'True_directed': {
        'vpt': best_vpt, 'best_lam': best_lam,
        'n_feat': n_feat, 'n_edges': n_edges_true_directed,
        'vpts': vpts,
    }
}
print(f'\nTrue (directed) | edges={n_edges_true_directed:3d} | '
      f'λ*={best_lam:.2e} | VPS={int(best_vpt):5d} | '
      f'features={n_feat:5d}')


# ============================================================
# 8. colour-coded topology (directed)
# ============================================================
def color_code_directed(A_true, A_infer):
    M = np.zeros_like(A_true, dtype=int)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            t = A_true[i, j]
            p = A_infer[i, j]
            if t == 1 and p == 1:
                M[i, j] = 1  # TP
            elif t == 0 and p == 1:
                M[i, j] = 2  # FP
            elif t == 1 and p == 0:
                M[i, j] = 3  # FN
    return M


cmap_edges = mcolors.ListedColormap(['white', '#2ca02c', '#d62728', '#cccccc'])
bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
norm_edges = mcolors.BoundaryNorm(bounds, cmap_edges.N)

n_plots = 1 + len(ratios)
fig, axs = plt.subplots(1, n_plots, figsize=(3 * n_plots, 3.2), dpi=300)

axs[0].imshow(W_true_directed, cmap='Blues', vmin=0, vmax=1)
axs[0].set_title(f'(a) True (directed)\n{n_edges_true_directed} edges',
                 fontsize=9)
axs[0].set_xticks(range(N));
axs[0].set_yticks(range(N))
axs[0].tick_params(labelsize=6)

for k, ratio in enumerate(ratios):
    A = infer_results[ratio]['A_directed']
    M = color_code_directed(W_true_directed, A)
    ax = axs[k + 1]
    ax.imshow(M, cmap=cmap_edges, norm=norm_edges)
    ax.set_title(f'({chr(98 + k)}) $\\rho$={ratio}\n'
                 f'{infer_results[ratio]["n_edges_directed"]} edges, '
                 f'F1={infer_results[ratio]["F1_directed"]:.2f}', fontsize=8)
    ax.set_xticks(range(N));
    ax.set_yticks(range(N))
    ax.tick_params(labelsize=6)

legend_elements = [
    Patch(facecolor='#2ca02c', label='True Positive (TP)'),
    Patch(facecolor='#d62728', label='False Positive (FP)'),
    Patch(facecolor='#cccccc', label='False Negative (FN)'),
    Patch(facecolor='white', edgecolor='black', label='True Negative (TN)'),
]
fig.legend(handles=legend_elements, loc='lower center',
           ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.02))

plt.suptitle('Directed adjacency matrices under different inference thresholds',
             fontsize=11, y=1.02)
plt.tight_layout()
plt.savefig('7infer_directed.pdf', bbox_inches='tight')
plt.show()

# ============================================================
# 9. VPS-vs-lambda curves
# ============================================================
fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)

markers = ['o', 's', '^']
colors = ['b', 'g', 'r']
for (r, mk, c) in zip(ratios, markers, colors):
    ax.semilogx(lambdas, pred_results[r]['vpts'], mk + '-', color=c,
                label=f'ρ={r} (F1={infer_results[r]["F1_directed"]:.2f})',
                markersize=5, lw=1.2)

ax.semilogx(lambdas, ref_results['True_directed']['vpts'], 'k--',
            label='True (directed)', lw=1.2)

ax.set_xlabel(r'Regularization parameter $\lambda$')
ax.set_ylabel('Valid Prediction Steps (VPS)')
ax.grid(alpha=0.3)
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('7infer_vpt_directed.pdf', bbox_inches='tight')
plt.show()

# ============================================================
# 10. summary
# ============================================================
print('\n' + '=' * 100)
print('summary (directed inference)')
print('=' * 100)
print(f'{"method":<22s} | {"directed edges":>8s} | {"TP":>3s} | {"FP":>3s} | '
      f'{"FN":>3s} | {"F1(directed)":>8s} | {"F1(undirected)":>8s} | {"VPS":>5s}')
print('-' * 100)

print(f'{"True (directed)":<22s} | {n_edges_true_directed:>8d} | '
      f'{"—":>3s} | {"—":>3s} | {"—":>3s} | {"1.000":>8s} | '
      f'{"1.000":>8s} | {int(ref_results["True_directed"]["vpt"]):>5d}')

for ratio in ratios:
    r = infer_results[ratio]
    print(f'{"Inferred ρ=" + str(ratio):<22s} | {r["n_edges_directed"]:>8d} | '
          f'{r["tp"]:>3d} | {r["fp"]:>3d} | {r["fn"]:>3d} | '
          f'{r["F1_directed"]:>8.3f} | {r["F1_undirected"]:>8.3f} | '
          f'{int(pred_results[ratio]["vpt"]):>5d}')