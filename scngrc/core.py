# -*- coding: utf-8 -*-
"""Clean re-implementation of the SCNG-RC pipeline (validation-selection protocol).

Conventions (identical to ref.40 / commit 603a9b8):
  sampling step 1 == dt_eff, delay k, the feature vector of node i is the
  polynomial expansion of  V_i(t) = [u_i(t), u_i(t-1), ..., u_i(t-k+1),  (block 0)
                                     u_j(t), ...                        (block j)]
  with the *block* ordering lag-major inside each node.
"""
import numpy as np


# ------------------------------------------------------------------ networks
def rhs(x, W, eps, kind="lorenz", nl=0, gamma=0, alpha=0.0):
    """x: (..., 3N).  du_i = f(u_i) + eps*sum_j W_ij * Gamma(u_j - u_i)."""
    N = W.shape[0]
    X = x.reshape(x.shape[:-1] + (N, 3))
    xi, yi, zi = X[..., 0], X[..., 1], X[..., 2]
    if kind == "lorenz":
        fx = 10.0 * (yi - xi)
        fy = -yi + 28.0 * xi - xi * zi
        fz = xi * yi - (8.0 / 3.0) * zi
        sc = 1.0
    elif kind == "rossler":
        fx = -yi - zi
        fy = xi + 0.2 * yi
        fz = 0.2 + zi * (xi - 5.7)
        sc = 1.0
        fx, fy, fz = fx * sc, fy * sc, fz * sc
    else:
        raise ValueError(kind)
    if nl == 1:                               # quadratic coupling (x_j^2 - x_i^2)
        c = (xi ** 2) @ W.T - (xi ** 2) * W.sum(1)
    elif nl == 2:                             # bounded nonlinear coupling
        sj = np.sin(xi)
        c = sj @ W.T - sj * W.sum(1)
    elif nl == 4:                             # target x neighbour: sum_j w_ij (x_i x_j - x_i^2)
        S = xi @ W.T
        c = xi * S - (xi ** 2) * W.sum(1)
    elif nl == 5:                             # (sum_j w_ij x_j)^2, zero-sum  -> neighbour x neighbour
        S = xi @ W.T
        q = S ** 2
        c = q - q.mean(axis=-1, keepdims=True)
    elif nl == 7:                             # saturating: sum_j w_ij tanh(x_j - x_i)
        diff = xi[..., None, :] - xi[..., :, None]
        c = (np.tanh(diff) * W).sum(-1)
    elif nl == 6:            # three-body: x_i * (sum_k w_ik x_k)^2 - x_i^3 d_i^2
        # lowest-order monomials are x_i x_j^2 and x_i x_j x_k, i.e. cubic;
        # zero-sum, so the synchronisation manifold is still invariant
        S = xi @ W.T
        deg = W.sum(1)
        c = xi * S ** 2 - (xi ** 3) * deg ** 2
    elif nl == 8:            # neighbour-only three-body: S_i^3 minus its mean
        S = xi @ W.T
        q = S ** 3
        c = q - q.mean(axis=-1, keepdims=True)
    elif nl == 9:     # neighbour-only three-body, strictly local and zero-sum:
        # sum_j w_ij (x_j^3 - x_i^3); the informative block is x_j^3, which
        # carries no target variable at any degree, while -w_ij x_i^3 keeps the
        # coupling zero on the synchronisation manifold and local to node i
        c = (xi ** 3) @ W.T - (xi ** 3) * W.sum(1)
    elif nl == 3:                             # mixed: (1-a) linear + a quadratic
        c = ((1.0 - alpha) * (xi @ W.T - xi * W.sum(1))
             + alpha * ((xi ** 2) @ W.T - (xi ** 2) * W.sum(1)))
    else:                                     # diffusive coupling (x_j - x_i)
        c = xi @ W.T - xi * W.sum(1)
    if gamma:                      # broadcast the coupling to every component
        out = np.stack([fx + eps * c, fy + eps * c, fz + eps * c], axis=-1)
    else:                          # coupling only on the second component
        out = np.stack([fx, fy + eps * c, fz], axis=-1)
    return out.reshape(x.shape)


def rk4(x, W, eps, dt, kind, nl, gamma=0, alpha=0.0):
    k1 = rhs(x, W, eps, kind, nl, gamma, alpha)
    k2 = rhs(x + 0.5 * dt * k1, W, eps, kind, nl, gamma, alpha)
    k3 = rhs(x + 0.5 * dt * k2, W, eps, kind, nl, gamma, alpha)
    k4 = rhs(x + dt * k3, W, eps, kind, nl, gamma, alpha)
    return x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def integrate(W, eps=0.3, dt=0.01, nsteps=25000, kind="lorenz", nl=0,
              seed=0, dt_int=0.0025, transient=40.0, x0=None, gamma=0,
              alpha=0.0):
    rng = np.random.default_rng(seed)
    N = W.shape[0]
    if x0 is None:
        x0 = rng.uniform(-2, 2, 3 * N) + np.repeat([0.0, 0.0, 15.0], N)
    x = np.asarray(x0, float).copy()
    ntr = int(round(transient / dt_int))
    for _ in range(ntr):
        x = rk4(x, W, eps, dt_int, kind, nl, gamma, alpha)
    nsub = int(round(dt / dt_int))
    assert abs(nsub * dt_int - dt) < 1e-12
    out = np.empty((nsteps, 3 * N))
    for t in range(nsteps):
        out[t] = x
        for _ in range(nsub):
            x = rk4(x, W, eps, dt_int, kind, nl, gamma, alpha)
        if (np.abs(out[t]) > 1e3).any():       # divergence guard
            out[t:] = np.nan
            break
    return out


def random_digraph(N, indeg, rng=None, seed=None):
    if rng is None:
        rng = np.random.default_rng(seed)
    W = np.zeros((N, N))
    for i in range(N):
        k = indeg if np.isscalar(indeg) else indeg[i]
        cand = [j for j in range(N) if j != i]
        k = min(int(k), len(cand))
        if k > 0:
            W[i, rng.choice(cand, size=k, replace=False)] = 1.0
    return W


# ------------------------------------------------------------------ features
def index_pairs(n_neigh, d=3, k=3, mask="scng"):
    """Index pairs (i<=j) of retained degree-2 monomials in the local vector."""
    Ls = d * k
    L = Ls * (1 + n_neigh)
    blk = np.repeat(np.arange(1 + n_neigh), Ls)
    iu = np.triu_indices(L, 0)
    bi, bj = blk[iu[0]], blk[iu[1]]
    if mask == "self":                 # target only  (ING-RC)
        keep = (bi == 0) & (bj == 0)
    elif mask == "self_lin":           # self quadratic, NO target-neighbour mix
        keep = (bi == 0) & (bj == 0)
    elif mask == "scng":               # >= 1 target variable   (proposed)
        keep = (bi == 0) | (bj == 0)
    elif mask == "local_nn":           # as coded in ref.40: no neighbour-neighbour
        keep = ~((bi > 0) & (bj > 0) & (bi != bj))
    elif mask == "full":               # complete local polynomial (CNG-RC as described)
        keep = np.ones(len(bi), bool)
    else:
        raise ValueError(mask)
    return iu[0][keep], iu[1][keep]


def n_feat(mask, n_neigh, d=3, k=3):
    Ls = d * k
    if mask == "ing":
        L, m = Ls, 0
        i, j = index_pairs(0, d, k, "self")
        return 1 + L + len(i)
    L = Ls * (1 + n_neigh)
    i, j = index_pairs(n_neigh, d, k, mask)
    return 1 + L + len(i)


def make_lagged(Xn, d=3, k=3):
    """(T, N*d) -> (T, N*d*k) with per-node blocks [lag0, lag1, ...]."""
    T, M = Xn.shape
    N = M // d
    out = np.empty((T, N * d * k))
    for n in range(N):
        for s in range(k):
            out[:, n * d * k + s * d: n * d * k + (s + 1) * d] = np.roll(Xn[:, n * d:(n + 1) * d], s, axis=0)
    return out


def local_matrix(Lg, cc, d=3, k=3):
    """Stack the local vectors of all nodes: list of (T, L_i) arrays."""
    T = Lg.shape[0]
    N = len(cc)
    out = []
    for i in range(N):
        cols = [Lg[:, i * d * k:(i + 1) * d * k]]
        for j in cc[i]:
            cols.append(Lg[:, j * d * k:(j + 1) * d * k])
        out.append(np.concatenate(cols, axis=1))
    return out


def design(V, mask, d=3, k=3, n_neigh=None):
    """Polynomial design matrix (linear + degree-2 + bias) for one node."""
    if n_neigh is None:
        n_neigh = (V.shape[1] // (d * k)) - 1
    if mask == "ing":
        V = V[:, : d * k]
        n_neigh = 0
    ii, jj = index_pairs(n_neigh, d, k, "self" if mask == "ing" else mask)
    F = np.empty((V.shape[0], V.shape[1] + len(ii) + 1))
    F[:, :V.shape[1]] = V
    for a in range(0, len(ii), 64):
        b = min(a + 64, len(ii))
        F[:, V.shape[1] + a: V.shape[1] + b] = V[:, ii[a:b]] * V[:, jj[a:b]]
    F[:, -1] = 1.0
    return F


def design_row(v, ii, jj):
    """Single-sample design row (rollout path)."""
    q = v[ii] * v[jj]
    return np.concatenate([v, q, [1.0]])


# ------------------------------------------------------------------ ridge
def fit(F, Y, lam):
    """w = (F^T F + lam I)^{-1} F^T Y, via Cholesky."""
    G = F.T @ F
    B = F.T @ Y
    G[np.diag_indices_from(G)] += lam
    try:
        from scipy.linalg import cho_factor, cho_solve
        c = cho_factor(G, lower=True, check_finite=False)
        return cho_solve(c, B, check_finite=False).T
    except Exception:
        return np.linalg.lstsq(G, B, rcond=None)[0].T


def gram(F, Y):
    return F.T @ F, F.T @ Y


def solve_from_gram(G, B, lam):
    A = G.copy()
    A[np.diag_indices_from(A)] += lam
    return np.linalg.solve(A, B).T


# ------------------------------------------------------------------ rollout
def rollout(wouts, hist, n_steps, cc, ii_list, jj_list, d=3, k=3, cap=1e4,
            masks=None):
    """Closed-loop rollout.  hist: (k, N*d), hist[0] = most recent state."""
    N = len(cc)
    hist = np.array(hist, float)
    out = np.empty((n_steps, N * d))
    masks = masks or ["scng"] * N
    for t in range(n_steps):
        cur = hist[0]
        nxt = np.empty(N * d)
        for i in range(N):
            v = []
            for s in range(k):
                v.append(hist[s, i * d:(i + 1) * d])
            for j in cc[i]:
                for s in range(k):
                    v.append(hist[s, j * d:(j + 1) * d])
            v = np.concatenate(v)
            if masks[i] == "ing":
                v = v[:d * k]
            nxt[i * d:(i + 1) * d] = wouts[i] @ design_row(v, ii_list[i], jj_list[i])
        out[t] = nxt
        if not np.isfinite(nxt).all() or (np.abs(nxt) > cap).any():
            out[t:] = cap
            break
        hist[1:] = hist[:-1]
        hist[0] = nxt
    return out


def rollout_global(w, hist, n_steps, ii, jj, N, d=3, k=3, cap=1e4):
    """NG-RC rollout (features over the whole network state)."""
    hist = np.array(hist, float)
    out = np.empty((n_steps, N * d))
    for t in range(n_steps):
        v = hist.reshape(-1)                 # hist is (k, N*d) with lag-major rows
        nxt = w @ design_row(v, ii, jj)
        out[t] = nxt
        if not np.isfinite(nxt).all() or (np.abs(nxt) > cap).any():
            out[t:] = cap
            break
        hist[1:] = hist[:-1]
        hist[0] = nxt
    return out


# ------------------------------------------------------------------ metrics
def vps(pred, truth, delta=0.5, scale=None):
    n = min(len(pred), len(truth))
    sd = np.std(truth[:n], axis=0) if scale is None else scale
    err = (pred[:n] - truth[:n]) / sd
    rmse = np.sqrt(np.mean(err ** 2, axis=1))
    bad = np.nonzero(~np.isfinite(rmse) | (rmse > delta))[0]
    return int(bad[0]) if len(bad) else n


# ------------------------------------------------------------------ Lyapunov
def jac(x, W, eps, kind="lorenz", nl=0):
    N = W.shape[0]
    X = x.reshape(N, 3)
    xi, yi, zi = X[:, 0], X[:, 1], X[:, 2]
    J = np.zeros((3 * N, 3 * N))
    if kind == "lorenz":
        for i in range(N):
            b = 3 * i
            J[b, b], J[b, b + 1] = -10.0, 10.0
            J[b + 1, b] = 28.0 - zi[i]
            J[b + 1, b + 1] = -1.0
            J[b + 1, b + 2] = -xi[i]
            J[b + 2, b] = yi[i]
            J[b + 2, b + 1] = xi[i]
            J[b + 2, b + 2] = -8.0 / 3.0
    else:
        for i in range(N):
            b = 3 * i
            J[b, b + 1], J[b, b + 2] = -1.0, -1.0
            J[b + 1, b] = 1.0
            J[b + 1, b + 1] = 0.2
            J[b + 2, b] = zi[i]
            J[b + 2, b + 2] = xi[i] - 5.7
    for i in range(N):
        b = 3 * i
        for j in range(N):
            if W[i, j] == 0:
                continue
            if nl:
                J[b + 1, 3 * j] += eps * W[i, j] * 2 * xi[j]
                J[b + 1, b] -= eps * W[i, j] * 2 * xi[i]
            else:
                J[b + 1, 3 * j] += eps * W[i, j]
                J[b + 1, b] -= eps * W[i, j]
    return J


def lyap_spectrum(W, eps=0.3, dt=0.02, n_iter=2000, n_trans=500, kind="lorenz",
                  nl=0, seed=1, x0=None):
    """Full spectrum via Benettin QR with the flow over one sampling step."""
    from scipy.linalg import expm
    rng = np.random.default_rng(seed)
    N = W.shape[0]
    n = 3 * N
    if x0 is None:
        x0 = rng.uniform(-2, 2, n) + np.repeat([0.0, 0.0, 15.0], N)
    x = np.asarray(x0, float).copy()
    for _ in range(n_trans):
        x = rk4(x, W, eps, dt, kind, nl)
    Q = np.eye(n)
    acc = np.zeros(n)
    for _ in range(n_iter):
        Phi = expm(jac(x, W, eps, kind, nl) * dt)
        x = rk4(x, W, eps, dt, kind, nl)
        Q = Phi @ Q
        Q, R = np.linalg.qr(Q)
        acc += np.log(np.maximum(np.abs(np.diag(R)), 1e-300))
        if not np.isfinite(acc).all():
            return np.full(n, np.nan)
    return np.sort(acc / (n_iter * dt))[::-1]


def lyap_rk4(W, eps=0.3, dt=0.02, n_iter=1500, n_trans=400, kind="lorenz", nl=0,
             seed=1, x0=None):
    """Benettin QR, tangent-linear dynamics integrated with the same RK4."""
    rng = np.random.default_rng(seed)
    N = W.shape[0]
    n = 3 * N
    if x0 is None:
        x0 = rng.uniform(-2, 2, n) + np.repeat([0.0, 0.0, 15.0], N)
    x = np.asarray(x0, float).copy()
    for _ in range(n_trans):
        x = rk4(x, W, eps, dt, kind, nl)
    Q = np.eye(n)
    acc = np.zeros(n)
    for _ in range(n_iter):
        J1 = jac(x, W, eps, kind, nl)
        k1x = rhs(x, W, eps, kind, nl); k1q = J1 @ Q
        x2 = x + 0.5 * dt * k1x; q2 = Q + 0.5 * dt * k1q
        k2x = rhs(x2, W, eps, kind, nl); k2q = jac(x2, W, eps, kind, nl) @ q2
        x3 = x + 0.5 * dt * k2x; q3 = Q + 0.5 * dt * k2q
        k3x = rhs(x3, W, eps, kind, nl); k3q = jac(x3, W, eps, kind, nl) @ q3
        x4 = x + dt * k3x; q4 = Q + dt * k3q
        k4x = rhs(x4, W, eps, kind, nl); k4q = jac(x4, W, eps, kind, nl) @ q4
        x = x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
        Q = Q + dt / 6.0 * (k1q + 2 * k2q + 2 * k3q + k4q)
        Q, R = np.linalg.qr(Q)
        acc += np.log(np.maximum(np.abs(np.diag(R)), 1e-300))
        if not np.isfinite(acc).all():
            return np.full(n, np.nan)
    return np.sort(acc / (n_iter * dt))[::-1]
