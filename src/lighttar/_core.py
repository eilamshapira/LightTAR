"""The closed-form supervised projection behind the ``pls`` part: deflated continuum-regression
directions on standardized encoder states (PLS shrunk toward PCA)."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)

_EPS_SD = 1e-9  # columns with std below this are left unscaled
_EPS_TT = 1e-12  # added to t't before dividing
_BLOCK = 16384  # rows per block of the Gram pass (bounds the float64 buffer)
_LANCZOS_TOL = 1e-10  # residual tolerance of the supervised-step Lanczos (relative to the top eigenvalue)
_EPS_RANK = 1e-10  # a supervised direction with t't <= this * n * trace(G) has no variance left
_REF_SEED = 20261023  # seed of the fixed reference vector that sets eigenvector signs


def _eigh(A: np.ndarray):
    """``np.linalg.eigh`` with a fallback. LAPACK's default driver can raise "Eigenvalues did not
    converge" on a finite matrix that decomposes fine elsewhere; numpy is always tried first, so the
    result is numpy's wherever it works. On that failure scipy's ``evr``, then ``ev`` driver is tried.
    A matrix with non-finite entries is an input problem and still raises."""
    try:
        return np.linalg.eigh(A)
    except np.linalg.LinAlgError:
        if not np.isfinite(A).all():
            bad = int((~np.isfinite(A)).sum())
            raise np.linalg.LinAlgError(
                f"Eigenvalues did not converge: the {A.shape} matrix has {bad} non-finite entries"
            ) from None
        import scipy.linalg

        last = None
        for driver in ("evr", "ev"):
            try:
                out = scipy.linalg.eigh(A, driver=driver)
            except Exception as e:  # noqa: BLE001
                last = e
                continue
            logger.warning(
                "numpy eigh failed on a finite %s matrix (max |a| %.3g); scipy driver %s succeeded",
                A.shape,
                float(np.abs(A).max()),
                driver,
            )
            return out
        raise np.linalg.LinAlgError(f"Eigenvalues did not converge (numpy, scipy evr and ev): {last}") from None


def _split_layers(X) -> tuple[list, list[int]]:
    """``(n, d)``, ``(n, L, d)`` or a list of ``(n, d_j)`` -> list of 2-D layers (views), dims."""
    if isinstance(X, (list, tuple)):
        mats = [np.asarray(m) for m in X]
    else:
        X = np.asarray(X)
        if X.ndim == 3:
            mats = [X[:, j, :] for j in range(X.shape[1])]
        elif X.ndim == 2:
            mats = [X]
        else:
            raise ValueError(f"expected a 2-D or 3-D array, got shape {tuple(X.shape)}")
    if any(m.ndim != 2 or len(m) != len(mats[0]) for m in mats):
        raise ValueError("every layer must be a 2-D array with the same number of rows")
    return mats, [int(m.shape[1]) for m in mats]


def raw_target(y, classification: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """One-hot over the sorted classes (classification) or the value (regression), unscaled; (Y, classes)."""
    a = np.asarray(y).ravel()
    if not classification:
        return a.astype(np.float64)[:, None], None
    try:
        classes, inv = np.unique(a, return_inverse=True)
    except TypeError:  # mixed, unorderable labels: the order does not change the result
        classes = np.array(sorted(set(a.tolist()), key=repr), dtype=object)
        pos = {c: i for i, c in enumerate(classes.tolist())}
        inv = np.array([pos[v] for v in a.tolist()])
    Y = np.zeros((len(a), len(classes)))
    Y[np.arange(len(a)), inv.ravel()] = 1.0
    return Y, classes


def target_matrix(y, classification: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """One-hot (classification) or the raw value (regression), standardized per column; returns (Y, classes)."""
    Y, classes = raw_target(y, classification)
    Y = Y - Y.mean(0)
    sd = Y.std(0)
    return Y / np.where(sd > _EPS_SD, sd, 1.0), classes


def _ref_sign(V: np.ndarray) -> np.ndarray:
    """Flip each column so its inner product with a fixed pseudo-random vector is positive."""
    ref = np.random.default_rng(_REF_SEED).standard_normal(V.shape[0])
    s = np.sign(ref @ V)
    return V * np.where(s == 0, 1.0, s)


def _top_eigvec_lanczos(matvec, v0: np.ndarray, tol: float, k: int = 64, check_every: int = 8, max_restarts: int = 20):
    """Top eigenvector of a symmetric operator by restarted Lanczos; returns (u, converged)."""
    d = len(v0)
    k = min(k, d)
    u = v0 / (np.linalg.norm(v0) or 1.0)
    for _ in range(max_restarts):
        Q = np.empty((d, k))
        MQ = np.empty((d, k))
        Q[:, 0] = u
        done = False
        for j in range(1, k + 1):
            MQ[:, j - 1] = matvec(Q[:, j - 1])
            last = j == k
            if j < k:
                q = MQ[:, j - 1].copy()
                for _ in range(2):  # classical Gram-Schmidt, twice
                    q -= Q[:, :j] @ (Q[:, :j].T @ q)
                nq = np.linalg.norm(q)
                if nq < 1e-14 * (np.linalg.norm(MQ[:, 0]) or 1.0):  # invariant subspace found
                    last = done = True
                else:
                    Q[:, j] = q / nq
            if last or j % check_every == 0:
                Qm, MQm = Q[:, :j], MQ[:, :j]
                H = Qm.T @ MQm
                theta, Sv = _eigh((H + H.T) / 2)
                u, Mu = Qm @ Sv[:, -1], MQm @ Sv[:, -1]
                nu = np.linalg.norm(u) or 1.0  # zero only for a zero operator
                u, Mu = u / nu, Mu / nu
                if done or np.linalg.norm(Mu - theta[-1] * u) <= tol * (abs(theta[-1]) or 1.0):
                    return u, True
                if last:
                    break
    return u, False


def _finish_moments(mu, G, S, n, symmetric: bool = False):
    """Scale the centered moments to correlations: G / (n sd sd'), S / (n sd)."""
    if not symmetric:
        G = (G + G.T) / 2
    sd = np.sqrt(np.maximum(np.diag(G) / n, 0.0))
    sd = np.where(sd > _EPS_SD, sd, 1.0)
    inv = 1.0 / (np.sqrt(n) * sd)
    G *= inv[:, None]
    G *= inv[None, :]
    S *= inv[:, None] / np.sqrt(n)
    return mu, sd, G, S


def _moment_sums(mats: list, Y: np.ndarray) -> np.ndarray:
    """The uncentered sums ``[X | 1 | Y]' [X | 1 | Y]`` (float64), one SYRK per row block; sums over
    disjoint row sets add up, so the moments of any union of row blocks follow by addition."""
    n = len(mats[0])
    dims = [m.shape[1] for m in mats]
    D = sum(dims)
    offs = np.cumsum([0] + dims)
    C = Y.shape[1]
    A = np.zeros((D + 1 + C, D + 1 + C))
    buf = np.empty((min(_BLOCK, n), D + 1 + C))
    buf[:, D] = 1.0
    for s in range(0, n, _BLOCK):
        e = min(s + _BLOCK, n)
        Xb = buf[: e - s]
        for j, m in enumerate(mats):
            Xb[:, offs[j] : offs[j + 1]] = m[s:e]
        Xb[:, D + 1 :] = Y[s:e]
        A += Xb.T @ Xb
    return A


def _host_moments(mats: list, Y: np.ndarray):
    """float64 moments in one pass: a single SYRK on row blocks of ``[X | 1 | Y]`` gives X'X, X'1 and
    X'Y; the centering is applied at the end in closed form."""
    n = len(mats[0])
    D = sum(m.shape[1] for m in mats)
    A = _moment_sums(mats, Y)
    G = np.ascontiguousarray(A[:D, :D])
    mu = A[:D, D] / n
    S = np.ascontiguousarray(A[:D, D + 1 :])
    G -= n * np.outer(mu, mu)
    S -= np.outer(mu, Y.sum(0))
    return _finish_moments(mu, G, S, n, symmetric=True)


class LightTARProjection:
    """Supervised directions from frozen encoder layers, in closed form.

    The output has ``n_anchor_ + n_supervised_`` float32 columns: the top principal components of the
    standardized first layer (none by default), then ``n_supervised`` deflated continuum-regression
    directions on the standardized concatenation of all layers (each the top eigenvector of
    ``Sxy Sxy' + gamma Sxx`` with ``gamma = m / n``, mapped out of sample by the PLS rotation). Inputs are
    an ``(n, d)`` or ``(n, L, d)`` array, or a list of ``(n, d_j)`` arrays. On ``n`` training rows both
    ranks are capped at ``n - 1``, and the supervised steps stop when the deflated states have no variance
    left; ``n_anchor_`` and ``n_supervised_`` are the fitted counts.
    """

    def __init__(self, n_anchor: int = 0, n_supervised: int = 5, m: float = 60.0, task: str = "classification"):
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self.n_anchor = n_anchor
        self.n_supervised = n_supervised
        self.m = m
        self.task = task

    def fit(self, X, y) -> LightTARProjection:
        """Fit on the training rows."""
        self.is_classification_ = self.task == "classification"
        Y, self.classes_ = target_matrix(y, self.is_classification_)
        mats, dims = _split_layers(X)
        n, D = len(mats[0]), sum(dims)
        if len(Y) != n:
            raise ValueError(f"X has {n} rows but y has {len(Y)}")
        if not 0 <= self.n_anchor <= dims[0] or not 0 <= self.n_supervised <= D:
            raise ValueError("n_anchor / n_supervised larger than the input dimension")
        self.gamma_ = float(self.m) / n
        mu, sd, G, S = _host_moments(mats, Y)
        self._fit_small(G, S, n, D, dims, mu, sd)
        return self

    def _fit_from_sums(self, A: np.ndarray, dims: list[int], classes: np.ndarray | None) -> LightTARProjection:
        """Fit from ``A = _moment_sums(X, Yraw)`` of the training rows, ``Yraw = raw_target(...)`` over
        ``classes`` (None: regression). Classes without a training row are dropped, so this equals ``fit``
        on the same rows up to the summation order. Regression sums are shift-invariant in y."""
        D, n = sum(dims), int(round(A[sum(dims), sum(dims)]))
        if not 0 <= self.n_anchor <= dims[0] or not 0 <= self.n_supervised <= D:
            raise ValueError("n_anchor / n_supervised larger than the input dimension")
        sel = np.arange(A.shape[0] - D - 1)
        if classes is not None:
            sel = np.flatnonzero(A[D, D + 1 :] > 0.5)  # class counts
        self.is_classification_, self.classes_ = classes is not None, None if classes is None else classes[sel]
        sx, sy, Sraw = A[:D, D], A[D, D + 1 + sel], A[:D, D + 1 + sel]
        mean_y = sy / n
        sd_y = np.sqrt(np.maximum(A[D + 1 + sel, D + 1 + sel] / n - mean_y**2, 0.0))
        sd_y = np.where(sd_y > _EPS_SD, sd_y, 1.0)
        mu = sx / n
        G = A[:D, :D] - n * np.outer(mu, mu)
        S = (Sraw - np.outer(sx, mean_y)) / sd_y
        self.gamma_ = float(self.m) / n
        mu, sd, G, S = _finish_moments(mu, G, S, n, symmetric=True)
        self._fit_small(G, S, n, D, list(dims), mu, sd)
        return self

    def _fit_small(self, G, S, n, D, dims, mu, sd) -> None:
        """All D x D work: anchor eigenvectors and the deflation steps on (G, S). The deflated Gram
        matrix is applied as an operator, ``G_k v = G v - A (c * (A' v))``. Ranks are capped at ``n - 1``,
        and a direction with (numerically) no variance left ends the deflation."""
        self.n_anchor_ = min(self.n_anchor, max(n - 1, 0))
        A = np.zeros((D, self.n_anchor_))
        if self.n_anchor_:
            V = _eigh(G[: dims[0], : dims[0]])[1][:, ::-1][:, : self.n_anchor_]
            A[: dims[0]] = _ref_sign(V)
        gam = self.gamma_
        r = np.random.default_rng(0).standard_normal(D)  # fixed Lanczos start
        Ws, Ps, avs, cs = [], [], [], []
        floor = _EPS_RANK * n * float(np.trace(G))
        for _ in range(min(self.n_supervised, max(n - 1, 0))):
            Ak, ck = (np.stack(avs, 1), np.asarray(cs)) if avs else (None, None)

            def Gop(v, Ak=Ak, ck=ck):
                out = G @ v
                return out if Ak is None else out - Ak @ (ck * (Ak.T @ v))

            def Mop(v, Gop=Gop, S=S):
                return S @ (S.T @ v) + gam * Gop(v)

            w, ok = _top_eigvec_lanczos(Mop, Mop(r), tol=_LANCZOS_TOL)
            if not ok:  # not converged: full eigendecomposition
                Gk = G if Ak is None else G - (Ak * ck) @ Ak.T
                w = _eigh(S @ S.T + gam * Gk)[1][:, -1]
            w = _ref_sign(w[:, None])[:, 0]
            a = n * Gop(w)
            b = n * (S.T @ w)
            tt = float(a @ w)
            if not tt > floor:  # rank exhausted (e.g. identical rows): fewer supervised columns
                break
            te = tt + _EPS_TT
            c = (2.0 / te - tt / te**2) / n
            avs.append(a)
            cs.append(c)
            S = S - c * np.outer(a, b)
            Ws.append(w)
            Ps.append(a / te)
        if Ws:
            W, P = np.stack(Ws, 1), np.stack(Ps, 1)
            R = W @ np.linalg.inv(P.T @ W)
        else:
            W = P = R = np.zeros((D, 0))
        self.n_supervised_ = len(Ws)
        self.mean_, self.scale_ = mu, sd
        self.anchor_components_ = A
        self.x_weights_, self.x_loadings_, self.x_rotations_ = W, P, R
        self.components_ = np.concatenate([A, R], axis=1)  # standardized X -> features
        self.layer_dims_ = dims
        self.n_features_in_ = D

    def transform(self, X) -> np.ndarray:
        """Project rows; returns an ``(n, n_anchor_ + n_supervised_)`` float32 array."""
        if not hasattr(self, "components_"):
            raise RuntimeError("LightTARProjection is not fitted; call fit first")
        mats, dims = _split_layers(X)
        if list(dims) != list(self.layer_dims_):
            raise ValueError(f"layer dims {dims} differ from fit {self.layer_dims_}")
        dt = np.float32 if all(m.dtype == np.float32 for m in mats) else np.float64
        C = self.components_ / self.scale_[:, None]  # Z = X @ C - mean @ C
        C, off = np.ascontiguousarray(C, dtype=dt), (self.mean_ @ C).astype(dt)
        offs = np.cumsum([0] + list(self.layer_dims_))
        Z = mats[0].astype(dt, copy=False) @ C[offs[0] : offs[1]]
        for j in range(1, len(mats)):
            Z += mats[j].astype(dt, copy=False) @ C[offs[j] : offs[j + 1]]
        Z -= off
        return Z.astype(np.float32, copy=False)
