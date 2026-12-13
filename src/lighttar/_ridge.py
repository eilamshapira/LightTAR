"""Exact Ridge with intercept on a sparse TF-IDF matrix (the lexical part), cross-fitted over the part folds: the kernel
form, R = X X' once, a double-centred kernel per fold, one Cholesky solve per fold and alpha for all target columns;
the exact minimiser of Ridge(fit_intercept=True), in float64. Each kernel system is solved to float64 accuracy from a
float32 Cholesky factor refined in float64 (iterative refinement, as LAPACK's DSPOSV), far faster than a float64
factor on GPUs with slow float64. Above KERNEL_MAX_ROWS rows the kernel is not formed: the same dual systems, of every
alpha and target column at once, by block conjugate gradients (products by the sparse matrix only) to a relative
residual of CG_RTOL.
"""

from __future__ import annotations

import threading
import warnings

import numpy as np
import torch

from ._targets import Task, oof_metric, targets

KERNEL_MAX_ROWS = 12_000  # above this the kernel is not formed: conjugate gradients on the dual system
REFINE_MAX_STEPS = 30  # iterative refinement steps before the float64 Cholesky takes over (DSPOSV's ITERMAX)
GRAM_BLOCK = 512  # rows per block of the sparse Gram matrix
CG_RTOL = 1e-6  # above KERNEL_MAX_ROWS: the conjugate gradients stop at this relative residual
CG_MAX_ITER = 10_000

_LINALG_LOCK = threading.Lock()
_linalg_loaded = False


def load_cuda_linalg(device: torch.device) -> None:
    """Make torch's first CUDA linear-algebra call, once per process and under a lock. torch loads that library on the
    first such call, and the load is not thread-safe: two threads making the first call at once fail with "lazy wrapper
    should be called at most once" (every torch version so far). The gate's fits solve their ridges in threads of their
    own, at the same time; so do LightTAR fits run in a caller's threads."""
    global _linalg_loaded
    if _linalg_loaded or device.type != "cuda":
        return
    with _LINALG_LOCK:
        if not _linalg_loaded:
            torch.linalg.cholesky_ex(torch.ones(1, 1, device=device))
            _linalg_loaded = True


class LinearModel:
    """predict(X) = X @ W + b, in float64."""

    def __init__(self, W: np.ndarray, b: np.ndarray):
        self.W, self.b = W, b

    def predict(self, X) -> np.ndarray:
        from scipy.sparse import issparse

        if issparse(X):
            return np.asarray(X.astype(np.float64) @ self.W, dtype=np.float64) + self.b
        return np.asarray(X, dtype=np.float64) @ self.W + self.b


def _plus_alpha(M: torch.Tensor, alpha: float) -> torch.Tensor:
    out = M.clone()
    out.diagonal().add_(alpha)
    return out


def spd_solve(K: torch.Tensor, alpha: float, B: torch.Tensor) -> torch.Tensor:
    """(K + alpha I)^-1 B for a symmetric positive semi-definite float64 K and alpha > 0, to float64 accuracy
    (DSPOSV): the Cholesky factor of K + alpha I in float32, then iterative refinement (the residual in float64, the
    correction from the float32 factor) until every column's residual is at float64 rounding, max|r| <= max|x| *
    ||K + alpha I||_inf * eps64 * sqrt(n); the float64 Cholesky when float32 cannot factor the system or the refinement
    does not get there. K + alpha I is never formed in float64 (one n x n float64 matrix less)."""
    M32 = K.float()
    M32.diagonal().add_(alpha)
    L, info = torch.linalg.cholesky_ex(M32)
    del M32
    if int(info) == 0:
        d = K.diagonal()
        norm = float((K.abs().sum(dim=1) - d.abs() + (d + alpha).abs()).max())
        tol = norm * float(np.finfo(np.float64).eps) * np.sqrt(K.shape[0])
        X = torch.cholesky_solve(B.float(), L).double()
        for _ in range(REFINE_MAX_STEPS):
            R = B - (K @ X + alpha * X)
            if bool((R.abs().amax(dim=0) <= X.abs().amax(dim=0) * tol).all()):
                return X
            X += torch.cholesky_solve(R.float(), L).double()
    return torch.cholesky_solve(B, torch.linalg.cholesky(_plus_alpha(K, alpha)))


# ---------------------------------------------------------------------------------------- sparse (kernel form)


def _deterministic_gram(dev: torch.device) -> bool:
    """Dense float64 GEMMs (bit-for-bit repeatable) on A100 / H100; cuSPARSE elsewhere on a GPU (its sums are not
    ordered, so the Gram matrix varies in the last bits from run to run)."""
    if dev.type != "cuda":
        return False
    major, minor = torch.cuda.get_device_capability(dev)
    return (major, minor) == (8, 0) or major == 9


def _gram_dense_chunks(Xc, dev: torch.device, chunk: int = 4096) -> torch.Tensor:
    n = Xc.shape[0]
    Xcsc = Xc.tocsc()
    R = torch.zeros((n, n), dtype=torch.float64, device=dev)
    for j in range(0, Xc.shape[1], chunk):
        S = Xcsc[:, j : j + chunk].tocoo()
        if S.nnz == 0:
            continue
        D = torch.zeros((n, S.shape[1]), dtype=torch.float64, device=dev)
        D[
            torch.as_tensor(S.row, dtype=torch.long, device=dev), torch.as_tensor(S.col, dtype=torch.long, device=dev)
        ] = torch.as_tensor(S.data, dtype=torch.float64, device=dev)
        R.addmm_(D, D.T)
    return R


def _gram_rows(X, dev: torch.device, block: int = GRAM_BLOCK) -> torch.Tensor:
    """X X' (rows x rows, float64) for a sparse X, without densifying X."""
    n = X.shape[0]
    Xc = X.tocsr().astype(np.float64)
    Xc.sum_duplicates()
    if _deterministic_gram(dev):
        return _gram_dense_chunks(Xc, dev)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")
        Xs = torch.sparse_csr_tensor(
            torch.as_tensor(Xc.indptr),
            torch.as_tensor(Xc.indices),
            torch.as_tensor(Xc.data),
            size=Xc.shape,
            dtype=torch.float64,
            device=dev,
            check_invariants=False,  # built from scipy's valid CSR
        )
    R = torch.empty((n, n), dtype=torch.float64, device=dev)
    entry_row = torch.as_tensor(np.repeat(np.arange(n, dtype=np.int64), np.diff(Xc.indptr)), device=dev)
    cols, vals = Xs.col_indices(), Xs.values()
    for i in range(0, n, block):
        s, e = int(Xc.indptr[i]), int(Xc.indptr[min(i + block, n)])
        Bd = torch.zeros((X.shape[1], min(block, n - i)), dtype=torch.float64, device=dev)
        Bd[cols[s:e], entry_row[s:e] - i] = vals[s:e]
        R[:, i : i + block] = Xs @ Bd
    return R


class KernelFolds:
    def __init__(self, X, fold_list: list, device: torch.device):
        self.dev, self.X = device, X
        self.R = _gram_rows(X, device)
        self.folds = [(torch.as_tensor(tr, device=device), torch.as_tensor(te, device=device)) for tr, te in fold_list]
        self._K: dict = {}

    def _kernel(self, k: int | None):
        if k not in self._K:
            self._K.clear()
            tr = None if k is None else self.folds[k][0]
            R = self.R if tr is None else self.R[tr][:, tr]
            rbar = R.mean(0)
            self._K[k] = (R - rbar[None, :] - rbar[:, None] + rbar.mean(), rbar)
        return self._K[k]

    def dual(self, k: int | None, alpha: float, Y):
        K, rbar = self._kernel(k)
        Yt = torch.as_tensor(np.asarray(Y, dtype=np.float64).reshape(len(Y), -1), dtype=torch.float64, device=self.dev)
        ym = Yt.mean(0)
        A = spd_solve(K, alpha, Yt - ym)
        return A, ym, rbar

    def held_out(self, k: int, A, ym, rbar) -> torch.Tensor:
        tr, te = self.folds[k]
        R_z = self.R[te][:, tr]
        C = R_z - R_z.mean(1, keepdim=True) - rbar[None, :] + rbar.mean()
        return C @ A + ym

    def primal(self, A, ym) -> LinearModel:
        """The all-rows fit as explicit (W, b): W = X'A - mu (1'A), b = y_mean - mu W."""
        A_np = A.cpu().numpy()
        X64 = self.X.astype(np.float64)
        mu = np.asarray(X64.sum(axis=0)).ravel() / X64.shape[0]
        W = np.asarray(X64.T @ A_np, dtype=np.float64) - np.outer(mu, A_np.sum(0))
        return LinearModel(W, ym.cpu().numpy() - mu @ W)


# ---------------------------------------------------------------------------------------- sparse (conjugate gradients)


def _torch_csr(A, device: torch.device) -> torch.Tensor:
    A = A.tocsr()
    return torch.sparse_csr_tensor(
        torch.as_tensor(A.indptr, dtype=torch.int64),
        torch.as_tensor(A.indices, dtype=torch.int64),
        torch.as_tensor(A.data, dtype=torch.float64),
        size=A.shape,
        device=device,
        check_invariants=False,  # built from scipy's valid CSR
    )


class CentredKernel:
    """The double-centred kernel of a sparse matrix's rows, Xc Xc' with Xc = X - 1 mu' (mu: the column means), as an
    operator: products by it cost two sparse products and are never formed (float64)."""

    def __init__(self, X, device: torch.device):
        self.X, self.Xt = _torch_csr(X, device), _torch_csr(X.T, device)
        self.mu = torch.as_tensor(np.asarray(X.mean(axis=0), dtype=np.float64).ravel(), device=device)

    def weights(self, A: torch.Tensor) -> torch.Tensor:
        """Xc' A: the primal weights of the dual coefficients A."""
        return self.Xt @ A - self.mu[:, None] * A.sum(dim=0)[None, :]

    def __call__(self, V: torch.Tensor) -> torch.Tensor:
        U = self.weights(V)
        return self.X @ U - (self.mu @ U)[None, :]


def block_cg(op, B: torch.Tensor, alpha: torch.Tensor, rtol: float, max_iter: int) -> torch.Tensor:
    """X with (K + alpha_j I) x_j = b_j for every column j (K = op, symmetric positive semi-definite, alpha_j > 0): the
    conjugate gradients of all columns at once, one product by K per step; column j stops once its residual is at
    most rtol |b_j|."""
    X, R = torch.zeros_like(B), B.clone()
    P, rs = R.clone(), (R * R).sum(dim=0)
    stop = rtol * rs.sqrt()
    active = rs.sqrt() > stop
    for _ in range(max_iter):
        if not bool(active.any()):
            break
        KP = op(P) + alpha * P
        step = torch.where(active, rs / torch.where(active, (P * KP).sum(dim=0), 1.0), 0.0)
        X += step * P
        R -= step * KP
        rn = (R * R).sum(dim=0)
        active &= rn.sqrt() > stop
        P = R + torch.where(active, rn / torch.where(rs > 0, rs, 1.0), 0.0) * P
        rs = rn
    return X


def cg_bytes(X, n_cols: int) -> int:
    """The conjugate-gradient path's device memory: the matrix and its transpose (float64 CSR), its vectors."""
    return 2 * 16 * X.nnz + 8 * n_cols * (6 * X.shape[0] + 2 * X.shape[1])


def _cg_ridge(X, Y: np.ndarray, alphas: np.ndarray, device: torch.device) -> LinearModel:
    """Ridge with intercept of every target column for every alpha (the columns of the result: alpha-major), from the
    dual system (Xc Xc' + alpha I) A = Y - mean(Y) by block conjugate gradients, on the device when its memory allows
    (else the CPU), in float64."""
    m = Y.shape[1] * len(alphas)
    if device.type == "cuda" and cg_bytes(X, m) > torch.cuda.mem_get_info(device)[0] // 2:
        device = torch.device("cpu")
    op = CentredKernel(X, device)
    ym = Y.mean(axis=0)
    B = torch.as_tensor(np.tile(Y - ym, (1, len(alphas))), dtype=torch.float64, device=device)
    al = torch.as_tensor(np.repeat(alphas, Y.shape[1]), dtype=torch.float64, device=device)
    W = op.weights(block_cg(op, B, al, CG_RTOL, CG_MAX_ITER))
    W_np = W.cpu().numpy()
    return LinearModel(W_np, np.tile(ym, len(alphas)) - op.mu.cpu().numpy() @ W_np)


def kernel_bytes(X) -> int:
    """The kernel form's device memory at its peak: the Gram matrix and one fold's kernel matrices (about 28 n^2
    bytes), the Gram's dense block of columns and the sparse matrix."""
    return 28 * X.shape[0] ** 2 + 8 * GRAM_BLOCK * X.shape[1] + 12 * X.nnz


def cross_fit_sparse(X, y: np.ndarray, task: Task, fold_list: list, alphas: tuple, device: torch.device, seed: int):
    """(out-of-fold predictions of the alpha with the best OOF metric, the all-rows model, alpha, metrics) for a sparse
    TF-IDF matrix: exact kernel form up to KERNEL_MAX_ROWS rows, else block conjugate gradients. Ties go to the smaller
    alpha. The kernel form runs on the CPU when its matrices would take more than half of the GPU's free memory (or
    do not fit after all): the same solves."""
    load_cuda_linalg(device)
    exact = X.shape[0] <= KERNEL_MAX_ROWS and X.shape[1] > 0
    if exact and device.type == "cuda" and kernel_bytes(X) > torch.cuda.mem_get_info(device)[0] // 2:
        device = torch.device("cpu")  # leave the GPU to the parts that run beside the ridge
    if exact and device.type == "cuda":
        try:
            return _cross_fit(X, y, task, fold_list, alphas, device, seed, exact)
        except torch.OutOfMemoryError:  # the kernel matrices do not fit next to the rest: the same solves on the CPU
            torch.cuda.empty_cache()
            device = torch.device("cpu")
    return _cross_fit(X, y, task, fold_list, alphas, device, seed, exact)


def _cross_fit(X, y, task: Task, fold_list: list, alphas: tuple, device: torch.device, seed: int, exact: bool):
    oofs: dict = {}
    Ys = [targets(y[tr], task, seed) for tr, _ in fold_list]
    if exact:
        kernel = KernelFolds(X, fold_list, device)
        for k in range(len(fold_list)):
            for a in alphas:
                oofs.setdefault(a, np.zeros((len(y), Ys[k].shape[1])))[fold_list[k][1]] = (
                    kernel.held_out(k, *kernel.dual(k, a, Ys[k])).cpu().numpy()
                )
    elif X.shape[1] == 0:
        for k, (_, te) in enumerate(fold_list):
            for a in alphas:
                oofs.setdefault(a, np.zeros((len(y), Ys[k].shape[1])))[te] = Ys[k].mean(axis=0)
    else:  # the dual ridge systems of every alpha and target column at once, by conjugate gradients
        al = np.asarray(alphas, dtype=np.float64)
        for k, (tr, te) in enumerate(fold_list):
            pred = _cg_ridge(X[tr], Ys[k], al, device).predict(X[te])
            for i, a in enumerate(alphas):
                oofs[a] = oofs.get(a, np.zeros((len(y), Ys[k].shape[1])))
                oofs[a][te] = pred[:, i * Ys[k].shape[1] : (i + 1) * Ys[k].shape[1]]
    metrics = [oof_metric(oofs[a], y, task) for a in alphas]
    alpha = alphas[int(np.argmax(metrics))]
    Y_all = targets(y, task, seed)
    if exact:
        A, ym, _ = kernel.dual(None, alpha, Y_all)
        model = kernel.primal(A, ym)
    elif X.shape[1] == 0:
        model = LinearModel(np.zeros((0, Y_all.shape[1])), Y_all.mean(axis=0))
    else:
        model = _cg_ridge(X, Y_all, np.array([alpha]), device)
    return oofs[alpha], model, alpha, metrics
