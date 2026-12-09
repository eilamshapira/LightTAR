"""Adaptive PLS: supervised directions per text column from two encoder layers, the last (the frozen sentence
embedding) and the middle one (half the depth: layer 6 of 12), each L2-normalised per row; continuum-regression
directions (PLS shrunk toward PCA, m = 60; the projection is .._core.LightTARProjection).

How many directions a column keeps (adaptive): the training rows get cross-fitted directions (each row's from the fit on
the other folds); direction j is kept while an out-of-fold least-squares read-out of the target from [the other parts'
columns + the first j directions] is strictly better than from [the other parts' columns + the first j-1]; the first
that is not stops the column; 0 allowed; no cap (fitted in stages 4 -> 10 -> 30 -> 100 -> all, each stage only for the
columns that used every direction of the previous one; the deflation is deterministic, so the first directions never
change). The read-out is computed through BaseResidual: the other parts' columns are factored once per fold (thin SVD)
and every candidate direction costs one small regression (Frisch-Waugh-Lovell: the same least-squares predictions as
the joint fit)."""

from __future__ import annotations

import numpy as np

from .._core import LightTARProjection, _moment_sums, raw_target
from .._targets import Task, oof_metric

LAYERS = ("last", "middle")  # the keys of a column's two layers in `states`
M = 60.0
STAGE_K = 4  # directions fitted first
STAGES = (10, 30, 100)  # then, for the columns that used them all: 10, 30, 100 and finally every direction


def layer_inputs(states: dict, col: str, rows: np.ndarray) -> list[np.ndarray]:
    """[last layer, middle layer] of one column for `rows`, each row L2-normalised. states: {col: {key: (n, width)}}."""
    out = []
    for layer in LAYERS:
        h = states[col][layer][rows].astype(np.float64)
        out.append(h / np.clip(np.linalg.norm(h, axis=1, keepdims=True), 1e-12, None))
    return out


def _projection(n_supervised: int, is_cls: bool) -> LightTARProjection:
    return LightTARProjection(
        n_anchor=0, n_supervised=n_supervised, m=M, task="classification" if is_cls else "regression"
    )


def _oof_from_fits(X: list, n: int, folds, fold_models, k: int) -> np.ndarray:
    """Cross-fitted directions: each fold's rows from the fit on the other folds. k = the all-rows fit's number of
    directions (the only ones other rows can get). A fold's fit may find MORE directions than the all-rows fit (a column
    with few distinct values, where the all-rows deflation runs out of variance first); only its first k are used. A
    fold with fewer leaves zeros."""
    Z = np.zeros((n, k), dtype=np.float64)
    for (_, te), fm in zip(folds, fold_models):
        Zf = fm.transform([x[te] for x in X])
        m = min(Zf.shape[1], k)
        Z[np.ix_(te, range(m))] = Zf[:, :m]
    return Z


def _run_fits(tasks, ctx) -> dict:
    """{(col, r, K): fitted projection}: K directions fitted from summed moments, on all rows (r = -1) or all but fold
    r. The deflation is deterministic (fixed Lanczos start), so the first j directions of a K-direction fit are those of
    any fit with more directions."""
    dims, parts, totals, classes, is_cls = ctx
    out = {}
    for col, r, K in tasks:
        A = totals[col] if r < 0 else totals[col] - parts[col][r]
        out[(col, r, K)] = _projection(K, is_cls)._fit_from_sums(A, dims[col], classes)
    return out


class BaseResidual:
    """The adaptive read-out at the cost of a small regression per direction. The least-squares read-out of
    [1, base, first j directions] equals (Frisch-Waugh-Lovell) the read-out of [1, base] plus the read-out of the
    directions' residual on the target's residual, both residuals taken on [1, base]. So [1, base] is factored ONCE per
    fold (thin SVD, small singular values dropped as lstsq does), for every text column and every j; each candidate
    direction then costs one small regression on j columns. Same predictions as the joint fit whenever
    [1, base, Z] has full column rank (else both are least-squares fits of the same space; a direction inside the
    base's span adds nothing, see residuals)."""

    def __init__(self, base: np.ndarray, Y: np.ndarray, folds):
        B = np.nan_to_num(np.asarray(base, dtype=np.float64))
        self.n_base, self.Y = B.shape[1], Y
        self.folds, self.U, self.H, self.Ry, self.Pb, self.s0 = folds, [], [], [], [], []
        for tr, te in folds:
            A = np.hstack([np.ones((len(tr), 1)), B[tr]])
            U, s, Vt = np.linalg.svd(A, full_matrices=False)
            keep = s > np.finfo(np.float64).eps * max(A.shape) * (s[0] if len(s) else 1.0)
            U = U[:, keep]
            H = (np.hstack([np.ones((len(te), 1)), B[te]]) @ Vt[keep].T) / s[keep]  # test rows -> coefficients of U
            c = U.T @ Y[tr]
            self.U.append(U), self.H.append(H), self.Ry.append(Y[tr] - U @ c), self.Pb.append(H @ c)
            self.s0.append(float(s[0]) if len(s) else 1.0)

    def extend(self, A2: np.ndarray) -> BaseResidual:
        """Add columns to the base without factoring it again (the parallel run factors the other parts' columns while
        the attention trains and adds the attention's columns here). Per fold: the new columns' residual on the
        current basis (projected twice, as classical Gram-Schmidt twice), its thin SVD (singular values dropped by the
        same rule as the base's), appended to the basis. Same column space as factoring [1, base, A2] at once."""
        A2 = np.nan_to_num(np.asarray(A2, dtype=np.float64))
        if A2.ndim == 1:
            A2 = A2[:, None]
        if A2.shape[1] == 0:
            return self
        self.n_base += A2.shape[1]
        for i, (tr, te) in enumerate(self.folds):
            U, H = self.U[i], self.H[i]
            M = U.T @ A2[tr]
            R, Rte = A2[tr] - U @ M, A2[te] - H @ M
            M2 = U.T @ R
            R, Rte = R - U @ M2, Rte - H @ M2
            u, s, vt = np.linalg.svd(R, full_matrices=False)
            tol = (
                np.finfo(np.float64).eps
                * max(len(tr), self.n_base + 1)
                * max(self.s0[i], float(s[0]) if len(s) else 0.0)
            )
            keep = s > tol
            U1, H1 = u[:, keep], (Rte @ vt[keep].T) / s[keep]
            c1 = U1.T @ self.Y[tr]
            self.U[i], self.H[i] = np.hstack([U, U1]), np.hstack([H, H1])
            self.Ry[i], self.Pb[i] = self.Ry[i] - U1 @ c1, self.Pb[i] + H1 @ c1
        return self

    def base_signal(self, y, Y, is_cls, n_classes) -> float:
        return self._metric(
            [np.zeros((p.shape[0], 0)) for p in self.Pb], [None] * len(self.Pb), y, Y, is_cls, n_classes, 0
        )

    def residuals(self, Z: np.ndarray):
        """(training residuals, test residuals) of the directions on [1, base], per fold, projected twice (as classical
        Gram-Schmidt twice). A direction whose training residual is rounding, at most eps * max(rows, base columns + 1)
        of its own norm (as when the base already spans the fold's training rows: as many base columns as rows), lies in
        the base's span: it is set to zero, so it adds nothing to the read-out instead of a fit to rounding."""
        tr_out, te_out = [], []
        for (tr, te), U, H in zip(self.folds, self.U, self.H):
            c = U.T @ Z[tr]
            R, Rte = Z[tr] - U @ c, Z[te] - H @ c
            c = U.T @ R
            R, Rte = R - U @ c, Rte - H @ c
            tol = np.finfo(np.float64).eps * max(len(tr), self.n_base + 1)
            flat = np.linalg.norm(R, axis=0) <= tol * np.linalg.norm(Z[tr], axis=0)
            R[:, flat], Rte[:, flat] = 0.0, 0.0
            tr_out.append(R), te_out.append(Rte)
        return tr_out, te_out

    def _metric(self, Zte, Ztr, y, Y, is_cls, n_classes, j) -> float:
        P = np.zeros((len(y), Y.shape[1]))
        for (_, te), Ry, Pb, zt, zr in zip(self.folds, self.Ry, self.Pb, Zte, Ztr):
            P[te] = Pb if j == 0 else Pb + zt[:, :j] @ np.linalg.lstsq(zr[:, :j], Ry, rcond=None)[0]
        m = oof_metric(P, y, Task(is_cls, n_classes))
        return m if np.isfinite(m) else (0.5 if is_cls else 0.0)

    def signal(self, res, j, y, Y, is_cls, n_classes) -> float:
        return self._metric(res[1], res[0], y, Y, is_cls, n_classes, j)


def greedy_count(
    Z: np.ndarray,
    y: np.ndarray,
    Y: np.ndarray,
    is_cls: bool,
    n_classes: int,
    resid: BaseResidual,
    base_signal: float | None = None,
) -> int:
    """Add the directions (columns of Z, in order) one at a time and keep direction j while the out-of-fold read-out of
    [base, first j] is strictly better than of [base, first j-1]; stop at the first that is not (the count may be 0).
    resid: the other parts' columns of the same rows, factored (BaseResidual)."""
    res = resid.residuals(np.asarray(Z, dtype=np.float64))
    prev, k = (resid.base_signal(y, Y, is_cls, n_classes) if base_signal is None else base_signal), 0
    for j in range(1, Z.shape[1] + 1):
        s_j = resid.signal(res, j, y, Y, is_cls, n_classes)
        if not s_j > prev:
            break
        k, prev = j, s_j
    return k


class PLS:
    """The adaptive PLS part, fitted in two halves so the parallel run can start the first early."""

    name = "pls"

    def prepare(self, states: dict, columns: list[str], ctx) -> None:
        """The first half: the layer inputs, the moment sums and the first-stage fits of every column. Needs neither
        the other parts' columns nor the attention, so the parallel run does it while the attention trains.
        states: {col: {"last": (n, width) embeddings, "middle": (n, width) the middle layer}}."""
        self.columns = sorted(columns)
        y, is_cls, folds = ctx.y, ctx.task.is_cls, ctx.folds
        pool = np.arange(len(y))
        Yraw, classes = raw_target(y, is_cls)
        X = {col: layer_inputs(states, col, pool) for col in self.columns}
        parts = {col: [_moment_sums([x[te] for x in X[col]], Yraw[te]) for _, te in folds] for col in self.columns}
        cap = min(sum(x.shape[1] for x in X[col]) for col in self.columns) if self.columns else STAGES[0]
        fit_ctx = (
            {col: [x.shape[1] for x in X[col]] for col in self.columns},
            parts,
            {col: np.sum(parts[col], axis=0) for col in self.columns},  # all folds' moments, per column
            classes if is_cls else None,
            is_cls,
        )
        R = [-1] + list(range(len(folds)))  # -1: all rows; r: all but fold r
        fits = _run_fits([(col, r, STAGE_K) for col in self.columns for r in R], fit_ctx)
        self._prep = dict(X=X, ctx=fit_ctx, cap=cap, R=R, fits=fits)

    def finish(self, ctx, Y: np.ndarray, resid: BaseResidual) -> dict:
        """The second half: the count of every column on top of the other parts' columns (`resid`, already factored),
        the later fitting stages, and the training rows' cross-fitted directions."""
        y, is_cls, n_classes, folds = ctx.y, ctx.task.is_cls, ctx.task.n_classes, ctx.folds
        X, fits, cap, R, fit_ctx = (self._prep[k] for k in ("X", "fits", "cap", "R", "ctx"))
        base_sig = resid.base_signal(y, Y, is_cls, n_classes)  # once, for every column

        def count(col, K):
            full, fold_models = fits[(col, -1, K)], [fits[(col, r, K)] for r in range(len(folds))]
            oof = _oof_from_fits(X[col], len(y), folds, fold_models, full.n_supervised_)
            k = greedy_count(oof, y, Y, is_cls, n_classes, resid, base_signal=base_sig)
            return k, full, oof

        res = {col: count(col, STAGE_K) for col in self.columns}
        K = STAGE_K
        for K1 in sorted({s for s in (*STAGES, cap) if STAGE_K < s <= cap}):  # columns whose count used every direction
            if K1 <= K:
                continue
            more = [col for col in self.columns if res[col][0] >= res[col][1].n_supervised_ == K]
            if not more:
                break
            fits.update(_run_fits([(col, r, K1) for col in more for r in R], fit_ctx))  # same first K directions
            res.update({col: count(col, K1) for col in more})
            K = K1
        del self._prep
        self.models, self.counts, out = {}, {}, {}
        for col in self.columns:
            k, full, oof = res[col]
            self.models[col], self.counts[col] = full, int(k)
            out[f"pls:{col}"] = oof[:, :k].astype(np.float32)  # the training rows' cross-fitted directions
        return out

    def transform(self, states: dict) -> dict:
        """New rows' directions from the fits on all training rows."""
        out = {}
        for col in sorted(self.models):
            rows = np.arange(len(states[col][LAYERS[0]]))
            Z = self.models[col].transform(layer_inputs(states, col, rows))
            out[f"pls:{col}"] = Z[:, : self.counts[col]].astype(np.float32)
        return out
