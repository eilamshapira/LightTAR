"""Labels, cross-fitting folds, the parts' targets, their output columns and the out-of-fold selection metric."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

SEED = 42
N_FOLDS = 5
MAX_CLASS_COLUMNS = 10
TIE_RTOL = 1e-9  # predictions this close, relative to their column's largest magnitude, rank as tied (tie_ranks)


@dataclass(frozen=True)
class Task:
    is_cls: bool
    n_classes: int  # 1 for regression


def label_ids(y, is_cls: bool) -> tuple[np.ndarray, list]:
    """Class ids 0..C-1 in sorted order of the class names (as strings), or float targets for regression."""
    y = pd.Series(np.asarray(y)) if not isinstance(y, pd.Series) else y
    if not is_cls:
        return pd.to_numeric(y).to_numpy(dtype=float), []
    names = y.astype(str)
    classes = sorted(names.unique())
    return names.map({c: i for i, c in enumerate(classes)}).to_numpy(), classes


def folds(y: np.ndarray, task: Task, seed: int = SEED, n_folds: int = N_FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    """(training positions, held-out positions) per fold; stratified when every class has n_folds rows."""
    n = len(y)
    if task.is_cls and pd.Series(y).value_counts().min() >= n_folds:
        split = StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(n), y)
    else:
        split = KFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(n))
    return [(tr, te) for tr, te in split]


def rank_gauss(y: np.ndarray, seed: int = SEED) -> np.ndarray:
    from sklearn.preprocessing import QuantileTransformer

    qt = QuantileTransformer(n_quantiles=min(1000, len(y)), output_distribution="normal", random_state=seed)
    return qt.fit_transform(np.asarray(y, dtype=float)[:, None])[:, 0]


def targets(y: np.ndarray, task: Task, seed: int = SEED) -> np.ndarray:
    """One-hot classes, or the rank-Gaussian of exactly these rows' targets (one column)."""
    if task.is_cls:
        return np.eye(task.n_classes)[y]
    return rank_gauss(y, seed)[:, None]


def top_classes(y: np.ndarray, task: Task) -> np.ndarray | None:
    """With more than 10 classes: the 10 most frequent training classes (ties by class id)."""
    if not task.is_cls or task.n_classes <= MAX_CLASS_COLUMNS:
        return None
    counts = np.bincount(y, minlength=task.n_classes)
    return np.argsort(-counts, kind="stable")[:MAX_CLASS_COLUMNS]


def class_columns(P: np.ndarray, task: Task, top: np.ndarray | None) -> np.ndarray:
    """A part's output columns: regression 1; binary the class-1 score; 3..10 classes C-1 scores; more than 10
    classes the top-10 class scores, the max probability and the entropy (scores clipped at 0, renormalised)."""
    if not task.is_cls:
        return P
    if task.n_classes == 2:
        return P[:, 1:2]
    if top is None:
        return P[:, 1:]
    q = np.clip(P, 0.0, None)
    tot = q.sum(axis=1, keepdims=True)
    q = np.where(tot > 0, q / np.where(tot > 0, tot, 1.0), 1.0 / task.n_classes)
    ent = -(q * np.log(np.clip(q, 1e-12, None))).sum(axis=1, keepdims=True)
    return np.hstack([P[:, top], q.max(axis=1, keepdims=True), ent])


def tie_ranks(V: np.ndarray, rtol: float = TIE_RTOL) -> np.ndarray:
    """Average ranks (from 1) down each column of V (n, c), ties counted one half. Values that differ from their
    neighbour in sorted order by at most rtol times the column's largest magnitude are tied: rows that are equal in
    exact arithmetic (such as the many rows with the same cell) come out of a read-out differing in their last bits, in
    an order that changes from run to run with the summation order, and those bits must not rank them. rtol=0: exact
    ties only (as scipy's rankdata)."""
    V = np.asarray(V, dtype=np.float64)
    n = V.shape[0]
    order = np.argsort(V, axis=0, kind="stable")
    s = np.take_along_axis(V, order, axis=0)
    starts = np.ones(s.shape, dtype=bool)  # the first value of each group of tied values
    starts[1:] = np.diff(s, axis=0) > rtol * np.abs(s).max(axis=0, initial=0.0)
    ends = np.ones(s.shape, dtype=bool)
    ends[:-1] = starts[1:]
    i = np.broadcast_to(np.arange(n)[:, None], s.shape)
    first = np.maximum.accumulate(np.where(starts, i, 0), axis=0)
    last = np.minimum.accumulate(np.where(ends, i, n - 1)[::-1], axis=0)[::-1]
    R = np.empty_like(s)
    np.put_along_axis(R, order, (first + last) / 2.0 + 1.0, axis=0)
    return R


def oof_metric(P: np.ndarray, y: np.ndarray, task: Task) -> float:
    """AUROC (binary), macro one-vs-rest AUROC over the classes present (multiclass), Spearman (regression), all from
    the ranks of the predictions with numerically tied predictions tied (tie_ranks). -inf where undefined."""
    P = np.asarray(P, dtype=np.float64)
    if not np.isfinite(P).all():
        return -np.inf
    if not task.is_cls:
        a = tie_ranks(P[:, :1])[:, 0]
        b = tie_ranks(np.asarray(y, dtype=np.float64)[:, None], rtol=0.0)[:, 0]  # the targets' own ties are exact
        a, b = a - a.mean(), b - b.mean()
        den = float(np.sqrt((a @ a) * (b @ b)))
        return float(a @ b) / den if den > 0 else -np.inf
    classes = [1] if task.n_classes == 2 else range(task.n_classes)
    aucs = _auc_terms(P, y, [k for k in classes if 0 < (y == k).sum() < len(y)])
    return float(np.mean(aucs)) if len(aucs) else -np.inf


def _auc_terms(P: np.ndarray, y: np.ndarray, keep: list[int]) -> np.ndarray:
    """One-vs-rest AUROC of each class in keep (its column of P), in the rank (Mann-Whitney) form."""
    if not keep:
        return np.zeros(0)
    R = tie_ranks(P[:, keep])
    pos = y[:, None] == np.asarray(keep)[None, :]
    n_pos = pos.sum(axis=0).astype(np.float64)
    rank_sum = np.where(pos, R, 0.0).sum(axis=0)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * (len(y) - n_pos))
