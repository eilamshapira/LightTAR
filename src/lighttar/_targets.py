"""Labels, cross-fitting folds, the parts' targets, their output columns and the out-of-fold selection metric."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

SEED = 42
N_FOLDS = 5
MAX_CLASS_COLUMNS = 10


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


def oof_metric(P: np.ndarray, y: np.ndarray, task: Task) -> float:
    """AUROC (binary), macro one-vs-rest AUROC over the classes present (multiclass), Spearman (regression)."""
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    if not task.is_cls:
        r = spearmanr(P[:, 0], y)[0]
        return float(r) if np.isfinite(r) else -np.inf
    if task.n_classes == 2:
        return float(roc_auc_score(y == 1, P[:, 1])) if 0 < (y == 1).sum() < len(y) else -np.inf
    aucs = _macro_auc_terms(P, y, task.n_classes)
    return float(np.mean(aucs)) if len(aucs) else -np.inf


def _macro_auc_terms(P: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """One-vs-rest AUROC of every class present, in the rank (Mann-Whitney) form, ties counted one half."""
    from scipy.stats import rankdata

    keep = [k for k in range(n_classes) if 0 < (y == k).sum() < len(y)]
    if not keep:
        return np.zeros(0)
    R = rankdata(np.asarray(P[:, keep], dtype=np.float64), method="average", axis=0)
    col = np.full(n_classes, -1, dtype=np.int64)
    col[keep] = np.arange(len(keep))
    rows = np.nonzero(col[y] >= 0)[0]
    rank_sum = np.bincount(col[y[rows]], weights=R[rows, col[y[rows]]], minlength=len(keep))
    n_pos = np.bincount(col[y[rows]], minlength=len(keep)).astype(np.float64)
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * (len(y) - n_pos))
