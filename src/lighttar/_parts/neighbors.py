"""Neighbour part: the targets of the k nearest training rows by cosine similarity of the frozen embeddings,
weighted by 1 / distance; one view per text column and one of all columns (multiclass: all columns only).
k = the cube root of the number of training rows (the method; "cbrt"), or a fixed number."""

from __future__ import annotations

import numpy as np
import torch

from .._targets import class_columns, targets

K = 20  # a fixed k (Neighbors(k=20)); the default is the cube root of the training rows
ALL = "__all__"


def resolved_k(k, n_rows: int) -> int:
    """The neighbour count for n_rows training rows: k itself, or round(n_rows ** (1/3)) (at least 1) for "cbrt"."""
    return max(1, int(round(n_rows ** (1 / 3)))) if k == "cbrt" else int(k)


def _normalise(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


def _views(embeddings: dict, columns: list[str], per_column: bool) -> dict:
    views = {ALL: _normalise(np.mean([embeddings[col] for col in columns], axis=0))}
    return {**{col: embeddings[col] for col in columns}, **views} if per_column else views


def neighbour_average(
    E_tr: np.ndarray, Y: np.ndarray, E_q: np.ndarray, device: torch.device, k: int = K, chunk: int = 4096
) -> np.ndarray:
    dev = device if device.type == "cuda" else torch.device("cpu")
    A = torch.as_tensor(np.ascontiguousarray(E_tr, dtype=np.float32), device=dev)
    k = min(k, len(E_tr))
    dists, idxs = [], []
    for s in range(0, len(E_q), chunk):
        B = torch.as_tensor(np.ascontiguousarray(E_q[s : s + chunk], dtype=np.float32), device=dev)
        sim, idx = torch.topk(B @ A.T, k, dim=1)
        dists.append(np.clip(1.0 - sim.cpu().numpy().astype(np.float64), 0.0, None))
        idxs.append(idx.cpu().numpy())
    dist, idx = np.concatenate(dists), np.concatenate(idxs)
    w = 1.0 / (dist + 1e-6)
    w = w / w.sum(axis=1, keepdims=True)
    return np.einsum("nk,nkc->nc", w, Y[idx])


class Neighbors:
    name = "neighbors"

    def __init__(self, k="cbrt"):
        self.k_setting = k

    def fit_transform(self, data, ctx) -> dict:
        self.k = resolved_k(self.k_setting, len(ctx.y))  # the same k for the training rows and for new rows
        self.per_column = not (ctx.task.is_cls and ctx.task.n_classes > 2)
        self.task, self.top, self.device = ctx.task, ctx.top, ctx.device
        views = _views(data.embeddings, data.columns, self.per_column)
        self.Y = targets(ctx.y, ctx.task, ctx.seed)
        self.views = views
        out = {}
        for view, E in views.items():
            P = None
            for tr, te in ctx.folds:
                p = neighbour_average(E[tr], targets(ctx.y[tr], ctx.task, ctx.seed), E[te], ctx.device, self.k)
                P = np.zeros((len(ctx.y), p.shape[1])) if P is None else P
                P[te] = p
            out[f"nbr:{view}"] = class_columns(P, ctx.task, ctx.top)
        return out

    def transform(self, data) -> dict:
        views = _views(data.embeddings, data.columns, self.per_column)
        return {
            f"nbr:{view}": class_columns(
                neighbour_average(E, self.Y, views[view], self.device, self.k), self.task, self.top
            )
            for view, E in self.views.items()
        }
