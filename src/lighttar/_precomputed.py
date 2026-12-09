"""PrecomputedEncoder: encoder states computed elsewhere, looked up by the cell, in place of running the encoder."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

MISSING_KEY = "Unknown Value"  # the key of a missing cell


def cell_keys(values: Sequence) -> list[str]:
    """The lookup keys of a column's cells: each value as a string, a missing value as "Unknown Value"."""
    return [MISSING_KEY if v is None or (np.isscalar(v) and pd.isna(v)) else str(v) for v in values]


class PrecomputedEncoder:
    """Encoder states computed elsewhere, looked up by the cell: ``LightTAR(encoder=PrecomputedEncoder(vectors))``.

    A cell's key is its value as a string (``str(value)``; a missing value is "Unknown Value"); no template is applied.
    ``transform`` looks up the new rows' cells the same way, so it also works inside ``Pipeline.predict``. A column's
    vectors replace the encoder for the layers they hold: the PCA and ``neighbors`` read the last layer, ``pls`` the
    last and the middle layer. With both layers, and ``attention=False``, the encoder is not loaded at all; the
    attention reads every token of a layer, which is not stored here, so it still runs the encoder.

    Parameters
    ----------
    vectors : mapping
        ``{key: vector}`` shared by all columns, or ``{column: {key: vector}}``. A vector is ``(width,)``, the last
        layer, or ``(2, width)``, the last and the middle layer, the same shape for every key of a column. For a text
        column: the masked mean pool of the encoder's tokens, the last layer L2-normalised (the encoder's input is
        ``"passage: {column}: {value}"``). For an image column: the CLS token, before the final layer norm.
    fallback : bool, default False
        Encode the cells that have no vector with the encoder (``model_name`` or ``image_model_name``). False: a cell
        without a vector raises ``KeyError``.
    """

    def __init__(self, vectors: Mapping, fallback: bool = False):
        self.vectors = vectors
        self.fallback = fallback

    def __deepcopy__(self, memo):  # the table is read-only and can be large: copies share it
        return copy.copy(self)

    def __repr__(self) -> str:
        return f"PrecomputedEncoder(<{len(self.vectors)} entries>, fallback={self.fallback})"

    def _table(self, column) -> Mapping:
        first = next(iter(self.vectors.values()), None)
        if not isinstance(first, Mapping):
            return self.vectors
        if column in self.vectors:
            return self.vectors[column]
        return {str(k): v for k, v in self.vectors.items()}.get(str(column), {})

    def lookup(self, values: Sequence, column) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """(last layer (n, width), middle layer (n, width) or None, the rows without a vector) of a column's cells;
        the rows without a vector are left at zero."""
        keys = cell_keys(values)
        table = self._table(column)
        found = [table.get(k) for k in keys]
        miss = np.array([i for i, v in enumerate(found) if v is None], dtype=np.int64)
        if len(miss) and not self.fallback:
            shown = ", ".join(repr(keys[i]) for i in miss[:3])
            raise KeyError(f"{len(miss)} cells of column {column!r} have no precomputed vector, e.g. {shown}")
        shapes = {np.shape(v) for v in found if v is not None}
        if not shapes:
            return np.zeros((len(keys), 0), np.float32), None, miss
        if len(shapes) > 1:
            raise ValueError(f"the vectors of column {column!r} differ in shape: {sorted(shapes)}")
        shape = shapes.pop()
        if len(shape) == 1:
            shape = (1, *shape)
        if len(shape) != 2 or shape[0] not in (1, 2):
            raise ValueError(
                f"a vector is (width,) or (2, width) [last layer, middle layer]; column {column!r}: {shape}"
            )
        H = np.zeros((len(keys), *shape), np.float32)
        for i, v in enumerate(found):
            if v is not None:
                H[i] = np.asarray(v, dtype=np.float32).reshape(shape)
        return H[:, 0], (H[:, 1] if shape[0] == 2 else None), miss
