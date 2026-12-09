"""LightTAR: a scikit-learn transformer that replaces the text and image columns of a DataFrame with numeric
features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ._columns import detect_image_columns, detect_text_columns
from ._layers import ATTENTION_DEPTH, resolve_layer
from ._precomputed import PrecomputedEncoder

MODEL_NAME = "intfloat/e5-small-v2"
IMAGE_MODEL_NAME = "facebook/dinov3-vits16-pretrain-lvd1689m"
SEED = 42
_PARTS = ("lexical", "neighbors", "numeracy", "attention", "pls")
_IMAGE_PARTS = ("neighbors", "attention", "pls")
_SHORT = {"lex": "lexical", "nbr": "neighbors", "num": "numeracy", "attn": "attention", "pls": "pls"}


def _output_name(owner: str, feature: str) -> str:
    """'lex:__all__#0' -> '<owner>__lexical_0'; 'nbr:__all__#0' -> '<owner>__neighbors_all_0'; a PLS block is named
    after its own text column ('pls:title#0' -> 'title__pls_0') whichever frame holds it."""
    block, j = feature.split("#", 1)
    group, view = block.split(":", 1)
    if group == "pls":
        return f"{view}__pls_{j}"
    tag = _SHORT[group] + ("_all" if group == "nbr" and view == "__all__" else "")
    return f"{owner}__{tag}_{j}"


def _fit_featurize(featurizer, rows, need: bool, y, apply_rows=None, jobs=None, attention=None) -> tuple:
    """(out-of-fold frames of the training rows, frames of apply_rows from the fit or None): Featurizer.fit_apply; with
    none of its parts on, only the encoder pass that adds the missing embeddings, and empty frames."""
    if not featurizer.parts:
        featurizer.encode(rows, need_embeddings=need)
        if apply_rows is not None:
            featurizer.encode(apply_rows, need_embeddings=need)

        def empty(r):
            return {col: pd.DataFrame(np.zeros((r.n, 0))) for col in r.columns}

        return empty(rows), (None if apply_rows is None else empty(apply_rows))
    return featurizer.fit_apply(rows, y, need, apply_rows, jobs, attention)


def _featurize(featurizer, rows, need: bool, n_rows: int, y=None) -> dict:
    """{column: DataFrame} of one featurizer: its out-of-fold features of the training rows (y given) or its features
    of new rows; with none of its parts on, only the encoder pass that adds the missing embeddings, and empty frames."""
    if not featurizer.parts:
        featurizer.encode(rows, need_embeddings=need)
        return {col: pd.DataFrame(np.zeros((n_rows, 0))) for col in rows.columns}
    if y is not None:
        return featurizer.fit_transform(rows, y, need_embeddings=need)
    return featurizer.transform(rows, need_embeddings=need)


class LightTAR(TransformerMixin, BaseEstimator):
    """Replaces each text column with the PCA of its frozen sentence embedding and the features of the switched-on
    groups, and each image column with the PCA of its frozen image embedding and the features of the switched-on
    groups that read an encoder (neighbors, attention, pls). Other columns pass through unchanged. Text and image
    columns are fitted separately: the features of one kind do not depend on the columns of the other.

    ``fit_transform(X, y)`` gives the training rows out-of-fold features (each row's features come from parts fitted
    without its label); ``transform(X)`` gives new rows the features of the parts fitted on all training rows. With
    every group switched off the output is the PCA of each column's embedding only.

    Parameters
    ----------
    columns : "auto" or list of str, default "auto"
        The text and image columns. "auto" (or None) finds them when fitting: the image columns with
        ``detect_image_columns``, the text columns with ``detect_text_columns`` among the others. A listed column is an
        image column when ``detect_image_columns`` finds it, else a text column.
    lexical, neighbors, numeracy, attention, pls : bool, default True
        The feature groups (see the README). Image columns get neighbors, attention and pls.
    n_pca : int, default 30
        PCA components of each column's frozen embedding (0: none).
    task : {"auto", "classification", "regression"}, default "auto"
        "auto": float targets are regression, any other target is classification.
    attention_layer : int or float, default 2/3
        The encoder layer the attention reads, in the text and in the image encoder: a float in (0, 1] is a depth
        relative to the encoder, the layer ``floor(depth * layers + 0.5)`` (2/3: layer 8 of 12, 16 of 24); an int is
        the layer's number (negative: counted from the last). ``pls`` reads the last and the middle layer (depth 0.5:
        6 of 12, 12 of 24).
    neighbors_k : "cbrt" or int, default "cbrt"
        Neighbours per row: the cube root of the training rows, or a fixed number.
    model_name : str, default "intfloat/e5-small-v2"
        The frozen text encoder (a Hugging Face checkpoint).
    image_model_name : str, default "facebook/dinov3-vits16-pretrain-lvd1689m"
        The frozen image encoder (a Hugging Face vision checkpoint with an image processor).
    image_folder : str or None, default None
        The folder that image paths are joined to (None: the paths are used as they are).
    device : str or None, default None
        The torch device; None takes a GPU when one is available.
    random_state : int, default 42
        Seed of the folds, the PCA and the attention.
    parallel : bool, default True
        Run independent parts at the same time; False runs them one after the other (the same columns).
    encoder : PrecomputedEncoder or None, default None
        Precomputed encoder states, looked up by the cell, in place of running the encoders for the layers they hold
        (see ``PrecomputedEncoder``). Precomputed states can also be passed to ``fit``, ``fit_transform`` and
        ``transform`` as ``embeddings`` or ``layer_states``.
    """

    def __init__(
        self,
        columns: str | Sequence[str] | None = "auto",
        lexical: bool = True,
        neighbors: bool = True,
        numeracy: bool = True,
        attention: bool = True,
        pls: bool = True,
        n_pca: int = 30,
        task: str = "auto",
        attention_layer: int | float = ATTENTION_DEPTH,
        neighbors_k: Any = "cbrt",
        model_name: str = MODEL_NAME,
        device: str | None = None,
        random_state: int = SEED,
        parallel: bool = True,
        image_model_name: str = IMAGE_MODEL_NAME,
        image_folder: str | None = None,
        encoder: PrecomputedEncoder | None = None,
    ):
        self.columns = columns
        self.lexical = lexical
        self.neighbors = neighbors
        self.numeracy = numeracy
        self.attention = attention
        self.pls = pls
        self.n_pca = n_pca
        self.task = task
        self.attention_layer = attention_layer
        self.neighbors_k = neighbors_k
        self.model_name = model_name
        self.device = device
        self.random_state = random_state
        self.parallel = parallel
        self.image_model_name = image_model_name
        self.image_folder = image_folder
        self.encoder = encoder

    def fit(
        self,
        X: pd.DataFrame,
        y,
        embeddings: Mapping[str, Any] | None = None,
        layer_states: Mapping[str, Any] | None = None,
    ) -> LightTAR:
        self.fit_transform(X, y, embeddings=embeddings, layer_states=layer_states)
        return self

    def fit_transform(
        self,
        X: pd.DataFrame,
        y=None,
        embeddings: Mapping[str, Any] | None = None,
        layer_states: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Fit on the training rows and return their out-of-fold features.

        Precomputed encoder states, one row per row of X, replace the encoder for the layers they hold:
        ``embeddings``, ``{column: (n_rows, width) array}``, the frozen embedding (the last layer), and
        ``layer_states``, ``{column: (n_rows, 2, width) array}``, the last and the middle layer (or
        ``(n_rows, width)``, the last). For a text column: the masked mean pool of the encoder's tokens, the last layer
        L2-normalised; for an image column: the CLS token, before the final layer norm. With both layers of every
        column and ``attention=False`` the encoder is not loaded."""
        self._setup(X, y)
        rows, need = self._rows(X, embeddings, layer_states)
        image_rows = self._image_rows(X, embeddings, layer_states)
        return self._fit_rows(X, y, rows, image_rows, need)[0]

    def _setup(self, X: pd.DataFrame, y, columns: tuple | None = None) -> None:
        """Checks the rows, the labels and the settings, finds the text and image columns (or takes `columns`, (text
        columns, image columns) found elsewhere) and makes the featurizers."""
        from ._featurizer import Featurizer

        if y is None:
            raise ValueError("LightTAR needs the training labels")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        text_columns, image_columns = self._find_columns(X) if columns is None else columns
        if not text_columns and not image_columns:
            raise ValueError("no text or image columns: none were found in X; pass columns=[...]")
        self.text_columns_ = sorted(text_columns, key=str)
        self.image_columns_ = sorted(image_columns, key=str)
        self.columns_ = self.text_columns_ + self.image_columns_
        self._check_frame(X)
        self.is_classification_ = self._is_classification(y)
        self.parts_ = tuple(p for p in _PARTS if getattr(self, p))
        self.image_parts_ = tuple(p for p in self.parts_ if p in _IMAGE_PARTS)
        if self.encoder is not None and not isinstance(self.encoder, PrecomputedEncoder):
            raise TypeError(
                "encoder takes a PrecomputedEncoder or None; the encoders themselves are model_name and "
                "image_model_name"
            )
        resolve_layer(self.attention_layer, 10**6)  # its type now; a layer number against the encoder's, when read
        if self.neighbors_k != "cbrt" and not (
            isinstance(self.neighbors_k, (int, np.integer)) and self.neighbors_k > 0
        ):
            raise ValueError('neighbors_k must be "cbrt" or a positive integer')
        kw = dict(attention_layer=self.attention_layer, neighbors_k=self.neighbors_k, parallel=self.parallel)
        self.featurizer_ = Featurizer(
            self.text_columns_,
            self.parts_,
            self.is_classification_,
            self.model_name,
            self.device,
            self.random_state,
            **kw,
        )
        self.image_featurizer_ = None
        if self.image_columns_:
            self.image_featurizer_ = Featurizer(
                self.image_columns_,
                self.image_parts_,
                self.is_classification_,
                self.image_model_name,
                self.device,
                self.random_state,
                image=True,
                **kw,
            )

    def _fit_rows(self, X: pd.DataFrame, y, rows, image_rows, need: bool, apply=None, jobs=None, attention=None):
        """fit_transform's work once the rows' cells (and their given layers) are ready: (the training rows' out-of-fold
        features, None), or with apply = (X, rows, image_rows) of other rows also those rows' features from the fit, as
        transform gives them. jobs: the text featurizer's forked jobs, started by the caller (Featurizer.start_jobs);
        attention: {"text" / "image": a function that fits that featurizer's attention} (Featurizer.fit_apply)."""
        from sklearn.decomposition import PCA
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        attention = attention or {}
        X_apply, apply_rows, apply_image_rows = (None, None, None) if apply is None else apply
        frames, applied = {}, {}
        if self.text_columns_:
            f, a = _fit_featurize(self.featurizer_, rows, need, y, apply_rows, jobs, attention.get("text"))
            frames.update(f)
            applied.update(a or {})
        if self.image_columns_:
            f, a = _fit_featurize(
                self.image_featurizer_, image_rows, need, y, apply_image_rows, None, attention.get("image")
            )
            frames.update(f)
            applied.update(a or {})
        # the training median fills a feature's gaps; a feature no training row has (no year in any cell) stays
        # out of it and is filled with 0, without pandas' warning on an all-missing median
        self.medians_ = {c: f.loc[:, f.notna().any()].median() for c, f in frames.items()}
        self.pca_ = {}
        for col in self.columns_ if self.n_pca else ():
            E = (rows if col in self.text_columns_ else image_rows).embeddings[col]
            pca = PCA(n_components=min(self.n_pca, *E.shape), random_state=self.random_state)
            self.pca_[col] = make_pipeline(StandardScaler(), pca).fit(E)
        out = self._assemble(X, rows, frames, image_rows)
        self.feature_names_out_ = np.array(out.columns, dtype=object)
        if apply is None:
            return out, None
        return out, self._assemble(X_apply, apply_rows, applied, apply_image_rows)

    def transform(
        self,
        X: pd.DataFrame,
        embeddings: Mapping[str, Any] | None = None,
        layer_states: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """Features of new rows from the parts fitted on all training rows (``embeddings``, ``layer_states``: as in
        ``fit_transform``)."""
        if not hasattr(self, "featurizer_"):
            raise RuntimeError("LightTAR is not fitted; call fit or fit_transform first")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        self._check_frame(X)
        rows, need = self._rows(X, embeddings, layer_states)
        image_rows = self._image_rows(X, embeddings, layer_states)
        frames = {}
        if self.text_columns_:
            frames.update(_featurize(self.featurizer_, rows, need, len(X)))
        if self.image_columns_:
            frames.update(_featurize(self.image_featurizer_, image_rows, need, len(X)))
        return self._assemble(X, rows, frames, image_rows)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return self.feature_names_out_

    def diagnostics(self) -> dict:
        """What the fit chose: the lexical ridge's alpha, the attention's out-of-fold metric, the PLS directions kept
        per column, and how the parts ran; the image columns' under "image"."""
        d = self.featurizer_.diagnostics() if self.parts_ and self.text_columns_ else {"parallel": bool(self.parallel)}
        if self.image_columns_ and self.image_parts_:
            d["image"] = self.image_featurizer_.diagnostics()
        return d

    # ------------------------------------------------------------------ helpers
    def _find_columns(self, X: pd.DataFrame) -> tuple[list, list]:
        """(text columns, image columns)."""
        if self.columns is None or (isinstance(self.columns, str) and self.columns == "auto"):
            image = detect_image_columns(X)
            return [c for c in detect_text_columns(X.drop(columns=image)) if c not in image], image
        if isinstance(self.columns, str):
            raise ValueError(f'columns must be "auto" or a list of columns, not {self.columns!r}')
        columns = list(self.columns)
        missing = [c for c in columns if c not in X.columns]
        if missing:
            raise KeyError(f"columns not in X: {missing}")
        image = detect_image_columns(X[columns])
        return [c for c in columns if c not in image], image

    def _check_frame(self, X: pd.DataFrame) -> None:
        missing = [c for c in self.columns_ if c not in X.columns]
        if missing:
            raise KeyError(f"columns not in X: {missing}")

    def _is_classification(self, y) -> bool:
        if self.task in ("classification", "regression"):
            return self.task == "classification"
        if self.task != "auto":
            raise ValueError("task must be 'auto', 'classification' or 'regression'")
        return not pd.api.types.is_float_dtype(pd.Series(np.asarray(y)))

    def _rows(self, X: pd.DataFrame, embeddings: Mapping | None, layer_states: Mapping | None):
        """(the rows' text cells with the given layers, whether anything reads embeddings): the featurizer's encoder
        pass adds the missing layers. Given layers are checked here, before any work."""
        from . import _encoder as enc
        from ._featurizer import Rows, needs_embeddings

        rows = Rows(self.text_columns_, {col: enc.cell_texts(X, col) for col in self.text_columns_})
        self._given(rows, X, embeddings, layer_states, self.featurizer_)
        return rows, bool(self.n_pca) or needs_embeddings(self.parts_)

    def _image_rows(self, X: pd.DataFrame, embeddings: Mapping | None, layer_states: Mapping | None):
        """The image columns' rows: their image keys, distinct images and given layers (the CLS token of the image
        encoder's last and middle layers); the image featurizer's encoder pass adds the missing ones."""
        from ._featurizer import Rows

        rows = Rows(self.image_columns_, {})
        if self.image_columns_:
            from . import _image as img

            for col in self.image_columns_:
                values = X[col].tolist()
                rows.images[col] = img.unique_images(values, self.image_folder, str(col))
                rows.texts[col] = [str(v) for v in values]
            self._given(rows, X, embeddings, layer_states, self.image_featurizer_)
        return rows

    def _given(self, rows, X: pd.DataFrame, embeddings: Mapping | None, layer_states: Mapping | None, featurizer):
        """The layers given for each column, into rows.embeddings (the last layer) and rows.middle: from `embeddings`,
        from `layer_states` or from the encoder's precomputed vectors (its fallback encodes the cells without one)."""
        for col in rows.columns:
            last = None if embeddings is None else embeddings.get(col)
            states = None if layer_states is None else layer_states.get(col)
            middle = None
            if last is not None and states is not None:
                raise ValueError(f"column {col!r}: pass its embeddings or its layer_states, not both")
            if states is not None:
                states = np.asarray(states, dtype=np.float32)
                if states.ndim == 3 and states.shape[1] in (1, 2):
                    last, middle = states[:, 0], (states[:, 1] if states.shape[1] == 2 else None)
                elif states.ndim == 2:
                    last = states
                else:
                    raise ValueError(
                        f"layer_states[{col!r}] is (rows, 2, width) [last layer, middle layer] or (rows, width), "
                        f"not {states.shape}"
                    )
            elif last is None and self.encoder is not None:
                last, middle, miss = self.encoder.lookup(X[col].tolist(), col)
                if len(miss) == len(X):  # no cell has a vector (with the fallback): the encoder pass does the column
                    continue
                if len(miss):
                    last[miss], filled = featurizer.encode_cells(rows, col, miss, middle is not None)
                    if middle is not None:
                        middle[miss] = filled
            if last is not None:
                last = np.asarray(last, dtype=np.float32)
                if len(last) != len(X):
                    raise ValueError(f"{len(last)} embeddings for {len(X)} rows of {col!r}")
                rows.embeddings[col] = last
            if middle is not None:
                rows.middle[col] = middle

    def _assemble(self, X: pd.DataFrame, rows, frames: dict, image_rows=None) -> pd.DataFrame:
        parts = [X.drop(columns=self.columns_)]
        for col in self.columns_:
            if col in self.pca_:
                emb = (rows if col in self.text_columns_ else image_rows).embeddings[col]
                pca = self.pca_[col].transform(emb)
                names = [f"{col}__pca_{i}" for i in range(pca.shape[1])]
                parts.append(pd.DataFrame(pca, index=X.index, columns=names))
            f = frames[col]
            if f.shape[1]:
                f = f.fillna(self.medians_[col]).fillna(0.0)
            parts.append(pd.DataFrame(f.to_numpy(), index=X.index, columns=[_output_name(col, c) for c in f.columns]))
        return pd.concat(parts, axis=1)
