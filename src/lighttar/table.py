"""LightTAR: a scikit-learn transformer that replaces the text and image columns of a DataFrame with numeric
features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from ._columns import detect_image_columns, detect_text_columns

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
    columns : list of str or None, default None
        The text and image columns. None finds them when fitting: the image columns with ``detect_image_columns``,
        the text columns with ``detect_text_columns`` among the others. A listed column is an image column when
        ``detect_image_columns`` finds it, else a text column.
    lexical, neighbors, numeracy, attention, pls : bool, default True
        The feature groups (see the README). Image columns get neighbors, attention and pls.
    n_pca : int, default 30
        PCA components of each column's frozen embedding (0: none).
    task : {"auto", "classification", "regression"}, default "auto"
        "auto": float targets are regression, any other target is classification.
    attention_layer : int, default 8
        The encoder layer the attention reads, in the text and in the image encoder (at least 6 when ``pls`` is on).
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
    """

    def __init__(
        self,
        columns: Sequence[str] | None = None,
        lexical: bool = True,
        neighbors: bool = True,
        numeracy: bool = True,
        attention: bool = True,
        pls: bool = True,
        n_pca: int = 30,
        task: str = "auto",
        attention_layer: int = 8,
        neighbors_k: Any = "cbrt",
        model_name: str = MODEL_NAME,
        device: str | None = None,
        random_state: int = SEED,
        parallel: bool = True,
        image_model_name: str = IMAGE_MODEL_NAME,
        image_folder: str | None = None,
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

    def fit(self, X: pd.DataFrame, y, embeddings: Mapping[str, Any] | None = None) -> LightTAR:
        self.fit_transform(X, y, embeddings=embeddings)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None, embeddings: Mapping[str, Any] | None = None) -> pd.DataFrame:
        """Fit on the training rows and return their out-of-fold features. ``embeddings``: optional precomputed frozen
        embeddings, ``{column: (n_rows, width) array}``, one row per row of X: for a text column its sentence embedding
        (L2-normalised), for an image column the CLS token of the image encoder's last layer (before its final layer
        norm)."""
        from sklearn.decomposition import PCA
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        from ._featurizer import Featurizer

        if y is None:
            raise ValueError("LightTAR needs the training labels")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        text_columns, image_columns = self._find_columns(X)
        if not text_columns and not image_columns:
            raise ValueError("no text or image columns: none were found in X; pass columns=[...]")
        self.text_columns_ = sorted(text_columns, key=str)
        self.image_columns_ = sorted(image_columns, key=str)
        self.columns_ = self.text_columns_ + self.image_columns_
        self._check_frame(X)
        self.is_classification_ = self._is_classification(y)
        self.parts_ = tuple(p for p in _PARTS if getattr(self, p))
        self.image_parts_ = tuple(p for p in self.parts_ if p in _IMAGE_PARTS)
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
        rows, need = self._rows(X, embeddings)
        image_rows = self._image_rows(X, embeddings)
        frames = {}
        if self.text_columns_:
            frames.update(_featurize(self.featurizer_, rows, need, len(X), y))
        if self.image_columns_:
            frames.update(_featurize(self.image_featurizer_, image_rows, need, len(X), y))
        self.medians_ = {c: f.median() for c, f in frames.items()}
        self.pca_ = {}
        for col in self.columns_ if self.n_pca else ():
            E = (rows if col in self.text_columns_ else image_rows).embeddings[col]
            pca = PCA(n_components=min(self.n_pca, *E.shape), random_state=self.random_state)
            self.pca_[col] = make_pipeline(StandardScaler(), pca).fit(E)
        out = self._assemble(X, rows, frames, image_rows)
        self.feature_names_out_ = np.array(out.columns, dtype=object)
        return out

    def transform(self, X: pd.DataFrame, embeddings: Mapping[str, Any] | None = None) -> pd.DataFrame:
        """Features of new rows from the parts fitted on all training rows."""
        if not hasattr(self, "featurizer_"):
            raise RuntimeError("LightTAR is not fitted; call fit or fit_transform first")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        self._check_frame(X)
        rows, need = self._rows(X, embeddings)
        image_rows = self._image_rows(X, embeddings)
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
        if self.columns is None:
            image = detect_image_columns(X)
            return [c for c in detect_text_columns(X.drop(columns=image)) if c not in image], image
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

    def _rows(self, X: pd.DataFrame, embeddings: Mapping[str, Any] | None):
        """(the rows' text cells with the given sentence embeddings, whether anything reads embeddings): the
        featurizer's encoder pass adds the missing ones. Given embeddings are checked here, before any work."""
        from . import _encoder as enc
        from ._featurizer import Rows, needs_embeddings

        rows = Rows(self.text_columns_, {col: enc.cell_texts(X, col) for col in self.text_columns_})
        self._given(rows, X, embeddings)
        return rows, bool(self.n_pca) or needs_embeddings(self.parts_)

    def _image_rows(self, X: pd.DataFrame, embeddings: Mapping[str, Any] | None):
        """The image columns' rows: their image keys, distinct images and given embeddings (the CLS token of the
        image encoder's last layer); the image featurizer's encoder pass adds the missing ones."""
        from ._featurizer import Rows

        rows = Rows(self.image_columns_, {})
        if self.image_columns_:
            from . import _image as img

            for col in self.image_columns_:
                values = X[col].tolist()
                rows.images[col] = img.unique_images(values, self.image_folder, str(col))
                rows.texts[col] = [str(v) for v in values]
            self._given(rows, X, embeddings)
        return rows

    @staticmethod
    def _given(rows, X: pd.DataFrame, embeddings: Mapping[str, Any] | None) -> None:
        for col in rows.columns:
            if embeddings is not None and col in embeddings:
                e = np.asarray(embeddings[col], dtype=np.float32)
                if len(e) != len(X):
                    raise ValueError(f"{len(e)} embeddings for {len(X)} rows of {col!r}")
                rows.embeddings[col] = e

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
