"""Lexical part: TF-IDF of all text columns of a row ("col: val | col: val"), word 1-2-grams and char_wb 3-5-grams,
then a cross-fitted exact Ridge on the part targets."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .._parallel import PROCESS_MIN_CHARS, process_map, text_workers
from .._ridge import cross_fit_sparse
from .._targets import class_columns

ALPHAS = (0.3, 1.0, 3.0, 10.0)
MAX_FEATURES = 50_000
CHAR_MAX_CHARS = 2000


def row_documents(texts: dict, columns: list[str]) -> list[str]:
    return [" | ".join(f"{col}: {texts[col][i]}" for col in columns) for i in range(len(texts[columns[0]]))]


ANALYZERS = (dict(analyzer="word", ngram_range=(1, 2)), dict(analyzer="char_wb", ngram_range=(3, 5)))


def _prepare(docs: list[str], analyzer: str) -> list[str]:
    return [t[:CHAR_MAX_CHARS] for t in docs] if analyzer == "char_wb" else list(docs)


class ChunkedTfidfVectorizer(TfidfVectorizer):
    """sklearn's TfidfVectorizer with the n-gram counting (its pure-Python part) done in chunks of documents in worker
    processes for large texts (_parallel.process_map). Only the counting is replaced; sklearn's own code then sorts the
    vocabulary, applies min_df / max_features and the TF-IDF weighting. The counts per (document, term) do not depend
    on how the documents are split, and with max_features set sklearn sorts the vocabulary alphabetically before
    limiting it, so the result is identical to TfidfVectorizer's."""

    _CHUNK = 1000
    _LONG_DOC_CHARS = 2000  # word n-grams are chunked too when documents average this many characters

    def _count_vocab(self, raw_documents, fixed_vocab):
        docs = raw_documents if isinstance(raw_documents, list) else list(raw_documents)
        n_chars = sum(len(d) for d in docs if isinstance(d, str))
        long_docs = n_chars >= self._LONG_DOC_CHARS * max(len(docs), 1)
        if (
            len(docs) <= self._CHUNK
            or n_chars < PROCESS_MIN_CHARS
            or not (str(self.analyzer).startswith("char") or long_docs)
            or (not fixed_vocab and self.max_features is None)
        ):  # word n-grams on short texts: merging costs more
            return super()._count_vocab(docs, fixed_vocab)
        params = CountVectorizer(
            **{k: v for k, v in self.get_params().items() if k in CountVectorizer().get_params()}
        ).get_params()
        size = max(self._CHUNK, -(-len(docs) // text_workers()))  # one chunk per worker (at least _CHUNK documents)
        chunks = [docs[i : i + size] for i in range(0, len(docs), size)]
        vocab = self.vocabulary_ if fixed_vocab else None
        parts = process_map(_count_chunk, [(params, ch, vocab) for ch in chunks], n_chars)
        if fixed_vocab:
            X = vstack([p[1] for p in parts], format="csr")
            X.sort_indices()
            return vocab, X
        terms = sorted(set().union(*(p[0].keys() for p in parts if p[0])))
        if not terms:
            raise ValueError("empty vocabulary; perhaps the documents only contain stop words")
        index = {t: i for i, t in enumerate(terms)}
        mats = []
        for local, X in parts:  # each chunk's columns renumbered to the global (alphabetical) vocabulary
            remap = np.empty(len(local), dtype=np.int64)
            for t, j in local.items():
                remap[j] = index[t]
            mats.append(
                csr_matrix(
                    (X.data, remap[X.indices] if local else X.indices, X.indptr),
                    shape=(X.shape[0], len(terms)),
                    dtype=X.dtype,
                )
            )
        X = vstack(mats, format="csr")
        X.sort_indices()
        return index, X


def _count_chunk(args):
    """One chunk's (local vocabulary, counts) as CountVectorizer._count_vocab gives them; a fixed vocabulary keeps the
    global indices. A chunk without any term gives ({}, an empty matrix). Module level for worker processes."""
    params, docs, vocab = args
    cv = CountVectorizer(**params)
    if vocab is not None:
        cv.vocabulary_ = vocab
        return vocab, cv._count_vocab(docs, True)[1]
    try:
        return cv._count_vocab(docs, False)
    except ValueError:
        return {}, csr_matrix((len(docs), 0), dtype=cv.dtype)


def fit_analyzer(docs: list[str], kw: dict, apply_docs: list[str] | None = None):
    """One analyzer's fitted vectorizer and the documents' TF-IDF matrix; (None, None) for an empty vocabulary. With
    apply_docs, also their matrix from the fitted vectorizer, third (None for an empty vocabulary)."""
    v = ChunkedTfidfVectorizer(sublinear_tf=True, min_df=2, dtype=np.float32, max_features=MAX_FEATURES, **kw)
    try:
        fitted = v, v.fit_transform(_prepare(docs, kw["analyzer"]))
    except ValueError:  # empty vocabulary
        fitted = None, None
    if apply_docs is None:
        return fitted
    return (*fitted, None if fitted[0] is None else fitted[0].transform(_prepare(apply_docs, kw["analyzer"])))


class _Tfidf:
    def fit_transform(self, docs: list[str]):
        return self.assemble([fit_analyzer(docs, kw) for kw in ANALYZERS], len(docs))

    def assemble(self, fits: list, n_rows: int):
        """The analyzers' matrices side by side, from their (vectorizer, matrix) pairs in ANALYZERS order (fitted here
        or, in the parallel run, each in its own process)."""
        self.vectorizers = [v for v, _ in fits if v is not None]
        mats = [X for v, X in fits if v is not None]
        return hstack(mats).tocsr() if mats else csr_matrix((n_rows, 0), dtype=np.float32)

    def transform(self, docs: list[str]):
        mats = [v.transform(_prepare(docs, v.analyzer)) for v in self.vectorizers]
        return hstack(mats).tocsr() if mats else csr_matrix((len(docs), 0), dtype=np.float32)


class Lexical:
    name = "lexical"
    block = "lex:__all__"

    def fit_transform(self, data, ctx, tfidf=None) -> dict:
        """tfidf: (fitted _Tfidf, the training rows' matrix) built elsewhere (the parallel run builds them in a forked
        process); the ridge is then solved here, on ctx.device."""
        if tfidf is None:
            self.tfidf = _Tfidf()
            X = self.tfidf.fit_transform(row_documents(data.texts, data.columns))
        else:
            self.tfidf, X = tfidf
        oof, self.model, self.alpha, self.metrics = cross_fit_sparse(
            X, ctx.y, ctx.task, ctx.folds, ALPHAS, ctx.device, ctx.seed
        )
        self.task, self.top = ctx.task, ctx.top
        return {self.block: class_columns(oof, ctx.task, ctx.top)}

    def transform(self, data, X=None) -> dict:
        """X: the rows' TF-IDF matrix, when it was built elsewhere (by the fit's forked job)."""
        if X is None:
            X = self.tfidf.transform(row_documents(data.texts, data.columns))
        return {self.block: class_columns(self.model.predict(X), self.task, self.top)}
