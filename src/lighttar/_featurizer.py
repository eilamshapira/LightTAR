"""Fits the chosen parts on the training rows' text columns, or on their image columns, (out-of-fold features) and
applies them to new rows. Text and image columns are fitted by two separate Featurizers: an image column gets the parts
that read the encoder (neighbors, attention, pls), from the frozen image encoder's states, and nothing of the text
columns."""

from __future__ import annotations

import contextlib
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from . import _encoder as enc
from ._layers import ATTENTION_DEPTH, PLS_DEPTH, n_layers, resolve_layer
from ._parallel import Background, sharing, side_stream, start_forked
from ._parts.attention import Attention, AttnSpec
from ._parts.lexical import ANALYZERS, Lexical, _Tfidf, fit_analyzer, row_documents
from ._parts.neighbors import Neighbors
from ._parts.numeracy import NAMES as NUMERACY_NAMES
from ._parts.numeracy import Numeracy
from ._parts.pls import PLS, BaseResidual
from ._targets import SEED, Task, folds, label_ids, targets, top_classes

PARTS = ("lexical", "neighbors", "numeracy", "attention", "pls")  # every part, in feature order
IMAGE_PARTS = ("neighbors", "attention", "pls")  # the parts an image column gets (lexical and numeracy read text)
PLS_BASE_PCA = 30  # the adaptive PLS judges its directions on top of the other parts and this PCA of each embedding
ALL = "__all__"


@dataclass
class Rows:
    """Text cells of a set of rows, per text column, the frozen sentence embeddings of the columns that have them
    ({column: (n rows, width)}: given by the caller, or added by the encoder pass) and the middle layer the adaptive
    PLS reads (`middle`, the same way; its mean pool). Image columns: `texts` holds the image keys, `images`
    {column: (distinct images, row -> image id)}, and `embeddings` and `middle` the CLS token of the image encoder's
    last and middle layers. `tokens`: the attention layer's token states, {column: (flat token states, offsets,
    row -> cell id)}, when they come with the rows (several fits of the same rows share one encoder pass)."""

    columns: list[str]
    texts: dict
    embeddings: dict = field(default_factory=dict)
    images: dict = field(default_factory=dict)
    middle: dict = field(default_factory=dict)
    tokens: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.texts[self.columns[0]]) if self.columns else 0

    def take(self, idx) -> Rows:
        """Some of these rows (positions), with their cells, layers and token states (the states of the distinct cells
        are shared; only the row -> cell ids are taken)."""
        idx = np.asarray(idx, dtype=np.int64)
        return Rows(
            self.columns,
            {c: [v[i] for i in idx] for c, v in self.texts.items()},
            {c: e[idx] for c, e in self.embeddings.items()},
            {c: (items, uid[idx]) for c, (items, uid) in self.images.items()},
            {c: m[idx] for c, m in self.middle.items()},
            {c: (flat, off, uid[idx]) for c, (flat, off, uid) in self.tokens.items()},
        )


@dataclass
class Context:
    y: np.ndarray
    task: Task
    folds: list
    top: np.ndarray | None
    device: torch.device
    seed: int
    classes: list = field(default_factory=list)


def _fit_numeracy(rows: Rows, apply_rows: Rows | None = None) -> tuple:
    """The fitted numeracy part and its columns of the rows, and with apply_rows its columns of those rows."""
    num = Numeracy()
    out = num, num.fit_transform(rows)
    return out if apply_rows is None else (*out, num.transform(apply_rows))


def needs_embeddings(parts: Sequence[str]) -> bool:
    return "neighbors" in parts or "pls" in parts


def _unit_rows(rows: Rows) -> Rows:
    """The neighbour part's view of image rows: each CLS embedding L2-normalised (the part reads cosine similarity)."""
    return Rows(rows.columns, rows.texts, {c: enc.l2_normalised(e) for c, e in rows.embeddings.items()})


def _pls_states(rows: Rows) -> dict:
    """The adaptive PLS's inputs: the frozen embeddings (the last layer) and the middle layer."""
    return {col: {"last": rows.embeddings[col], "middle": rows.middle[col]} for col in rows.columns}


class Featurizer:
    def __init__(
        self,
        columns: Sequence[str],
        parts: Sequence[str],
        is_cls: bool = True,
        model_name: str = enc.MODEL_NAME,
        device=None,
        seed: int = SEED,
        attention_layer: int | float = ATTENTION_DEPTH,
        neighbors_k="cbrt",
        parallel: bool = True,
        image: bool = False,
    ):
        self.columns = sorted(columns)
        self.image = bool(image)  # image columns: only IMAGE_PARTS, read from the image encoder's states
        self.parts = tuple(p for p in (IMAGE_PARTS if self.image else PARTS) if p in parts)
        self.is_cls, self.model_name, self.seed, self.attention_spec = is_cls, model_name, seed, AttnSpec()
        self.attention_layer, self.neighbors_k = attention_layer, neighbors_k
        self.layers: tuple | None = None  # (attention layer, middle layer, last layer), once the encoder is asked
        self.device = enc.default_device(device)
        self.parallel = bool(parallel)
        self.how: dict = {}  # how the parts ran ("forked" / "fallback" / "thread"), for the diagnostics

    def fit_transform(self, rows: Rows, y, need_embeddings: bool = True) -> dict:
        """Out-of-fold features of the training rows: {owner text column: DataFrame}. need_embeddings: the encoder
        pass also adds the sentence embeddings of the columns without them (see encode)."""
        return self.fit_apply(rows, y, need_embeddings)[0]

    def start_jobs(self, rows: Rows, apply_rows: Rows | None = None, share: int = 1) -> dict | None:
        """The forked text-only jobs of a parallel fit_apply on these rows (and apply_rows), started now from the
        calling thread: for a caller that runs several fits in threads, so that every fork happens before them. share:
        the number of fits whose jobs run at the same time (their worker processes divide the CPUs). None when the fit
        has no such job."""
        cpu_parts = [n for n in ("lexical", "numeracy") if n in self.parts]
        if not (self.parallel and cpu_parts):
            return None
        return self._forked_jobs(rows, apply_rows, cpu_parts, share)

    def _forked_jobs(self, rows: Rows, apply_rows: Rows | None, cpu_parts: list, share: int = 1) -> dict:
        """The text-only jobs, each in its own forked process, all at the same time (pure-Python work: the interpreter
        lock); started from the calling thread before the run's threads. {name: wait}. With apply_rows a job also gives
        its columns of those rows."""

        def docs(r):  # built in each child
            return None if r is None else row_documents(r.texts, r.columns)

        jobs = {}
        if "lexical" in cpu_parts:
            for kw in ANALYZERS:
                fit = sharing(lambda kw=kw: fit_analyzer(docs(rows), kw, docs(apply_rows)), share)
                jobs[kw["analyzer"]] = start_forked(fit, f"TF-IDF {kw['analyzer']}")
        if "numeracy" in cpu_parts:
            jobs["numeracy"] = start_forked(sharing(lambda: _fit_numeracy(rows, apply_rows), share), "numeracy")
        return jobs

    def fit_apply(
        self,
        rows: Rows,
        y,
        need_embeddings: bool = True,
        apply_rows: Rows | None = None,
        jobs: dict | None = None,
        attention=None,
    ) -> tuple[dict, dict | None]:
        """fit_transform, and with apply_rows the features of those rows from the fitted parts, as transform gives them:
        (frames of the training rows, frames of apply_rows or None). jobs: start_jobs's jobs for the same rows, started
        earlier by the caller. attention: fits the attention in place of this featurizer (GatedLightTAR trains the
        attention of several fits together), attention(columns, layer, ctx, spec) -> (the fitted Attention, its
        out-of-fold blocks, its blocks of apply_rows or None)."""
        y_ids, classes = label_ids(y, self.is_cls)
        task = Task(self.is_cls, len(classes) if self.is_cls else 1)
        ctx = Context(
            y_ids, task, folds(y_ids, task, self.seed), top_classes(y_ids, task), self.device, self.seed, classes
        )
        self.task, self.classes = task, classes
        pls = "pls" in self.parts
        blocks: dict = {}
        self.fitted: dict = {}
        self.how = {}
        cpu_parts = [n for n in ("lexical", "numeracy") if n in self.parts]
        par = self.parallel and bool(cpu_parts)
        applied: dict = {}  # {part: its blocks of apply_rows}, those computed with the fit

        def cpu_fit():  # the lexical and numeracy parts, one after the other (the sequential run)
            out, fitted = {}, {}
            if "lexical" in cpu_parts:
                fitted["lexical"] = Lexical()
                out.update(fitted["lexical"].fit_transform(rows, ctx))
            if "numeracy" in cpu_parts:
                fitted["numeracy"] = Numeracy()
                out.update(fitted["numeracy"].fit_transform(rows))
            return out, fitted

        def cpu_job(jobs: dict):  # a thread of this process: the forked jobs' results, then the lexical ridge
            waiting = {name: Background(wait) for name, wait in jobs.items()}  # received side by side
            done = {name: job.result() for name, job in waiting.items()}
            out, fitted, app = {}, {}, {}
            if "numeracy" in done:
                res = done["numeracy"][0]
                fitted["numeracy"] = res[0]
                out.update(res[1])
                if apply_rows is not None:
                    app["numeracy"] = res[2]
            if "lexical" in cpu_parts:
                fits = [done[kw["analyzer"]][0] for kw in ANALYZERS]
                tf = _Tfidf()
                X = tf.assemble([f[:2] for f in fits], len(ctx.y))
                fitted["lexical"] = Lexical()
                encoded.wait()  # the ridge's kernel matrices and the encoder pass are not on the device at once
                with side_stream(ctx.device):  # its kernels do not queue behind (or block) the attention's
                    out.update(fitted["lexical"].fit_transform(rows, ctx, tfidf=(tf, X)))
                if apply_rows is not None:
                    applied_X = tf.assemble([(f[0], f[2]) for f in fits], apply_rows.n)
                    app["lexical"] = fitted["lexical"].transform(apply_rows, X=applied_X)
            how = "forked" if all(h == "forked" for _, h in done.values()) else "fallback"
            return out, fitted, how, app

        encoded = threading.Event()
        child = None
        if par:
            if jobs is None:
                jobs = self._forked_jobs(rows, apply_rows, cpu_parts)
            child = Background(lambda: cpu_job(jobs))
        try:
            tok = self.encode(rows, need_embeddings)  # while the children count n-grams
        finally:
            encoded.set()
        cpu_lock, cpu_state = threading.Lock(), {}

        def cpu_done() -> dict:
            """The lexical and numeracy blocks of the parallel run, waited for once (from the PLS thread or here)."""
            with cpu_lock:
                if child is not None and "out" not in cpu_state:
                    out, fitted, how, app = child.result()
                    cpu_state.update(out=out, fitted=fitted, applied=app)
                    self.how["lexical_numeracy"] = how
            return cpu_state

        # in the parallel run the attention trains on the main thread and the rest runs beside it, in a thread
        beside = self.parallel and tok is not None

        def neighbours() -> dict:
            if "neighbors" not in self.parts:
                return {}
            self.fitted["neighbors"] = Neighbors(self.neighbors_k)
            with side_stream(ctx.device) if beside else contextlib.nullcontext():
                return self.fitted["neighbors"].fit_transform(_unit_rows(rows) if self.image else rows, ctx)

        if not beside:
            blocks.update(neighbours())
        if not par and cpu_parts:
            out, fitted = cpu_fit()
            blocks.update(out)
            self.fitted.update(fitted)
        part = PLS() if pls else None
        Y = targets(ctx.y, task, self.seed) if pls else None
        before = dict(blocks)  # the blocks so far; nothing else writes to `blocks` until the side work is joined

        def side_work() -> tuple:
            """The neighbours (when beside the attention), then everything of the PLS that needs no attention
            columns: its layer inputs, moment sums and first-stage fits, and the other parts' columns factored."""
            nb = neighbours() if beside else {}
            if not pls:
                return nb, None
            part.prepare(_pls_states(rows), self.columns, ctx)
            base = {**before, **nb, **cpu_done().get("out", {})}
            return nb, BaseResidual(self._pls_base(rows, base), Y, ctx.folds)

        job = None
        if beside:
            job = Background(side_work)  # while the attention trains
            if pls:
                self.how["pls_prepare"] = "thread"
        att_out = {}
        if tok is not None:
            if attention is None:
                att = Attention(self.attention_spec)
                att_out = att.fit_transform(tok, self.columns, self.layers[0], ctx)
            else:
                att, att_out, att_applied = attention(self.columns, self.layers[0], ctx, self.attention_spec)
                if att_applied is not None:
                    applied["attention"] = att_applied
            self.fitted["attention"] = att
        nb, resid = job.result() if job is not None else side_work()
        blocks.update(nb)
        if pls and "attn:" + ALL in att_out:
            resid = resid.extend(np.asarray(att_out["attn:" + ALL], dtype=np.float64))
        st = cpu_done()
        blocks.update(st.get("out", {}))
        self.fitted.update(st.get("fitted", {}))
        applied.update(st.get("applied", {}))
        blocks.update(att_out)
        if pls:
            blocks.update(part.finish(ctx, Y, resid))
            self.fitted["pls"] = part
        self.layout = self._layout(blocks)
        frames = self._frames(blocks)
        if apply_rows is None:
            return frames, None
        return frames, self._transform(apply_rows, need_embeddings, applied)

    def transform(self, rows: Rows, need_embeddings: bool = True) -> dict:
        """Features of new rows from the fits on all training rows. need_embeddings: as in fit_transform."""
        return self._transform(rows, need_embeddings, {})

    def _transform(self, rows: Rows, need_embeddings: bool, given: dict) -> dict:
        """transform; given: {part: its blocks of these rows}, computed already (by the fit's forked jobs or with the
        attention's fit), so those parts are not run again."""
        blocks: dict = {}
        for part_blocks in given.values():
            blocks.update(part_blocks)
        cpu_parts = [n for n in ("lexical", "numeracy") if n in self.fitted and n not in given]
        children = {}  # the text-only parts, each in its own forked process while the GPU parts run
        if self.parallel and cpu_parts and ("attention" in self.fitted or "pls" in self.fitted):
            for name in cpu_parts:  # forked here, before the encoder pass; their results received in threads
                children[name] = Background(start_forked(lambda name=name: self.fitted[name].transform(rows), name))
        tok = self.encode(rows, need_embeddings)
        for name in ("lexical", "neighbors", "numeracy"):
            if name in self.fitted and name not in children and name not in given:
                blocks.update(self.fitted[name].transform(_unit_rows(rows) if self.image else rows))
        if "attention" in self.fitted and "attention" not in given:
            blocks.update(self.fitted["attention"].transform(tok, self.device))
        if "pls" in self.fitted:
            blocks.update(self.fitted["pls"].transform(_pls_states(rows)))
        if children:
            done = [job.result() for job in children.values()]
            for out, _ in done:
                blocks.update(out)
            self.how["transform_lexical_numeracy"] = "forked" if all(h == "forked" for _, h in done) else "fallback"
        return self._frames(blocks)

    def resolved_layers(self) -> tuple[int | None, int, int]:
        """(the attention's layer, or None without the attention; the adaptive PLS's middle layer; the last layer) of
        this encoder, from its number of layers (read from its config once)."""
        if self.layers is None:
            n = n_layers(self.model_name)
            att = resolve_layer(self.attention_layer, n) if "attention" in self.parts else None
            self.layers = (att, resolve_layer(PLS_DEPTH, n), n)
        return self.layers

    def encode_cells(self, rows: Rows, col: str, idx: np.ndarray, middle: bool) -> tuple[np.ndarray, np.ndarray | None]:
        """The last layer (the embedding) and, with `middle`, the middle layer of some of a column's rows (`idx`), from
        the encoder: the cells a PrecomputedEncoder has no vector for."""
        _, mid, last = self.resolved_layers()
        layers = ((mid,) if middle else ()) + (last,)
        if self.image:
            from . import _image as img

            items, uid = rows.images[col]
            ids, inv = np.unique(uid[idx], return_inverse=True)
            cls, _ = img.image_states([items[i] for i in ids], self.model_name, self.device, layers)
            return cls[last][inv], (cls[mid][inv] if middle else None)
        uniq, inv = enc.unique_texts([rows.texts[col][i] for i in idx])
        out = enc.encode([enc.passage(col, u) for u in uniq], self.model_name, self.device, pool_layers=layers)
        return enc.l2_normalised(out.pooled[last])[inv], (out.pooled[mid][inv] if middle else None)

    def encode(self, rows: Rows, need_embeddings: bool = True) -> dict | None:
        """The encoder's outputs, one pass per column: the attention's token states, and the layers the rows lack:
        the adaptive PLS's middle layer (its mean pool) into rows.middle and, with need_embeddings, the sentence
        embedding (the last layer's mean pool, L2-normalised) into rows.embeddings. Returns {col: (flat token states,
        offsets, row -> cell id)}, or None without the attention. The encoder is not loaded when the rows have every
        layer and, with the attention, its token states. Image columns: the image encoder's pass (encode_images)."""
        att = "attention" in self.parts
        missing = {c for c in rows.columns if c not in rows.embeddings} if need_embeddings else set()
        middle = {c for c in rows.columns if c not in rows.middle} if "pls" in self.parts else set()
        tokens = {c for c in rows.columns if c not in rows.tokens} if att else set()  # token states not given
        tok = {c: rows.tokens[c] for c in rows.columns if c in rows.tokens} if att else None
        if att:
            self.resolved_layers()
        if not (tokens or missing or middle):
            return tok
        if self.image:
            return self.encode_images(rows, missing, middle, tokens, tok)
        att_layer, mid, last = self.resolved_layers()
        for col in rows.columns:
            pools = ((mid,) if col in middle else ()) + ((last,) if col in missing else ())
            if not (col in tokens or pools):
                continue
            uniq, uid = enc.unique_texts(rows.texts[col])
            out = enc.encode(
                [enc.passage(col, u) for u in uniq],
                self.model_name,
                self.device,
                token_layer=att_layer if col in tokens else None,
                max_tokens=self.attention_spec.max_tokens,
                pool_layers=pools,
            )
            if col in tokens:
                tok[col] = (*out.tokens, uid)
            if col in middle:
                rows.middle[col] = out.pooled[mid][uid]
            if col in missing:
                rows.embeddings[col] = enc.l2_normalised(out.pooled[last])[uid]
        return tok

    def encode_images(self, rows: Rows, missing: set, middle: set, tokens: set, tok: dict | None) -> dict | None:
        """encode for image columns: one image-encoder pass per column over its distinct images, for the CLS token of
        the middle layer (`middle` columns) and of the last layer (`missing` columns' embeddings) and the token states
        of the attention's layer (`tokens` columns, into tok)."""
        from . import _image as img

        att_layer, mid, last = self.resolved_layers()
        for col in rows.columns:
            cls_layers = ((mid,) if col in middle else ()) + ((last,) if col in missing else ())
            if not (col in tokens or cls_layers):
                continue
            items, uid = rows.images[col]
            want = att_layer if col in tokens else None
            cls, states = img.image_states(items, self.model_name, self.device, cls_layers, want)
            if col in tokens:
                tok[col] = (*states, uid)
            if col in middle:
                rows.middle[col] = cls[mid][uid]
            if col in missing:
                rows.embeddings[col] = cls[last][uid]
        return tok

    def _pls_base(self, rows: Rows, blocks: dict) -> np.ndarray:
        """The adaptive PLS's base: the other parts' columns of the training rows, in the feature order: per text
        column its blocks (lexical, neighbours, numeracy) then the PCA of its frozen embedding, and the attention's
        columns last (added by BaseResidual.extend when they come later)."""
        from sklearn.decomposition import PCA
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        layout = self._layout(blocks)
        parts = []
        for col in self.columns:
            own = [b for b in layout[col] if not b.startswith("attn:")]
            if own:
                parts.append(np.hstack([np.asarray(blocks[b], dtype=np.float64) for b in own]))
            E = rows.embeddings[col]
            parts.append(
                make_pipeline(
                    StandardScaler(), PCA(n_components=min(PLS_BASE_PCA, *E.shape), random_state=0)
                ).fit_transform(E)
            )
        return np.nan_to_num(np.hstack(parts))  # the attention's columns: BaseResidual.extend, in both run modes

    def diagnostics(self) -> dict:
        d = {}
        if "lexical" in self.fitted:
            d["lexical_alpha"] = self.fitted["lexical"].alpha
        if "attention" in self.fitted:
            d["attention_layer"] = self.fitted["attention"].layer
            d["attention_oof_metric"] = self.fitted["attention"].oof_metric
        if "pls" in self.fitted:
            d["pls_directions"] = dict(self.fitted["pls"].counts)
        d["parallel"] = self.parallel
        d.update({f"ran_{k}": v for k, v in self.how.items()})
        return d

    # ------------------------------------------------------------------ layout
    def _owner(self, block: str) -> str:
        """The frame a block goes to: its own column, or the first column for the joint blocks and the PLS blocks (every
        PLS column after the first column's other blocks)."""
        view = block.split(":", 1)[1]
        return self.columns[0] if view == ALL or block.startswith("pls:") else view

    def _layout(self, blocks: dict) -> dict:
        """{owner column: [block, ...]}: the lexical / neighbour / numeracy blocks in sorted order, then the PLS and
        attention blocks (the PLS block of a column is its own; the others belong to the first column)."""
        later = ("pls:", "attn:")
        layout = {}
        for col in self.columns:
            mine = [b for b in blocks if self._owner(b) == col]
            layout[col] = sorted(b for b in mine if not b.startswith(later)) + [
                b for p in later for b in mine if b.startswith(p)
            ]
        return layout

    def _frames(self, blocks: dict) -> dict:
        frames = {}
        for col, names in self.layout.items():
            cols, arrs = [], []
            for b in names:
                a = np.asarray(blocks[b], dtype=np.float64)
                arrs.append(a)
                cols += [f"{b}#{NUMERACY_NAMES[j] if b.startswith('num:') else j}" for j in range(a.shape[1])]
            n = len(next(iter(blocks.values())))
            frames[col] = pd.DataFrame(np.hstack(arrs) if arrs else np.zeros((n, 0)), columns=cols)
        return frames
