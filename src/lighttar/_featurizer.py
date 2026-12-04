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
from ._parallel import Background, side_stream, start_forked
from ._parts.attention import Attention, AttnSpec
from ._parts.lexical import ANALYZERS, Lexical, _Tfidf, fit_analyzer, row_documents
from ._parts.neighbors import Neighbors
from ._parts.numeracy import NAMES as NUMERACY_NAMES
from ._parts.numeracy import Numeracy
from ._parts.pls import PLS, BaseResidual
from ._targets import SEED, Task, folds, label_ids, targets, top_classes

PARTS = ("lexical", "neighbors", "numeracy", "attention", "pls")  # every part, in feature order
IMAGE_PARTS = ("neighbors", "attention", "pls")  # the parts an image column gets (lexical and numeracy read text)
PLS_LAYER = 6  # the adaptive PLS's second layer (its first is the sentence embedding, layer 12)
PLS_BASE_PCA = 30  # the adaptive PLS judges its directions on top of the other parts and this PCA of each embedding
ATTENTION_LAYER = 8  # the encoder layer the attention reads
ALL = "__all__"


@dataclass
class Rows:
    """Text cells of a set of rows, per text column, and the frozen sentence embeddings of the columns that have
    them ({column: (n rows, width)}: given by the caller, or added by the encoder pass). Image columns: `texts` holds
    the image keys, `images` {column: (distinct images, row -> image id)}, and `embeddings` the CLS token of the image
    encoder's last layer."""

    columns: list[str]
    texts: dict
    embeddings: dict = field(default_factory=dict)
    images: dict = field(default_factory=dict)


@dataclass
class Context:
    y: np.ndarray
    task: Task
    folds: list
    top: np.ndarray | None
    device: torch.device
    seed: int
    classes: list = field(default_factory=list)


def _fit_numeracy(rows: Rows) -> tuple:
    num = Numeracy()
    return num, num.fit_transform(rows)


def needs_embeddings(parts: Sequence[str]) -> bool:
    return "neighbors" in parts or "pls" in parts


def _unit_rows(rows: Rows) -> Rows:
    """The neighbour part's view of image rows: each CLS embedding L2-normalised (the part reads cosine similarity)."""
    return Rows(rows.columns, rows.texts, {c: enc.l2_normalised(e) for c, e in rows.embeddings.items()})


def _pls_states(rows: Rows, pooled: dict) -> dict:
    """The adaptive PLS's inputs: layer 12 = the frozen sentence embeddings, layer 6 = pooled in the encoder pass."""
    return {col: {12: rows.embeddings[col], PLS_LAYER: pooled[col][PLS_LAYER]} for col in rows.columns}


class Featurizer:
    def __init__(
        self,
        columns: Sequence[str],
        parts: Sequence[str],
        is_cls: bool = True,
        model_name: str = enc.MODEL_NAME,
        device=None,
        seed: int = SEED,
        attention_layer: int = ATTENTION_LAYER,
        neighbors_k="cbrt",
        parallel: bool = True,
        image: bool = False,
    ):
        self.columns = sorted(columns)
        self.image = bool(image)  # image columns: only IMAGE_PARTS, read from the image encoder's states
        self.parts = tuple(p for p in (IMAGE_PARTS if self.image else PARTS) if p in parts)
        self.is_cls, self.model_name, self.seed, self.attention_spec = is_cls, model_name, seed, AttnSpec()
        self.attention_layer, self.neighbors_k = int(attention_layer), neighbors_k
        self.device = enc.default_device(device)
        self.parallel = bool(parallel)
        self.how: dict = {}  # how the parts ran ("forked" / "fallback" / "thread"), for the diagnostics

    def fit_transform(self, rows: Rows, y, need_embeddings: bool = True) -> dict:
        """Out-of-fold features of the training rows: {owner text column: DataFrame}. need_embeddings: the encoder
        pass also adds the sentence embeddings of the columns without them (see encode)."""
        if "attention" in self.parts and "pls" in self.parts and self.attention_layer < PLS_LAYER:
            raise ValueError(f"the adaptive PLS reads layer {PLS_LAYER}; the attention layer must be at least that")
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

        def cpu_fit():  # the lexical and numeracy parts, one after the other (the sequential run)
            out, fitted = {}, {}
            if "lexical" in cpu_parts:
                fitted["lexical"] = Lexical()
                out.update(fitted["lexical"].fit_transform(rows, ctx))
            if "numeracy" in cpu_parts:
                fitted["numeracy"] = Numeracy()
                out.update(fitted["numeracy"].fit_transform(rows))
            return out, fitted

        def forked_jobs() -> dict:
            """The text-only jobs, each in its own forked process, all at the same time (pure-Python work: the
            interpreter lock); started from this thread before the run's threads. {name: wait}."""

            def docs():  # built in each child
                return row_documents(rows.texts, rows.columns)

            jobs = {}
            if "lexical" in cpu_parts:
                for kw in ANALYZERS:
                    jobs[kw["analyzer"]] = start_forked(
                        lambda kw=kw: fit_analyzer(docs(), kw), f"TF-IDF {kw['analyzer']}"
                    )
            if "numeracy" in cpu_parts:
                jobs["numeracy"] = start_forked(lambda: _fit_numeracy(rows), "numeracy")
            return jobs

        def cpu_job(jobs: dict):  # a thread of this process: the forked jobs' results, then the lexical ridge
            waiting = {name: Background(wait) for name, wait in jobs.items()}  # received side by side
            done = {name: job.result() for name, job in waiting.items()}
            out, fitted = {}, {}
            if "numeracy" in done:
                fitted["numeracy"], num_out = done["numeracy"][0]
                out.update(num_out)
            if "lexical" in cpu_parts:
                tf = _Tfidf()
                X = tf.assemble([done[kw["analyzer"]][0] for kw in ANALYZERS], len(ctx.y))
                fitted["lexical"] = Lexical()
                encoded.wait()  # the ridge's kernel matrices and the encoder pass are not on the device at once
                with side_stream(ctx.device):  # its kernels do not queue behind (or block) the attention's
                    out.update(fitted["lexical"].fit_transform(rows, ctx, tfidf=(tf, X)))
            how = "forked" if all(h == "forked" for _, h in done.values()) else "fallback"
            return out, fitted, how

        encoded = threading.Event()
        child = None
        if par:
            jobs = forked_jobs()
            child = Background(lambda: cpu_job(jobs))
        try:
            tok, pooled = self.encode(rows, need_embeddings)  # while the children count n-grams
        finally:
            encoded.set()
        cpu_lock, cpu_state = threading.Lock(), {}

        def cpu_done() -> dict:
            """The lexical and numeracy blocks of the parallel run, waited for once (from the PLS thread or here)."""
            with cpu_lock:
                if child is not None and "out" not in cpu_state:
                    out, fitted, how = child.result()
                    cpu_state.update(out=out, fitted=fitted)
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
            part.prepare(_pls_states(rows, pooled), self.columns, ctx)
            base = {**before, **nb, **cpu_done().get("out", {})}
            return nb, BaseResidual(self._pls_base(rows, base), Y, ctx.folds)

        job = None
        if beside:
            job = Background(side_work)  # while the attention trains
            if pls:
                self.how["pls_prepare"] = "thread"
        att_out = {}
        if tok is not None:
            att = Attention(self.attention_spec)
            att_out = att.fit_transform(tok, self.columns, self.attention_layer, ctx)
            self.fitted["attention"] = att
        nb, resid = job.result() if job is not None else side_work()
        blocks.update(nb)
        if pls and "attn:" + ALL in att_out:
            resid = resid.extend(np.asarray(att_out["attn:" + ALL], dtype=np.float64))
        st = cpu_done()
        blocks.update(st.get("out", {}))
        self.fitted.update(st.get("fitted", {}))
        blocks.update(att_out)
        if pls:
            blocks.update(part.finish(ctx, Y, resid))
            self.fitted["pls"] = part
        self.layout = self._layout(blocks)
        return self._frames(blocks)

    def transform(self, rows: Rows, need_embeddings: bool = True) -> dict:
        """Features of new rows from the fits on all training rows. need_embeddings: as in fit_transform."""
        blocks: dict = {}
        cpu_parts = [n for n in ("lexical", "numeracy") if n in self.fitted]
        children = {}  # the text-only parts, each in its own forked process while the GPU parts run
        if self.parallel and cpu_parts and ("attention" in self.fitted or "pls" in self.fitted):
            for name in cpu_parts:  # forked here, before the encoder pass; their results received in threads
                children[name] = Background(start_forked(lambda name=name: self.fitted[name].transform(rows), name))
        tok, pooled = self.encode(rows, need_embeddings)
        for name in ("lexical", "neighbors", "numeracy"):
            if name in self.fitted and name not in children:
                blocks.update(self.fitted[name].transform(_unit_rows(rows) if self.image else rows))
        if "attention" in self.fitted:
            blocks.update(self.fitted["attention"].transform(tok, self.device))
        if "pls" in self.fitted:
            blocks.update(self.fitted["pls"].transform(_pls_states(rows, pooled)))
        if children:
            done = [job.result() for job in children.values()]
            for out, _ in done:
                blocks.update(out)
            self.how["transform_lexical_numeracy"] = "forked" if all(h == "forked" for _, h in done) else "fallback"
        return self._frames(blocks)

    def encode(self, rows: Rows, need_embeddings: bool = True) -> tuple[dict | None, dict]:
        """The encoder's outputs, one pass per text column: the attention's token states, the adaptive PLS's layer-6
        pool and, with need_embeddings, the sentence embeddings (the last layer's pool, L2-normalised) of the columns
        without them, into rows.embeddings. Returns ({col: (flat token states, offsets, row -> cell id)} or None,
        {col: {6: (n rows, width)}}). Image columns: the image encoder's pass (encode_images)."""
        att, pls = "attention" in self.parts, "pls" in self.parts
        missing = [c for c in rows.columns if c not in rows.embeddings] if need_embeddings else []
        if self.image:
            return self.encode_images(rows, missing)
        last = enc.last_layer(self.model_name, self.device) if missing else None
        tok, pooled = ({} if att else None), {}
        for col in rows.columns:
            pools = ((PLS_LAYER,) if pls else ()) + ((last,) if col in missing else ())
            if not (att or pools):
                continue
            uniq, uid = enc.unique_texts(rows.texts[col])
            out = enc.encode(
                [enc.passage(col, u) for u in uniq],
                self.model_name,
                self.device,
                token_layer=self.attention_layer if att else None,
                max_tokens=self.attention_spec.max_tokens,
                pool_layers=pools,
            )
            if att:
                tok[col] = (*out.tokens, uid)
            if pls:
                pooled[col] = {PLS_LAYER: out.pooled[PLS_LAYER][uid]}
            if col in missing:
                rows.embeddings[col] = enc.l2_normalised(out.pooled[last])[uid]
        return tok, pooled

    def encode_images(self, rows: Rows, missing: list) -> tuple[dict | None, dict]:
        """encode for image columns: one image-encoder pass per column over its distinct images, for the CLS token
        of layer 6 (pls) and of the last layer (the `missing` columns' embeddings) and the token states of the
        attention layer."""
        from . import _image as img

        att, pls = "attention" in self.parts, "pls" in self.parts
        last = img.last_layer(self.model_name, self.device) if missing else None
        tok, pooled = ({} if att else None), {}
        for col in rows.columns:
            cls_layers = ((PLS_LAYER,) if pls else ()) + ((last,) if col in missing else ())
            if not (att or cls_layers):
                continue
            items, uid = rows.images[col]
            cls, tokens = img.image_states(
                items, self.model_name, self.device, cls_layers, self.attention_layer if att else None
            )
            if att:
                tok[col] = (*tokens, uid)
            if pls:
                pooled[col] = {PLS_LAYER: cls[PLS_LAYER][uid]}
            if col in missing:
                rows.embeddings[col] = cls[last][uid]
        return tok, pooled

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
