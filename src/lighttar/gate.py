"""GatedLightTAR: a final model on LightTAR's features or on the frozen embeddings, whichever the gate prefers."""

from __future__ import annotations

import heapq
import itertools
import threading
import time
import warnings
from collections.abc import Mapping
from numbers import Integral
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, MetaEstimatorMixin, clone, is_classifier, is_regressor
from sklearn.utils.metaestimators import available_if

from .table import LightTAR

FROZEN = dict(lexical=False, neighbors=False, numeracy=False, attention=False, pls=False)  # the frozen arm
ARMS = ("frozen", "lighttar")  # the columns of gate_scores_


class GatedLightTAR(MetaEstimatorMixin, BaseEstimator):
    """A final model fitted on LightTAR's features or on the frozen embeddings, whichever the gate prefers.

    The gate splits the training rows into ``gate_cv`` inner folds. On each fold, LightTAR and the frozen arm (the same
    LightTAR with every group off: the PCA of each column's frozen embedding, the other columns as they are) are fitted
    on the fold's training part and applied to its validation part, and ``gate_predictor`` is fitted on each arm's
    features and scored on the validation part. LightTAR is chosen when it scores better on a strict majority of the
    folds (or when no fold can be scored); ``estimator`` is then fitted on the chosen arm's features of all training
    rows, and ``predict`` applies the chosen arm to new rows.

    The gate runs in parallel: one encoder pass over the training rows serves every fit. The LightTAR fits of all
    training rows and of the first folds that can settle the majority (three of five) run together (their attention
    heads train in one stacked run, their other parts beside it), with the frozen arm beside them; the predictor's fits
    start as soon as their fold's features are ready (the frozen arm's at once), the folds in order. The other folds
    run, the same way, only if the vote is not settled by then. So the final features of both arms are ready when the
    gate decides, and folds the decision does not need are not computed. ``parallel=False`` runs the folds one after
    the other instead, which needs the least memory; both give the same decision, up to float rounding.

    Parameters
    ----------
    estimator : estimator
        The final model: a scikit-learn classifier or regressor (or any estimator with fit and predict) that takes the
        DataFrame LightTAR returns.
    gate_predictor : estimator or None, default None
        The model the gate scores the two arms with, cloned for every fold and arm. None: the final model itself (a
        clone of ``estimator``).
    lighttar : LightTAR or None, default None
        The LightTAR settings (None: ``LightTAR()``); its ``task`` is set from the estimator. The frozen arm is the same
        settings with every group off.
    gate_cv : int, default 5
        Inner folds (stratified for classification; rows of a class with one row stay on the training side; a binary
        minority smaller than ``gate_cv`` lowers it).
    gate_scoring : str, callable or None, default None
        None: 1 - AUC for two classes, the log loss for more (from ``predict_proba``; without it, the error rate) and
        the RMSE for regression, lower is better. Otherwise a scikit-learn scorer (a name or ``scorer(estimator, X,
        y)``), higher is better.
    parallel : bool, default True
        Run the gate's fits at the same time (True), or one after the other, the folds in order, stopping once the
        majority is settled, and the final arm's fit after the decision (False: the least memory and computation).
    n_jobs : int or None, default None
        The predictor's fits that run at once in the parallel gate. None: two (a model that fills the GPU runs no faster
        several at once, and in fold order the majority can settle before the last folds); -1: all of them.
    random_state : int, default 0
        Seed of the inner folds.

    Attributes
    ----------
    gate_decision_ : {"lighttar", "frozen"}
    gate_scores_ : ndarray of shape (n_folds, 2)
        Per inner fold, the error (lower is better: the default metric, or minus the scorer) of the frozen arm and of
        LightTAR; NaN for a fold that could not be scored or was not needed.
    gate_wins_ : int
        Folds on which LightTAR scored better.
    gate_note_ : str
        How the inner folds were made, and whether the decision came early.
    gate_seconds_ : dict
        Wall-clock seconds of the gate's steps: the encoder pass ("encoder"), the arms' fits with the predictor's fits
        that ran beside them ("fits"), the predictor's fits left after them ("gate_predictor") and the final model's
        fit ("final_fit").
    transformer_ : LightTAR
        The chosen arm, fitted on all training rows.
    estimator_ : estimator
        The final model, fitted on the chosen arm's features of all training rows.
    """

    def __init__(
        self,
        estimator: Any,
        gate_predictor: Any = None,
        lighttar: LightTAR | None = None,
        gate_cv: int = 5,
        gate_scoring: Any = None,
        parallel: bool = True,
        n_jobs: int | None = None,
        random_state: int = 0,
    ):
        self.estimator = estimator
        self.gate_predictor = gate_predictor
        self.lighttar = lighttar
        self.gate_cv = gate_cv
        self.gate_scoring = gate_scoring
        self.parallel = parallel
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(
        self,
        X: pd.DataFrame,
        y,
        embeddings: Mapping[str, Any] | None = None,
        layer_states: Mapping[str, Any] | None = None,
    ) -> GatedLightTAR:
        """Run the gate and fit the final model. ``embeddings`` and ``layer_states``: precomputed encoder states of the
        training rows, as in ``LightTAR.fit_transform``."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        if len(X) != len(y):
            raise ValueError(f"X has {len(X)} rows but y has {len(y)}")
        if isinstance(self.gate_cv, bool) or not isinstance(self.gate_cv, Integral) or self.gate_cv < 2:
            raise ValueError("gate_cv must be an integer >= 2")
        if self.n_jobs is not None and (
            isinstance(self.n_jobs, bool)
            or not isinstance(self.n_jobs, Integral)
            or not (self.n_jobs >= 1 or self.n_jobs == -1)
        ):
            raise ValueError("n_jobs must be None, -1 or an integer >= 1")
        if self.lighttar is not None and not isinstance(self.lighttar, LightTAR):
            raise TypeError("lighttar takes a LightTAR (its settings) or None")
        y = np.asarray(y)
        lt = clone(self.lighttar) if self.lighttar is not None else LightTAR()
        is_cls = self._is_classification(lt, y)
        lt.set_params(task="classification" if is_cls else "regression")
        predictor = self.estimator if self.gate_predictor is None else self.gate_predictor
        splits, k, note = inner_splits(y, self.gate_cv, is_cls, self.random_state)
        workers = {None: 2, -1: 2 * len(splits)}.get(self.n_jobs, self.n_jobs)
        run = _GateRun(lt, X, y, splits, is_cls, predictor, self.gate_scoring, max(1, workers))
        run.prepare(embeddings, layer_states)
        from ._encoder import default_device
        from ._ridge import load_cuda_linalg

        load_cuda_linalg(default_device(lt.device))  # before the threads: torch's first CUDA linear-algebra call
        chosen, features = run.parallel() if self.parallel else run.sequential()
        t0 = time.perf_counter()
        self.estimator_ = clone(self.estimator).fit(features, y)
        run.seconds["final_fit"] = time.perf_counter() - t0
        self.transformer_ = chosen
        self.gate_decision_ = run.decision
        self.gate_scores_ = run.scores
        self.gate_wins_ = int(run.wins)
        self.gate_note_ = "; ".join(x for x in (note, run.note) if x)
        self.gate_seconds_ = dict(run.seconds)
        if run.decision == "lighttar" and run.n_valid == 0:
            warnings.warn("GatedLightTAR: no inner fold could be scored; LightTAR is kept", stacklevel=2)
        if hasattr(self.estimator_, "n_features_in_"):
            self.n_features_in_ = X.shape[1]
        return self

    def transform(
        self,
        X: pd.DataFrame,
        embeddings: Mapping[str, Any] | None = None,
        layer_states: Mapping[str, Any] | None = None,
    ) -> pd.DataFrame:
        """The chosen arm's features of new rows (the final model's input)."""
        self._check_fitted()
        return self.transformer_.transform(X, embeddings=embeddings, layer_states=layer_states)

    def predict(self, X: pd.DataFrame, **states) -> np.ndarray:
        features = self.transform(X, **states)
        return self.estimator_.predict(features)

    @available_if(lambda self: hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X: pd.DataFrame, **states) -> np.ndarray:
        features = self.transform(X, **states)
        return self.estimator_.predict_proba(features)

    @available_if(lambda self: hasattr(self.estimator, "predict_log_proba"))
    def predict_log_proba(self, X: pd.DataFrame, **states) -> np.ndarray:
        features = self.transform(X, **states)
        return self.estimator_.predict_log_proba(features)

    @available_if(lambda self: hasattr(self.estimator, "decision_function"))
    def decision_function(self, X: pd.DataFrame, **states) -> np.ndarray:
        features = self.transform(X, **states)
        return self.estimator_.decision_function(features)

    @available_if(lambda self: hasattr(self.estimator, "score"))
    def score(self, X: pd.DataFrame, y, sample_weight=None, **states) -> float:
        kw = {} if sample_weight is None else {"sample_weight": sample_weight}
        features = self.transform(X, **states)
        return self.estimator_.score(features, y, **kw)

    @property
    def classes_(self) -> np.ndarray:
        self._check_fitted()
        return self.estimator_.classes_

    @property
    def _estimator_type(self):  # scikit-learn before 1.6: a classifier or a regressor as the final model is
        return "classifier" if is_classifier(self.estimator) else "regressor" if is_regressor(self.estimator) else None

    def __sklearn_tags__(self):  # scikit-learn 1.6 and later: the same
        from sklearn.utils import get_tags

        tags = super().__sklearn_tags__()
        inner = get_tags(self.estimator)
        tags.estimator_type = inner.estimator_type
        tags.classifier_tags = inner.classifier_tags
        tags.regressor_tags = inner.regressor_tags
        tags.input_tags.string = True  # text columns
        return tags

    def _check_fitted(self) -> None:
        if not hasattr(self, "estimator_"):
            raise RuntimeError("GatedLightTAR is not fitted; call fit first")

    def _is_classification(self, lt: LightTAR, y: np.ndarray) -> bool:
        if is_classifier(self.estimator):
            return True
        if is_regressor(self.estimator):
            return False
        return lt._is_classification(y)


# ---------------------------------------------------------------------------------------------------- the gate


def inner_splits(y, k: int, classification: bool, random_state: int) -> tuple[list, int, str]:
    """The gate's inner folds as positional (train, validation) pairs: (splits, number of folds, note). Classification:
    StratifiedKFold, the rows of a class with a single row always on the training side; a binary minority smaller than
    k lowers k to its size, and so does the smallest class when no class has k rows. Regression: KFold (k lowered to the
    rows if needed). Fewer than two possible folds: no splits."""
    from sklearn.model_selection import KFold, StratifiedKFold

    n = len(y)
    pos = np.arange(n)
    if not classification:
        k_eff = min(int(k), n)
        if k_eff < 2:
            return [], 0, "too few rows for the gate"
        kf = KFold(n_splits=k_eff, shuffle=True, random_state=random_state)
        return list(kf.split(pos)), k_eff, "" if k_eff == k else f"gate_cv lowered to {k_eff} (too few rows)"
    ys = np.asarray(y).astype(str)
    vals, counts = np.unique(ys, return_counts=True)
    single = np.isin(ys, vals[counts < 2])
    elig, ye = pos[~single], ys[~single]
    ev_counts = np.unique(ye, return_counts=True)[1]
    if len(ev_counts) < 2:
        return [], 0, "fewer than two classes with two rows: no gate"
    k_eff, notes = min(int(k), len(elig)), []
    if len(ev_counts) == 2 and ev_counts.min() < k_eff:
        k_eff = int(ev_counts.min())
        notes.append(f"binary minority of {k_eff} rows: gate_cv lowered to {k_eff}")
    elif ev_counts.max() < k_eff:
        k_eff = int(ev_counts.min())
        notes.append(f"every class has fewer than {k} rows: gate_cv lowered to {k_eff}")
    if k_eff < 2:
        return [], 0, "too few rows for the gate"
    skf = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=random_state)
    with warnings.catch_warnings():  # a rare class with fewer rows than folds is expected here
        warnings.simplefilter("ignore", UserWarning)
        raw = list(skf.split(elig, ye))
    splits = [(np.sort(np.concatenate([elig[tr], pos[single]])), np.sort(elig[va])) for tr, va in raw]
    if single.any():
        notes.append(f"{int(single.sum())} rows of single-row classes kept on the training side")
    return splits, k_eff, "; ".join(notes)


def gate_error(model, X: pd.DataFrame, y: np.ndarray, classes: np.ndarray | None, scoring) -> float:
    """The error of a fitted model on validation rows, lower is better: minus the scorer, or 1 - AUC (two classes), the
    log loss (more classes; the error rate without predict_proba) or the RMSE (classes None: regression). NaN when the
    rows cannot be scored (e.g. one class only)."""
    from sklearn.metrics import check_scoring, log_loss, roc_auc_score

    try:
        if scoring is not None:
            return -float(check_scoring(model, scoring=scoring)(model, X, y))
        if classes is None:
            return float(
                np.sqrt(np.mean((np.asarray(y, dtype=float) - np.asarray(model.predict(X), dtype=float)) ** 2))
            )
        if not hasattr(model, "predict_proba"):
            return float(np.mean(np.asarray(model.predict(X)) != y))
        P = np.asarray(model.predict_proba(X), dtype=float)
        seen = np.asarray(getattr(model, "classes_", classes))
        full = np.zeros((len(X), len(classes)))
        full[:, np.searchsorted(classes, seen)] = P  # classes the fold's training part lacks: probability 0
        yi = np.searchsorted(classes, y)
        if len(classes) == 2:
            return 1.0 - float(roc_auc_score(yi, full[:, 1]))
        return float(log_loss(yi, full, labels=np.arange(len(classes))))
    except ValueError:
        return float("nan")


def _is_oom(e: BaseException) -> bool:
    return isinstance(e, MemoryError) or "out of memory" in str(e).lower() or "OutOfMemory" in type(e).__name__


class _Votes:
    """The majority vote over the inner folds, as their scores come: settled once the folds left cannot change it."""

    def __init__(self, k: int):
        self.k, self.wins, self.losses, self.invalid, self.done = k, 0, 0, 0, set()

    def add(self, j: int, frozen: float, lighttar: float) -> None:
        self.done.add(j)
        if np.isnan(frozen) or np.isnan(lighttar):
            self.invalid += 1
        elif lighttar < frozen:
            self.wins += 1
        else:
            self.losses += 1

    def settled(self) -> str | None:
        """The decision if no fold left can change it (LightTAR needs a strict majority of the scored folds)."""
        left = self.k - len(self.done)
        if self.wins > self.losses + left:
            return "lighttar"
        if self.losses > 0 and self.wins + left <= self.losses:
            return "frozen"
        if left == 0:  # every fold done, none scored
            return "lighttar"
        return None


class _AttentionPool:
    """The attention of the gate's LightTAR fits, which run in threads and read the same token states: each fit's
    featurizer asks for its attention (hook) and waits; serve, on the calling thread, trains the heads of every fit
    that asked together (attention.fit_many), once every fit has asked or ended, and answers each. The attention runs
    on that one thread only: its heads are seeded through torch's global random state."""

    def __init__(self, n: int, states: dict, positions: list, applies: list):
        self.n, self.states, self.positions, self.applies = n, states, positions, applies
        self.cond = threading.Condition()
        self.asks: dict = {}
        self.ended: set = set()
        self.answers: dict = {}

    def hook(self, i: int):
        def attention(columns, layer, ctx, spec):
            with self.cond:
                self.asks[i] = (columns, layer, ctx, spec)
                self.cond.notify_all()
                while i not in self.answers:
                    self.cond.wait()
                answer = self.answers.pop(i)
            if isinstance(answer, BaseException):
                raise answer
            return answer

        return attention

    def end(self, i: int) -> None:
        with self.cond:
            self.ended.add(i)
            self.cond.notify_all()

    def serve(self) -> None:
        """Once every fit has asked or ended: the folds' heads first, answered at once (their predictor fits can start),
        then the final fit's heads (whose features are needed only after the decision)."""
        from ._parts.attention import Attention, AttnJob, fit_many

        with self.cond:
            while len(set(self.asks) | self.ended) < self.n:
                self.cond.wait()
            asks = dict(self.asks)
        groups = [[i for i in asks if self.applies[i] is not None], [i for i in asks if self.applies[i] is None]]
        for group in groups:
            if not group:
                continue
            try:
                columns, layer, ctx, _ = asks[group[0]]
                jobs = [AttnJob(Attention(asks[i][3]), self.positions[i], asks[i][2], self.applies[i]) for i in group]
                results = fit_many(jobs, self.states, columns, layer, ctx.device)
                answers = {i: (job.attention, *res) for i, job, res in zip(group, jobs, results)}
            except BaseException as e:  # noqa: BLE001  (every waiting fit gets the error)
                answers = {i: e for i in group}
            with self.cond:
                self.answers.update(answers)
                self.cond.notify_all()


class _GateRun:
    """One gate: the shared encoder pass, the two arms' fits (on all training rows and on each fold's training part,
    applied to its validation part), the predictor's scores and the vote."""

    def __init__(self, lt: LightTAR, X, y, splits, is_cls, predictor, scoring, workers: int):
        self.lt, self.X, self.y, self.splits, self.is_cls = lt, X, y, splits, is_cls
        self.predictor, self.scoring, self.workers = predictor, scoring, workers
        self.classes = np.unique(y) if is_cls else None
        self.fr = clone(lt).set_params(**FROZEN)
        self.scores = np.full((len(splits), 2), np.nan)
        self.votes = _Votes(len(splits))
        self.got: dict = {}  # fold -> the arms scored
        self.oom_retries = 0
        self.seconds: dict = {}
        self.decision, self.wins, self.n_valid, self.note = None, 0, 0, ""

    # ------------------------------------------------------------------ the fits
    def prepare(self, embeddings, layer_states) -> None:
        """Sets the LightTAR arm up on all training rows and runs the one encoder pass: the rows' cells with every layer
        and token state the fits read."""
        t0 = time.perf_counter()
        lt, X, y = self.lt, self.X, self.y
        lt._setup(X, y)
        self.rows, self.need = lt._rows(X, embeddings, layer_states)
        self.image_rows = lt._image_rows(X, embeddings, layer_states)
        if lt.text_columns_:
            tok = lt.featurizer_.encode(self.rows, self.need)
            self.rows.tokens = tok or {}
        if lt.image_columns_:
            tok = lt.image_featurizer_.encode(self.image_rows, self.need)
            self.image_rows.tokens = tok or {}
        self.columns = (lt.text_columns_, lt.image_columns_)
        self.seconds["encoder"] = time.perf_counter() - t0

    def _arm(self, proto: LightTAR, idx) -> tuple:
        """An arm set up on some training rows (positions; None: all), with those rows: (LightTAR, X, y, rows,
        image rows, need)."""
        from ._featurizer import needs_embeddings

        if idx is None:
            obj, X, y, rows, image_rows = clone(proto), self.X, self.y, self.rows, self.image_rows
        else:
            obj, X, y = clone(proto), self.X.iloc[idx], self.y[idx]
            rows, image_rows = self.rows.take(idx), self.image_rows.take(idx)
        obj._setup(X, y, columns=self.columns)
        for mine, outer in ((obj.featurizer_, self.lt.featurizer_), (obj.image_featurizer_, self.lt.image_featurizer_)):
            if mine is not None and outer is not None and outer.layers is not None:
                mine.layers = outer.layers  # the same encoder: its layers are read once
        need = bool(obj.n_pca) or needs_embeddings(obj.parts_)
        return obj, X, y, rows, image_rows, need

    def _apply(self, idx) -> tuple:
        return self.X.iloc[idx], self.rows.take(idx), self.image_rows.take(idx)

    def _fit(self, proto: LightTAR, idx, apply_idx, **kw) -> tuple:
        """(the fitted arm, its features of the rows, its features of the apply rows or None)."""
        obj, X, y, rows, image_rows, need = self._arm(proto, idx)
        apply = None if apply_idx is None else self._apply(apply_idx)
        out, applied = obj._fit_rows(X, y, rows, image_rows, need, apply, **kw)
        return obj, out, applied

    # ------------------------------------------------------------------ scoring
    def _score(self, j: int, arm: int, train: pd.DataFrame, val: pd.DataFrame) -> float:
        a, b = self.splits[j]
        model = clone(self.predictor).fit(train, self.y[a])
        return gate_error(model, val, self.y[b], self.classes, self.scoring)

    def _record(self, j: int, arm: int, err: float) -> None:
        """One arm's score on fold j; the fold votes once both arms have one (NaN: the fold cannot be scored)."""
        self.scores[j, arm] = err
        self.got.setdefault(j, set()).add(arm)
        if len(self.got[j]) == 2:
            self.votes.add(j, *self.scores[j])

    def _decide(self) -> None:
        v = self.votes
        self.decision = v.settled()
        if self.decision is None:  # every fold done
            n = v.wins + v.losses
            self.decision = "lighttar" if (2 * v.wins > n if n else True) else "frozen"
        self.wins, self.n_valid = v.wins, v.wins + v.losses
        notes = []
        if len(v.done) < len(self.splits):
            notes.append(f"settled after {len(v.done)} of {len(self.splits)} folds")
        if self.oom_retries:
            notes.append(f"{self.oom_retries} predictor fits ran again alone after running out of memory")
        self.note = "; ".join(notes)

    # ------------------------------------------------------------------ the two schedules
    def sequential(self) -> tuple:
        """The folds one after the other, each arm fitted alone; stops once the majority is settled; the final arm is
        fitted on all training rows after the decision."""
        t_fit = t_pred = 0.0
        for j, (a, b) in enumerate(self.splits):
            t0 = time.perf_counter()
            arms = [self._fit(proto, a, b) for proto in (self.fr, self.lt)]
            t1 = time.perf_counter()
            for arm, (_, train, val) in enumerate(arms):
                self._record(j, arm, self._score(j, arm, train, val))
            t_fit, t_pred = t_fit + t1 - t0, t_pred + time.perf_counter() - t1
            if self.votes.settled() is not None:
                break
        self._decide()
        t0 = time.perf_counter()
        chosen, features, _ = self._fit(self.lt if self.decision == "lighttar" else self.fr, None, None)
        self.seconds.update(fits=t_fit + time.perf_counter() - t0, gate_predictor=t_pred)
        return chosen, features

    def parallel(self) -> tuple:
        """The fits at the same time, in two rounds: the final fits of both arms and the first folds that can settle the
        majority (three of five), then the other folds only if the vote is not settled. In a round the LightTAR fits
        run in threads (their attention trained together on this thread), the frozen arm beside them, and the
        predictor's fits beside both, as their features become ready."""
        t0 = time.perf_counter()
        k = len(self.splits)
        first = list(range(min(k, k // 2 + 1)))
        rounds = [first, [j for j in range(k) if j not in first]]
        frozen, lt, waited = {}, {}, 0.0
        pool = _PredictorPool(self, self.workers)
        try:
            for r, folds in enumerate(rounds):
                if r and (not folds or self.votes.settled() is not None):
                    break
                fr_fits, lt_fits = self._round(pool, folds, final=r == 0)
                frozen.update(fr_fits)
                lt.update(lt_fits)
                t1 = time.perf_counter()
                pool.wait(folds)
                waited += time.perf_counter() - t1
            pool.close()
            pool.join()
        except BaseException:
            pool.abort()
            raise
        self.seconds.update(fits=time.perf_counter() - t0 - waited, gate_predictor=waited)
        self._decide()
        outer = lt[None] if self.decision == "lighttar" else frozen[None]
        return outer[0], outer[1]

    def _round(self, pool: _PredictorPool, folds: list, final: bool) -> tuple[dict, dict]:
        """Both arms on each of these folds' training parts (applied to their validation parts) and, with `final`, on
        all training rows, all at once: the text featurizers' forked jobs started here first, then one thread per
        LightTAR fit and one for the frozen arm's fits, while this thread trains every LightTAR fit's attention
        together. Each fold's features go to the predictor's pool as soon as they are ready. Returns {fold, or None for
        all rows: (fitted arm, its features, its validation features or None)} per arm."""
        from ._parallel import Background

        plan = ([None] if final else []) + list(folds)
        n = len(plan)
        idx = [None if j is None else self.splits[j][0] for j in plan]
        val = [None if j is None else self.splits[j][1] for j in plan]
        setups = [self._arm(self.lt, i) for i in idx]
        applies = [None if b is None else self._apply(b) for b in val]
        jobs = []
        for setup, apply in zip(setups, applies):  # every fork before any thread
            obj, rows = setup[0], setup[3]
            started = None
            if obj.text_columns_:
                started = obj.featurizer_.start_jobs(rows, None if apply is None else apply[1], share=n)
            jobs.append(started)
        positions = [np.arange(len(self.y)) if i is None else np.asarray(i) for i in idx]
        apply_pos = [None if b is None else np.asarray(b) for b in val]
        pools = {}
        if self.lt.text_columns_ and "attention" in self.lt.parts_:
            pools["text"] = _AttentionPool(n, self.rows.tokens, positions, apply_pos)
        if self.lt.image_columns_ and "attention" in self.lt.image_parts_:
            pools["image"] = _AttentionPool(n, self.image_rows.tokens, positions, apply_pos)

        def run(i: int):
            obj, X, y, rows, image_rows, need = setups[i]
            hooks = {kind: attention_pool.hook(i) for kind, attention_pool in pools.items()}
            try:
                out, applied = obj._fit_rows(X, y, rows, image_rows, need, applies[i], jobs[i], hooks)
            finally:
                for attention_pool in pools.values():
                    attention_pool.end(i)
            if plan[i] is not None:
                pool.add(plan[i], 1, out, applied)
            return obj, out, applied

        def frozen_fits() -> dict:
            out = {}
            for j in sorted(plan, key=lambda j: (j is None, j)):  # the folds first: their predictor fits can start
                out[j] = self._fit(self.fr, idx[plan.index(j)], val[plan.index(j)])
                if j is not None:
                    pool.add(j, 0, *out[j][1:])
            return out

        frozen = Background(frozen_fits)
        threads = [Background(lambda i=i: run(i)) for i in range(n)]
        for kind in ("text", "image"):
            if kind in pools:
                pools[kind].serve()
        return frozen.result(), {j: t.result() for j, t in zip(plan, threads)}


class _PredictorPool:
    """The gate predictor's fits, run by `workers` threads as their features become ready, an earlier fold's first;
    once the vote is settled the fits not started are dropped. A fit that runs out of memory beside the others runs
    again alone, once its round's other fits are done."""

    def __init__(self, run: _GateRun, workers: int):
        self.run, self.cond = run, threading.Condition()
        self.ready: list = []  # a heap of (fold, arm, order, train, val)
        self.running: set = set()
        self.open, self.stop, self.error, self.retry = True, False, None, {}
        self.threads = [threading.Thread(target=self._work, daemon=True) for _ in range(workers)]
        for t in self.threads:
            t.start()

    def add(self, j: int, arm: int, train: pd.DataFrame, val: pd.DataFrame) -> None:
        with self.cond:
            heapq.heappush(self.ready, (j, arm, next(_ORDER), train, val))
            self.cond.notify_all()

    def close(self) -> None:
        """No more fits will come."""
        with self.cond:
            self.open = False
            self.cond.notify_all()

    def abort(self) -> None:
        """Drop the fits not started and wait for the running ones (the gate failed elsewhere)."""
        with self.cond:
            self.stop = True
            self.cond.notify_all()
        for t in self.threads:
            t.join()

    def _work(self) -> None:
        while True:
            with self.cond:
                while not self.ready and self.open and not self.stop:
                    self.cond.wait()
                if self.stop or not self.ready:
                    return
                j, arm, _, train, val = heapq.heappop(self.ready)
                self.running.add((j, arm))
            try:
                err = self.run._score(j, arm, train, val)
            except BaseException as e:  # noqa: BLE001
                with self.cond:
                    self.running.discard((j, arm))
                    if _is_oom(e):
                        self.retry[(j, arm)] = (train, val)
                    else:
                        self.error, self.stop = self.error or e, True
                    self.cond.notify_all()
                _free_device_memory()
                continue
            with self.cond:
                self.running.discard((j, arm))
                self.run._record(j, arm, err)
                if self.run.votes.settled() is not None:
                    self.stop = True
                self.cond.notify_all()

    def _scored(self, j: int, arm: int) -> bool:
        return arm in self.run.got.get(j, ())

    def wait(self, folds: list) -> None:
        """Until every predictor fit of these folds has run (one that ran out of memory: again, alone, here) or the vote
        is settled."""
        want = [(j, arm) for j in folds for arm in (0, 1)]
        with self.cond:
            while not self.stop and not all(
                self._scored(*t) or (t in self.retry and t not in self.running) for t in want
            ):
                self.cond.wait()
            if self.error is not None:
                raise self.error
            again = [(t, self.retry.pop(t)) for t in want if t in self.retry]
        self._run_alone(again)

    def join(self) -> None:
        for t in self.threads:
            t.join()
        if self.error is not None:
            raise self.error
        self._run_alone(sorted(self.retry.items(), key=lambda r: r[0]))
        self.retry.clear()

    def _run_alone(self, fits: list) -> None:
        for (j, arm), (train, val) in fits:
            if self.run.votes.settled() is not None:
                return
            _free_device_memory()
            err = self.run._score(j, arm, train, val)
            with self.cond:
                self.run.oom_retries += 1
                self.run._record(j, arm, err)


_ORDER = itertools.count()  # ties in the pool's heap: first come, first run


def _free_device_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
