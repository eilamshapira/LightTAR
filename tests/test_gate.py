"""GatedLightTAR: the inner folds, the two arms, the vote, the two schedules and the final model. These tests pass
precomputed embeddings with the attention and pls off, so they run on the CPU without the encoder; the last one runs
the encoder (LIGHTTAR_TEST_ENCODER=1)."""

import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.base import BaseEstimator, ClassifierMixin, clone, is_classifier, is_regressor
from sklearn.linear_model import LogisticRegression, Ridge

from conftest import needs_encoder, table, unit_rows
from lighttar import GatedLightTAR, LightTAR
from lighttar.gate import FROZEN, _Votes, gate_error, inner_splits

COLS = ["review", "title"]
CPU = dict(columns=COLS, attention=False, pls=False, device="cpu")
N = 240


@pytest.fixture(scope="module")
def frame():
    X, good = table(N)
    X = X.drop(columns=["color"])  # the learners here take numbers only
    emb = {"review": unit_rows(N, seed=0), "title": unit_rows(N, seed=100)}
    return X, (good > 0).astype(int), emb


def _emb(emb, idx):
    return {c: e[idx] for c, e in emb.items()}


LOG: list = []


class Recorder(ClassifierMixin, BaseEstimator):
    """Records what it is fitted on and asked about; predicts the class frequencies."""

    def __init__(self, tag="final"):
        self.tag = tag

    def fit(self, X, y):
        self.classes_, counts = np.unique(y, return_counts=True)
        self.p_ = counts / counts.sum()
        LOG.append(("fit", self.tag, X))
        return self

    def predict_proba(self, X):
        LOG.append(("ask", self.tag, X))
        return np.tile(self.p_, (len(X), 1))

    def predict(self, X):
        return np.full(len(X), self.classes_[np.argmax(self.p_)])


def _more_columns(estimator, X, y):  # a scorer that prefers the arm with more columns: LightTAR
    estimator.predict_proba(X)
    return X.shape[1]


def _fewer_columns(estimator, X, y):  # ... and the frozen arm
    estimator.predict_proba(X)
    return -X.shape[1]


def test_default_gate_predictor_is_the_final_model(frame):
    X, y, emb = frame
    LOG.clear()
    GatedLightTAR(Recorder("final"), lighttar=LightTAR(**CPU)).fit(X, y, embeddings=emb)
    assert {tag for _, tag, _ in LOG} == {"final"}
    LOG.clear()
    GatedLightTAR(Recorder("final"), gate_predictor=Recorder("gate"), lighttar=LightTAR(**CPU), parallel=False).fit(
        X, y, embeddings=emb
    )
    fits = [tag for kind, tag, _ in LOG if kind == "fit"]
    assert fits[-1] == "final" and set(fits[:-1]) == {"gate"}


@pytest.mark.parametrize("parallel,n_jobs", [(True, None), (True, -1), (False, None)])
def test_fold_features_are_the_arms_fitted_on_the_fold(frame, parallel, n_jobs):
    """Each fold's features are those of a LightTAR (and of the frozen arm) fitted alone on the fold's training part
    and applied to its validation part; the final model is fitted on the chosen arm's features of all rows."""
    X, y, emb = frame
    LOG.clear()
    g = GatedLightTAR(
        Recorder(), lighttar=LightTAR(**CPU), gate_scoring=_more_columns, parallel=parallel, n_jobs=n_jobs
    )
    g.fit(X, y, embeddings=emb)
    splits, k, _ = inner_splits(y, 5, True, 0)
    seen = {(kind, x.shape[1], tuple(x.index)): x for kind, _, x in LOG}
    for a, b in splits[: 5 if parallel else 3]:
        for cfg in (CPU, {**CPU, **FROZEN}):
            lt = LightTAR(**cfg, task="classification")
            A = lt.fit_transform(X.iloc[a], y[a], embeddings=_emb(emb, a))
            B = lt.transform(X.iloc[b], embeddings=_emb(emb, b))
            for kind, ref in (("fit", A), ("ask", B)):
                key = (kind, ref.shape[1], tuple(ref.index))
                if parallel and key not in seen:  # a fit not started when the vote settled
                    continue
                np.testing.assert_array_equal(seen[key].to_numpy(float), ref.to_numpy(float))
    final = LightTAR(**CPU, task="classification").fit_transform(X, y, embeddings=emb)
    assert g.gate_decision_ == "lighttar" and isinstance(g.transformer_, LightTAR) and g.transformer_.lexical
    np.testing.assert_array_equal(LOG[-1][2].to_numpy(float), final.to_numpy(float))
    new = X.iloc[:7]
    np.testing.assert_array_equal(
        g.transform(new, embeddings=_emb(emb, np.arange(7))).to_numpy(float),
        g.transformer_.transform(new, embeddings=_emb(emb, np.arange(7))).to_numpy(float),
    )


def test_frozen_decision_and_predict(frame):
    X, y, emb = frame
    g = GatedLightTAR(LogisticRegression(max_iter=2000), lighttar=LightTAR(**CPU), gate_scoring=_fewer_columns)
    g.fit(X, y, embeddings=emb)
    assert g.gate_decision_ == "frozen" and g.gate_wins_ == 0
    assert not any(getattr(g.transformer_, p) for p in FROZEN)
    new = _emb(emb, np.arange(20))
    F = LightTAR(**{**CPU, **FROZEN}, task="classification").fit_transform(X, y, embeddings=emb)
    ref = LogisticRegression(max_iter=2000).fit(F, y)
    Fn = g.transform(X.iloc[:20], embeddings=new)
    np.testing.assert_allclose(g.predict_proba(X.iloc[:20], embeddings=new), ref.predict_proba(Fn))
    assert list(g.classes_) == [0, 1]
    assert g.score(X.iloc[:20], y[:20], embeddings=new) == ref.score(Fn, y[:20])


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_schedules_agree(frame, task):
    """All at once (default) and one fold after the other (parallel=False, stopping at the settled majority): the same
    decision and the same scores on the folds both scored."""
    X, good, emb = frame
    y = {"binary": (good > 0).astype(int), "multiclass": np.digitize(good, [-1, 1]), "regression": good + 0.0}[task]
    est = Ridge() if task == "regression" else LogisticRegression(max_iter=2000)
    a = GatedLightTAR(est, lighttar=LightTAR(**CPU), n_jobs=-1).fit(X, y, embeddings=emb)
    b = GatedLightTAR(est, lighttar=LightTAR(**CPU), parallel=False).fit(X, y, embeddings=emb)
    assert a.gate_decision_ == b.gate_decision_
    both = ~np.isnan(a.gate_scores_) & ~np.isnan(b.gate_scores_)  # which folds settle the vote first may differ
    np.testing.assert_allclose(a.gate_scores_[both], b.gate_scores_[both], rtol=1e-12)
    assert a.gate_scores_.shape == (5, 2) and min(a.gate_wins_, 5 - a.gate_wins_) <= 2
    assert all((~np.isnan(g.gate_scores_)).all(axis=1).sum() >= 3 for g in (a, b))
    assert a.predict(X.iloc[:5], embeddings=_emb(emb, np.arange(5))).shape == (5,)
    assert set(a.gate_seconds_) == {"encoder", "fits", "gate_predictor", "final_fit"}


@pytest.mark.parametrize("parallel", [True, False])
def test_the_last_folds_run_when_the_first_do_not_settle(frame, parallel):
    """Folds 0-2 split 2-1: the gate runs folds 3 and 4 (a second round when parallel; there fold 4 may settle the vote
    before fold 3 is scored) and LightTAR wins 3 folds."""
    X, y, emb = frame
    splits, _, _ = inner_splits(y, 5, True, 0)
    fold_of = {tuple(X.index[b]): j for j, (_, b) in enumerate(splits)}
    lighttar_wins = {0: True, 1: False, 2: True, 3: False, 4: True}

    def scorer(estimator, Xv, yv):
        estimator.predict_proba(Xv)
        better = Xv.shape[1] > 80  # the LightTAR arm (about 105 columns) and the frozen arm (61)
        return 1.0 if better == lighttar_wins[fold_of[tuple(Xv.index)]] else 0.0

    g = GatedLightTAR(Recorder(), lighttar=LightTAR(**CPU), gate_scoring=scorer, parallel=parallel)
    g.fit(X, y, embeddings=emb)
    scored = (~np.isnan(g.gate_scores_)).all(axis=1)
    assert scored[:3].all() and scored[3:].any() and g.gate_wins_ == 3 and g.gate_decision_ == "lighttar"
    if not parallel:  # in order: fold 3 (a loss) leaves 2-2, fold 4 decides
        assert scored.all() and "settled" not in g.gate_note_


def test_votes():
    v = _Votes(5)
    for j in range(3):
        v.add(j, 0.3, 0.2)
    assert v.settled() == "lighttar"
    v = _Votes(5)
    for j in range(3):
        v.add(j, 0.2, 0.2)  # a tie is not a win
    assert v.settled() == "frozen"
    v = _Votes(4)
    v.add(0, 0.3, 0.2)
    v.add(1, 0.2, 0.3)
    assert v.settled() is None
    v.add(2, np.nan, 0.1)  # an invalid fold: the majority is of the scored folds
    v.add(3, 0.2, 0.3)
    assert v.settled() == "frozen"
    v = _Votes(2)
    v.add(0, np.nan, 0.1)
    v.add(1, 0.1, np.nan)
    assert v.settled() == "lighttar"  # no fold scored: LightTAR


def test_inner_splits():
    y = np.array([0] * 40 + [1] * 3)
    splits, k, note = inner_splits(y, 5, True, 0)
    assert k == 3 and len(splits) == 3 and "minority" in note
    y = np.array([0] * 20 + [1] * 20 + [2])
    splits, k, note = inner_splits(y, 5, True, 0)
    assert k == 5 and all(40 in a and 40 not in b for a, b in splits) and "single-row" in note
    assert sorted(np.concatenate([b for _, b in splits]).tolist()) == list(range(40))
    splits, k, _ = inner_splits(np.arange(30.0), 5, False, 0)
    assert k == 5 and all(len(a) + len(b) == 30 for a, b in splits)
    assert inner_splits(np.array([0, 0, 1]), 5, True, 0)[:2] == ([], 0)


def test_gate_error():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((80, 3))
    y = (X[:, 0] > 0).astype(int)
    m = LogisticRegression().fit(X, y)
    assert gate_error(m, X, y, np.array([0, 1]), None) < 0.05
    y3 = np.digitize(X[:, 0], [-0.5, 0.5])
    m3 = LogisticRegression().fit(X[y3 < 2], y3[y3 < 2])  # a class the training part lacks: probability 0
    err = gate_error(m3, X[y3 < 2], y3[y3 < 2], np.array([0, 1, 2]), None)
    assert np.isfinite(err)
    r = Ridge().fit(X, X[:, 0])
    assert gate_error(r, X, X[:, 0], None, None) == pytest.approx(np.sqrt(np.mean((r.predict(X) - X[:, 0]) ** 2)))
    assert np.isnan(gate_error(m, X[:5], np.zeros(5, int), np.array([0, 1]), None))  # one class: no AUC
    assert gate_error(m, X, y, np.array([0, 1]), "accuracy") == -m.score(X, y)


class FlakyOOM(Recorder):
    """Runs out of GPU memory on its first fits (as beside many others), then works."""

    budget = [0]

    def fit(self, X, y):
        if FlakyOOM.budget[0] > 0:
            FlakyOOM.budget[0] -= 1
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return super().fit(X, y)


def test_out_of_memory_fits_run_again(frame):
    X, y, emb = frame
    ref = GatedLightTAR(Recorder(), lighttar=LightTAR(**CPU), gate_scoring=_more_columns).fit(X, y, embeddings=emb)
    FlakyOOM.budget[0] = 4
    g = GatedLightTAR(Recorder(), gate_predictor=FlakyOOM(), lighttar=LightTAR(**CPU), gate_scoring=_more_columns)
    g.fit(X, y, embeddings=emb)
    assert FlakyOOM.budget[0] == 0 and g.gate_decision_ == ref.gate_decision_ == "lighttar"


def test_no_gate_possible(frame):
    X, _, emb = frame
    y = np.zeros(N, int)
    y[:1] = 1  # one row of the second class: no fold can hold both classes
    with pytest.warns(UserWarning, match="no inner fold"):
        g = GatedLightTAR(LogisticRegression(), lighttar=LightTAR(**CPU)).fit(X, y, embeddings=emb)
    assert g.gate_decision_ == "lighttar" and g.gate_scores_.shape == (0, 2) and "no gate" in g.gate_note_


def test_parameters_and_errors(frame):
    X, y, emb = frame
    g = GatedLightTAR(LogisticRegression(), lighttar=LightTAR(**CPU))
    assert list(GatedLightTAR(Ridge()).get_params(deep=False)) == sorted(
        ["estimator", "gate_predictor", "lighttar", "gate_cv", "gate_scoring", "parallel", "n_jobs", "random_state"]
    )
    assert g.get_params()["lighttar__pls"] is False and clone(g).lighttar.attention is False
    assert is_classifier(g) and is_regressor(GatedLightTAR(Ridge())) and not is_classifier(GatedLightTAR(Ridge()))
    assert hasattr(g, "predict_proba") and not hasattr(GatedLightTAR(Ridge()), "predict_proba")
    for bad, err in ((dict(n_jobs=0), ValueError), (dict(gate_cv=1), ValueError), (dict(lighttar="x"), TypeError)):
        with pytest.raises(err):
            GatedLightTAR(LogisticRegression(), **bad).fit(X, y, embeddings=emb)
    with pytest.raises(TypeError):
        g.fit(X.to_numpy(), y)
    with pytest.raises(RuntimeError, match="not fitted"):
        GatedLightTAR(LogisticRegression()).predict(X)


@needs_encoder
def test_with_the_encoder():
    """The real encoder and every group: one encoder pass, the attention of the six fits trained together; both
    schedules decide alike, and the fold features match standalone fits up to the attention's float rounding."""
    X, good = table(200)
    X = X.drop(columns=["color"])
    y = (good > 0).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = GatedLightTAR(LogisticRegression(max_iter=2000), lighttar=LightTAR(columns=COLS)).fit(X, y)
        b = GatedLightTAR(LogisticRegression(max_iter=2000), lighttar=LightTAR(columns=COLS), parallel=False).fit(X, y)
    assert a.gate_decision_ == b.gate_decision_
    both = ~np.isnan(b.gate_scores_)
    np.testing.assert_allclose(a.gate_scores_[both], b.gate_scores_[both], atol=1e-3)
    assert a.predict(X.iloc[:9]).shape == (9,)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_gate_on_a_gpu_in_a_fresh_process():
    """torch loads its CUDA linear-algebra library on the first such call, and two threads making it at once fail; in a
    fresh process the gate's fits would make it at the same time, each solving its ridge in a thread of its own."""
    code = f"""
import sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from sklearn.linear_model import LogisticRegression
from conftest import table, unit_rows
from lighttar import GatedLightTAR, LightTAR
X, good = table(600)
emb = {{"review": unit_rows(600, seed=0), "title": unit_rows(600, seed=100)}}
lt = LightTAR(columns=["review", "title"], attention=False, pls=False, device="cuda")
gate = GatedLightTAR(LogisticRegression(max_iter=2000), lighttar=lt)
print(gate.fit(X.drop(columns=["color"]), (good > 0).astype(int), embeddings=emb).gate_decision_)
"""
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
