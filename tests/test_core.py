"""The projection behind the pls part: equal to a dense numpy reference, and its eigen decompositions survive a
failing LAPACK driver."""

import pickle

import numpy as np
import pytest

from _reference import ReferenceLightTAR
from conftest import align, make_layers, targets
from lighttar._core import (
    _REF_SEED,
    LightTARProjection,
    _eigh,
    _moment_sums,
    _split_layers,
    _top_eigvec_lanczos,
    raw_target,
)

TASKS = ["regression", "binary", "multiclass"]


def _proj(is_cls, **kw):
    return LightTARProjection(task="classification" if is_cls else "regression", **kw)


def _rel(R, P):
    return align(R, P) / np.abs(R).max()


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("m", [60.0, 0.0])
def test_matches_reference_up_to_sign(data, task, m):
    X, T = data
    y, is_cls = T[task]
    R = ReferenceLightTAR(y, is_cls, m=m).fit(X).transform(X)
    P = _proj(is_cls, n_anchor=30, m=m).fit(X, y).transform(X)
    assert P.shape == (len(X), 35) and P.dtype == np.float32
    assert _rel(R, P) <= 1e-5


def test_out_of_sample_and_signs(data):
    X, T = data
    y, _ = T["binary"]
    R = ReferenceLightTAR(y[:1000], True).fit(X[:1000]).transform(X[1000:])
    est = _proj(True, n_anchor=30).fit(X[:1000], y[:1000])
    assert _rel(R, est.transform(X[1000:])) <= 1e-5
    ref = np.random.default_rng(_REF_SEED).standard_normal(est.n_features_in_)
    assert (ref[: est.layer_dims_[0]] @ est.anchor_components_[: est.layer_dims_[0]] > 0).all()
    assert (ref @ est.x_weights_ > 0).all()


@pytest.mark.parametrize("task", TASKS)
def test_fit_from_sums_equals_fit(data, task):
    """The pls part fits from summed moments of the folds; that equals fitting on the rows."""
    X, T = data
    y, is_cls = T[task]
    mats, dims = _split_layers(X)
    Yraw, classes = raw_target(y, is_cls)
    A = sum(_moment_sums([m[i::3] for m in mats], Yraw[i::3]) for i in range(3))
    a = _proj(is_cls, n_supervised=6).fit(X, y).transform(X)
    b = _proj(is_cls, n_supervised=6)._fit_from_sums(A, dims, classes if is_cls else None).transform(X)
    assert a.shape == (len(X), 6) and np.abs(a - b).max() <= 1e-5 * np.abs(a).max()


def test_first_directions_do_not_depend_on_their_number(data):
    X, T = data
    y, _ = T["regression"]
    a = _proj(False, n_supervised=4).fit(X, y).transform(X)
    b = _proj(False, n_supervised=10).fit(X, y).transform(X)
    assert np.abs(a - b[:, :4]).max() <= 1e-6 * np.abs(a).max()


def test_degenerate_rows_give_fewer_directions():
    X, _ = make_layers(n=20, seed=4)
    Xd = X[np.arange(8) % 2]  # 8 rows, 2 distinct state vectors
    y = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    est = _proj(True, n_supervised=5).fit(Xd, y)
    assert est.n_supervised_ == 1 and np.isfinite(est.transform(X)).all()


def test_lanczos_top_eigvec():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((300, 300))
    M = A @ A.T
    w, ok = _top_eigvec_lanczos(M.__matmul__, rng.standard_normal(300), tol=1e-14)
    v = np.linalg.eigh(M)[1][:, -1]
    assert ok and min(np.abs(w - v).max(), np.abs(w + v).max()) < 1e-9


def test_eigh_is_numpys_when_numpy_works():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((40, 40))
    A = A + A.T
    for got, want in zip(_eigh(A), np.linalg.eigh(A)):
        np.testing.assert_array_equal(got, want)


def test_fit_survives_a_failing_eigh(monkeypatch, caplog):
    X, Z = make_layers(n=300, seed=1)
    y = targets(Z, seed=1)["regression"][0]
    want = _proj(False, n_anchor=5, n_supervised=4).fit(X, y).transform(X)

    def fails(*a, **k):
        raise np.linalg.LinAlgError("Eigenvalues did not converge")

    monkeypatch.setattr(np.linalg, "eigh", fails)
    with caplog.at_level("WARNING", logger="lighttar._core"):
        got = _proj(False, n_anchor=5, n_supervised=4).fit(X, y).transform(X)
    assert got.shape == want.shape and np.abs(got - want).max() <= 1e-5
    assert "scipy driver" in caplog.text


def test_non_finite_still_raises(monkeypatch):
    def fails(*a, **k):
        raise np.linalg.LinAlgError("Eigenvalues did not converge")

    monkeypatch.setattr(np.linalg, "eigh", fails)
    with pytest.raises(np.linalg.LinAlgError, match="non-finite"):
        _eigh(np.array([[1.0, np.nan], [np.nan, 1.0]]))


def test_errors_and_pickle(data):
    X, T = data
    y, _ = T["binary"]
    with pytest.raises(ValueError):
        LightTARProjection(task="auto")
    with pytest.raises(ValueError):
        _proj(True, n_anchor=10_000).fit(X, y)
    with pytest.raises(ValueError):
        _proj(True).fit(X, y[:-1])
    with pytest.raises(RuntimeError):
        _proj(True).transform(X)
    est = _proj(True).fit(X, y)
    with pytest.raises(ValueError):
        est.transform(X[:, :1])
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(est)).transform(X), est.transform(X))
