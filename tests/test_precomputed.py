"""Precomputed encoder states (``layer_states`` and ``PrecomputedEncoder``) and the layers the parts read, as depths
relative to the encoder. With both layers of every column given and the attention off, LightTAR must not read an
encoder at all: these tests run with every way of reading one refused."""

import copy
import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from conftest import table, unit_rows
from lighttar import LightTAR, PrecomputedEncoder, _featurizer
from lighttar import _encoder as enc
from lighttar._featurizer import PARTS, Featurizer
from lighttar._layers import resolve_layer
from lighttar._precomputed import cell_keys

COLS = ["review", "title"]
NO_ATTENTION = dict(attention=False, device="cpu")


@pytest.fixture
def no_encoder(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("an encoder was read")

    monkeypatch.setattr(_featurizer, "n_layers", refuse)
    monkeypatch.setattr(enc.FrozenEncoder, "load", refuse)


def _vectors(X, cols=COLS, layers=2, width=48):
    """{column: {cell: (layers, width)}}: one vector per distinct cell, as an encoder gives."""
    out = {}
    for j, col in enumerate(cols):
        keys = sorted(set(cell_keys(X[col].tolist())))
        last, middle = unit_rows(len(keys), width, seed=j), unit_rows(len(keys), width, seed=j + 50)
        out[col] = {k: np.stack([last[i], middle[i]])[:layers] for i, k in enumerate(keys)}
    return out


def _states(X, vectors):
    """layer_states with the same vectors, row by row."""
    return {col: np.stack([table[k] for k in cell_keys(X[col].tolist())]) for col, table in vectors.items()}


@pytest.fixture(scope="module")
def frame():
    X, good = table(160)
    X.loc[3, "title"] = None  # a missing cell: its key is "Unknown Value"
    return X, (good > 0).astype(int)


@pytest.mark.parametrize(
    "spec,n,layer",
    [(0.5, 12, 6), (0.5, 24, 12), (2 / 3, 12, 8), (2 / 3, 24, 16), (2 / 3, 6, 4), (1.0, 12, 12), (8, 12, 8)]
    + [(8, 24, 8), (-1, 12, 12), (-12, 12, 1)],
)
def test_resolve_layer(spec, n, layer):
    assert resolve_layer(spec, n) == layer


@pytest.mark.parametrize("spec,error", [(0, ValueError), (13, ValueError), (-13, ValueError), (1.5, ValueError)])
def test_resolve_layer_errors(spec, error):
    with pytest.raises(error):
        resolve_layer(spec, 12)
    with pytest.raises(TypeError):
        resolve_layer(True, 12)
    with pytest.raises(TypeError):
        resolve_layer("8", 12)


@pytest.mark.parametrize("n,want", [(12, (8, 6, 12)), (24, (16, 12, 24)), (6, (4, 3, 6))])
def test_layers_follow_the_encoder_depth(monkeypatch, n, want):
    monkeypatch.setattr(_featurizer, "n_layers", lambda name: n)
    assert Featurizer(["a"], PARTS).resolved_layers() == want
    assert Featurizer(["a"], PARTS, attention_layer=3).resolved_layers() == (3, *want[1:])
    assert Featurizer(["a"], ("pls",)).resolved_layers() == (None, *want[1:])


def test_attention_layer_is_checked_before_any_work(frame, no_encoder):
    X, y = frame
    with pytest.raises(ValueError, match="relative"):
        LightTAR(columns=COLS, attention_layer=1.5).fit(X, y)
    with pytest.raises(TypeError):
        LightTAR(columns=COLS, attention_layer=True).fit(X, y)


def test_layer_states_and_precomputed_encoder_agree_without_an_encoder(frame, no_encoder):
    X, y = frame
    vectors = _vectors(X)
    lt = LightTAR(columns=COLS, **NO_ATTENTION)
    Z = lt.fit_transform(X.iloc[:120], y[:120], layer_states=_states(X.iloc[:120], vectors))
    Z_new = lt.transform(X.iloc[120:], layer_states=_states(X.iloc[120:], vectors))
    assert set(lt.diagnostics()["pls_directions"]) == set(COLS) and "review__lexical_0" in Z.columns
    pe = LightTAR(columns=COLS, encoder=PrecomputedEncoder(vectors), **NO_ATTENTION)
    np.testing.assert_array_equal(pe.fit_transform(X.iloc[:120], y[:120]).to_numpy(), Z.to_numpy())
    np.testing.assert_array_equal(pe.transform(X.iloc[120:]).to_numpy(), Z_new.to_numpy())
    assert list(pe.get_feature_names_out()) == list(Z.columns)


def test_precomputed_encoder_in_a_pipeline(frame, no_encoder):
    """transform needs no arguments, so Pipeline.predict works; the encoder's table is shared by clones and copies."""
    X, y = frame
    X = X[COLS + ["stars"]]
    vectors = _vectors(X)
    pe = PrecomputedEncoder(vectors)
    model = make_pipeline(LightTAR(columns=COLS, encoder=pe, **NO_ATTENTION), LogisticRegression(max_iter=1000))
    assert model.fit(X.iloc[:120], y[:120]).predict(X.iloc[120:]).shape == (40,)
    assert clone(model).steps[0][1].encoder.vectors is vectors and copy.deepcopy(pe).vectors is vectors
    assert pickle.loads(pickle.dumps(pe)).vectors.keys() == vectors.keys()
    assert repr(pe) == "PrecomputedEncoder(<2 entries>, fallback=False)"


def test_one_table_for_all_columns_and_the_last_layer_alone(frame, no_encoder):
    X, y = frame
    vectors = _vectors(X, layers=1)
    shared = {k: v[0] for table in vectors.values() for k, v in table.items()}  # (width,) vectors, one table
    off = dict(pls=False, **NO_ATTENTION)
    Z = LightTAR(columns=COLS, encoder=PrecomputedEncoder(shared), **off).fit_transform(X, y)
    emb = {col: np.stack([shared[k] for k in cell_keys(X[col].tolist())]) for col in COLS}
    np.testing.assert_array_equal(Z.to_numpy(), LightTAR(columns=COLS, **off).fit_transform(X, y, emb).to_numpy())


def test_precomputed_errors(frame, no_encoder):
    X, y = frame
    vectors = _vectors(X)
    gone = dict(vectors, review=dict(list(vectors["review"].items())[1:]))
    with pytest.raises(KeyError, match=r"\d+ cells of column 'review' have no precomputed vector"):
        LightTAR(columns=COLS, encoder=PrecomputedEncoder(gone), **NO_ATTENTION).fit(X, y)
    mixed = dict(vectors, review={**vectors["review"], next(iter(vectors["review"])): np.zeros(48)})
    with pytest.raises(ValueError, match="differ in shape"):
        LightTAR(columns=COLS, encoder=PrecomputedEncoder(mixed), **NO_ATTENTION).fit(X, y)
    with pytest.raises(TypeError, match="PrecomputedEncoder"):
        LightTAR(columns=COLS, encoder="intfloat/e5-small-v2").fit(X, y)
    states = _states(X, vectors)
    with pytest.raises(ValueError, match="not both"):
        LightTAR(columns=COLS, **NO_ATTENTION).fit(
            X, y, embeddings={"review": states["review"][:, 0]}, layer_states=states
        )
    with pytest.raises(ValueError, match="layer_states"):
        LightTAR(columns=COLS, **NO_ATTENTION).fit(X, y, layer_states={c: s[:, :, :, None] for c, s in states.items()})


def test_columns_auto(frame, no_encoder):
    X, y = frame
    states = _states(X, _vectors(X))
    off = dict(pls=False, **NO_ATTENTION)
    auto = LightTAR(**off)
    assert auto.get_params()["columns"] == "auto"
    Z = auto.fit_transform(X, y, layer_states=states)
    assert auto.text_columns_ == COLS
    np.testing.assert_array_equal(Z.to_numpy(), LightTAR(columns=None, **off).fit_transform(X, y, layer_states=states))
    with pytest.raises(ValueError, match="auto"):
        LightTAR(columns="review", **off).fit(X, y, layer_states=states)
