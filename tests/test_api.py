"""The public LightTAR: switches, column names, out-of-fold vs transform, all groups off, column detection. These
tests pass precomputed embeddings, so they run on the CPU without the encoder (the attention and pls groups, which
read encoder layers, are tested in test_encoder.py)."""

import pickle
import re
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import lighttar
from conftest import table, unit_rows
from lighttar import LightTAR, detect_text_columns

COLS = ["review", "title"]
NO_ENCODER = dict(attention=False, pls=False, device="cpu")


def _emb(n, seed=0):
    return {"review": unit_rows(n, seed=seed), "title": unit_rows(n, seed=seed + 100)}


@pytest.fixture(scope="module")
def frame():
    X, good = table(160)
    return X, (good > 0).astype(int), _emb(160)


def _split(X, y, emb, n=120):
    return X.iloc[:n], y[:n], {c: e[:n] for c, e in emb.items()}, X.iloc[n:], {c: e[n:] for c, e in emb.items()}


def test_public_surface():
    assert sorted(lighttar.__all__) == [
        "GatedLightTAR",
        "LightTAR",
        "PrecomputedEncoder",
        "__version__",
        "detect_image_columns",
        "detect_text_columns",
    ]
    assert re.fullmatch(r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?", lighttar.__version__)
    assert list(LightTAR().get_params()) == sorted(
        ["columns", "lexical", "neighbors", "numeracy", "attention", "pls", "n_pca", "task", "attention_layer"]
        + ["neighbors_k", "model_name", "device", "random_state", "parallel", "image_model_name", "image_folder"]
        + ["encoder"]
    )
    p = LightTAR().get_params()
    assert all(p[g] is True for g in ("lexical", "neighbors", "numeracy", "attention", "pls"))
    assert (p["columns"], p["n_pca"], p["task"], p["attention_layer"], p["neighbors_k"], p["encoder"]) == (
        "auto",
        30,
        "auto",
        2 / 3,
        "cbrt",
        None,
    )
    assert (p["model_name"], p["random_state"], p["parallel"]) == ("intfloat/e5-small-v2", 42, True)
    assert (p["image_model_name"], p["image_folder"]) == ("facebook/dinov3-vits16-pretrain-lvd1689m", None)


def test_import_does_not_load_torch():
    code = (
        "import sys, lighttar; print(','.join(m for m in sys.modules if m.split('.')[0] in ('torch', 'transformers')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "", f"`import lighttar` imported: {out}"


@pytest.mark.parametrize("parallel", [True, False])
def test_switches_choose_the_groups(frame, parallel):
    X, y, emb = frame
    groups = {
        "lexical": "review__lexical_0",
        "neighbors": "review__neighbors_0",
        "numeracy": "review__numeracy_n_words",
    }
    for on in groups:
        lt = LightTAR(columns=COLS, **NO_ENCODER, parallel=parallel, **{g: g == on for g in groups})
        Z = lt.fit_transform(X, y, embeddings=emb)
        for g, col in groups.items():
            assert (col in Z.columns) == (g == on), (on, g)
        assert "review__pca_0" in Z.columns and "title__pca_29" in Z.columns
        assert not any(re.search(r"__(attention|pls)_", c) for c in Z.columns)


def test_column_names_and_order(frame):
    X, y, emb = frame
    lt = LightTAR(columns=["title", "review"], **NO_ENCODER)
    Z = lt.fit_transform(X, y, embeddings=emb)
    assert list(Z.columns[:2]) == ["color", "stars"]  # other columns first, unchanged
    assert Z.columns[2] == "review__pca_0" and lt.columns_ == ["review", "title"]  # text columns in sorted order
    assert "review__lexical_0" in Z.columns and "review__neighbors_all_0" in Z.columns
    assert "title__numeracy_is_empty" in Z.columns and "title__lexical_0" not in Z.columns  # lexical: one joint block
    assert list(lt.get_feature_names_out()) == list(Z.columns)
    assert (Z["color"] == X["color"]).all() and np.array_equal(Z["stars"], X["stars"])
    assert len(Z) == len(X) and (Z.index == X.index).all()


def test_train_rows_are_out_of_fold(frame):
    """fit_transform gives the training rows out-of-fold features; transform on the same rows does not."""
    X, y, emb = frame
    lt = LightTAR(columns=COLS, numeracy=False, **NO_ENCODER)
    oof = lt.fit_transform(X, y, embeddings=emb)
    again = lt.transform(X, embeddings=emb)
    assert list(again.columns) == list(oof.columns)
    pca = [c for c in oof.columns if "__pca_" in c]
    np.testing.assert_allclose(oof[pca], again[pca], atol=1e-6)
    for col in ("review__lexical_0", "review__neighbors_0"):
        assert np.abs(oof[col] - again[col]).max() > 1e-3, col
    y_hat = (again["review__lexical_0"] > 0.5).astype(int)
    assert (y_hat == y).mean() > ((oof["review__lexical_0"] > 0.5).astype(int) == y).mean()  # in-sample looks better


def test_fit_then_transform_on_new_rows(frame):
    X, y, emb = frame
    X_tr, y_tr, e_tr, X_new, e_new = _split(X, y, emb)
    lt = LightTAR(columns=COLS, **NO_ENCODER)
    Z = lt.fit_transform(X_tr, y_tr, embeddings=e_tr)
    Z_new = lt.transform(X_new, embeddings=e_new)
    assert list(Z_new.columns) == list(Z.columns) and len(Z_new) == 40
    assert not Z.isna().any().any() and not Z_new.isna().any().any()  # numeracy gaps filled with training medians
    assert lt.fit(X_tr, y_tr, embeddings=e_tr) is lt


def test_a_feature_no_training_row_has_is_zero(frame):
    """No title has a year: that feature is 0 and has no training median (pandas silences the warning of an all-missing
    median with catch_warnings, which leaks when fits run in threads, as in GatedLightTAR)."""
    X, y, emb = frame
    lt = LightTAR(columns=COLS, **NO_ENCODER)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        Z = lt.fit_transform(X, y, embeddings=emb)
    assert (Z["title__numeracy_max_year"] == 0).all()
    assert not any(name.endswith("max_year") for name in lt.medians_["title"].index)


def test_all_off_is_the_pca_of_each_embedding(frame):
    X, y, emb = frame
    lt = LightTAR(columns=COLS, lexical=False, neighbors=False, numeracy=False, attention=False, pls=False)
    Z = lt.fit_transform(X, y, embeddings=emb)
    assert list(Z.columns) == ["color", "stars"] + [f"{c}__pca_{i}" for c in COLS for i in range(30)]
    for c in COLS:
        want = make_pipeline(StandardScaler(), PCA(n_components=30, random_state=42)).fit(emb[c]).transform(emb[c])
        np.testing.assert_allclose(Z[[f"{c}__pca_{i}" for i in range(30)]].to_numpy(), want, atol=1e-6)
    np.testing.assert_allclose(
        lt.transform(X, embeddings=emb).iloc[:, 2:].to_numpy(), Z.iloc[:, 2:].to_numpy(), atol=1e-6
    )
    assert lt.diagnostics() == {"parallel": True}
    none = LightTAR(columns=COLS, lexical=False, neighbors=False, numeracy=False, attention=False, pls=False, n_pca=0)
    assert list(none.fit_transform(X, y).columns) == ["color", "stars"]


def test_auto_column_detection(frame):
    X, y, emb = frame
    assert detect_text_columns(X) == ["review", "title"]
    lt = LightTAR(**NO_ENCODER, neighbors=False)
    Z = lt.fit_transform(X, y, embeddings=emb)
    assert lt.columns_ == ["review", "title"] and "color" in Z.columns
    with pytest.raises(ValueError, match="no text or image columns"):
        LightTAR(**NO_ENCODER).fit_transform(X[["color", "stars"]], y)


@pytest.mark.parametrize("kind", ["binary", "multiclass", "many_classes", "regression"])
def test_tasks(kind):
    X, good = table(200, seed=1)
    rng = np.random.default_rng(0)
    y = {
        "binary": (good > 0).astype(int),
        "multiclass": np.clip(good, -1, 1).astype(str),
        "many_classes": np.array([f"c{v}" for v in rng.integers(0, 12, 200)]),
        "regression": good + rng.random(200),
    }[kind]
    lt = LightTAR(columns=COLS, **NO_ENCODER)
    Z = lt.fit_transform(X, y, embeddings=_emb(200))
    n_out = {"binary": 1, "multiclass": 2, "many_classes": 12, "regression": 1}[kind]  # 12 = top-10 + max + entropy
    assert sum(c.startswith("review__lexical_") for c in Z.columns) == n_out
    assert lt.is_classification_ == (kind != "regression")
    if kind == "multiclass":  # more than two classes: the neighbours read the joint view only
        assert "review__neighbors_0" not in Z.columns and "review__neighbors_all_1" in Z.columns


def test_pipeline_clone_and_pickle(frame):
    X, y, emb = frame
    pipe = make_pipeline(
        LightTAR(columns=COLS, n_pca=0, neighbors=False, **{k: v for k, v in NO_ENCODER.items()}),
        LogisticRegression(max_iter=500),
    )
    X_num = X.copy()
    X_num["color"] = X_num["color"].map({"red": 0, "green": 1, "blue": 2})
    pipe.fit(X_num.iloc[:120], y[:120])
    p = pipe.predict_proba(X_num.iloc[120:])
    assert p.shape == (40, 2)
    again = pickle.loads(pickle.dumps(pipe))
    np.testing.assert_allclose(again.predict_proba(X_num.iloc[120:]), p)
    assert clone(pipe[0]).get_params() == pipe[0].get_params()


def test_errors(frame):
    X, y, emb = frame
    lt = LightTAR(columns=COLS, **NO_ENCODER)
    with pytest.raises(ValueError, match="labels"):
        lt.fit_transform(X)
    with pytest.raises(TypeError):
        lt.fit_transform(X.to_numpy(), y)
    with pytest.raises(KeyError):
        LightTAR(columns=["review", "body"], **NO_ENCODER).fit_transform(X, y, embeddings=emb)
    with pytest.raises(ValueError, match="task"):
        LightTAR(columns=COLS, task="ranking", **NO_ENCODER).fit_transform(X, y, embeddings=emb)
    with pytest.raises(ValueError, match="neighbors_k"):
        LightTAR(columns=COLS, neighbors_k="sqrt", **NO_ENCODER).fit_transform(X, y, embeddings=emb)
    with pytest.raises(ValueError, match="embeddings"):
        lt.fit_transform(X, y, embeddings={"review": emb["review"][:10], "title": emb["title"]})
    with pytest.raises(RuntimeError, match="not fitted"):
        LightTAR().transform(X)
    with pytest.raises(ValueError, match="rows"):
        lt.fit_transform(X, y[:-1], embeddings=emb)


def test_fixed_neighbour_count(frame):
    X, y, emb = frame
    a = LightTAR(columns=COLS, neighbors_k=7, lexical=False, numeracy=False, **NO_ENCODER)
    b = LightTAR(columns=COLS, lexical=False, numeracy=False, **NO_ENCODER)  # cbrt(160) = 5
    za, zb = a.fit_transform(X, y, embeddings=emb), b.fit_transform(X, y, embeddings=emb)
    nbr = [c for c in za.columns if "__neighbors_" in c]
    assert list(za.columns) == list(zb.columns) and np.abs(za[nbr].to_numpy() - zb[nbr].to_numpy()).max() > 1e-6
    assert a.featurizer_.fitted["neighbors"].k == 7 and b.featurizer_.fitted["neighbors"].k == 5


def test_text_cells_are_strings():
    """Missing cells become the string 'nan' (pandas' str of NaN), as in the reference implementation."""
    X, good = table(150, seed=3)
    X.loc[::10, "review"] = np.nan
    lt = LightTAR(columns=["review"], lexical=False, neighbors=False, **NO_ENCODER)
    Z = lt.fit_transform(X, (good > 0).astype(int), embeddings={"review": unit_rows(150)})
    assert (Z.loc[::10, "review__numeracy_is_empty"] == 1.0).all()
    assert pd.api.types.is_float_dtype(Z["review__numeracy_n_chars"])
