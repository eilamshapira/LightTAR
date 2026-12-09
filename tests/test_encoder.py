"""Tests that run the frozen encoder (e5-small; set LIGHTTAR_TEST_ENCODER=1): the stored token states, the attention
and pls groups, and the parallel run, all on the CPU."""

import numpy as np
import pytest
import torch

from conftest import needs_encoder, table
from lighttar import LightTAR
from lighttar import _encoder as enc
from lighttar._featurizer import PARTS, Featurizer, Rows

pytestmark = needs_encoder
CPU = torch.device("cpu")
WORDS = ["great", "awful", "fine", "broken", "lovely", "cheap", "sturdy", "noisy", "red", "blue", "costs", "$12"]


def _strings(n, seed):
    rng = np.random.default_rng(seed)
    return sorted(
        {
            "passage: a: " + " ".join(rng.choice(WORDS, int(k))) + f" {rng.integers(1, 999)}"
            for k in rng.integers(1, 9, n)
        }
    )


def test_own_embeddings_do_not_depend_on_the_groups():
    """The package's own sentence embeddings are the same whether they come from the attention's encoder pass, the
    PLS's or a pass of their own (the PCA columns, read from them, agree bit for bit)."""
    X, good = table(160)
    y = (good > 0).astype(int)
    off = dict(lexical=False, neighbors=False, numeracy=False)
    configs = [dict(), dict(attention=False), dict(attention=False, pls=False)]
    pcas = []
    for cfg in configs:
        Z = LightTAR(columns=["review", "title"], device="cpu", **{**off, **cfg}).fit_transform(X, y)
        pcas.append(Z[[c for c in Z.columns if "__pca_" in c]].to_numpy())
    assert all(np.array_equal(pcas[0], p) for p in pcas[1:])


def test_token_states_match_the_full_model():
    """The token states of the cut encoder equal the full model's hidden states, text by text, whatever ran before."""
    tok, full = enc.FrozenEncoder(enc.MODEL_NAME, CPU).load()
    for call, strings in enumerate((_strings(30, 0), _strings(30, 1), _strings(30, 0))):  # repeated, interleaved calls
        out = enc.encode(strings, enc.MODEL_NAME, CPU, token_layer=8, max_tokens=256, pool_layers=(6,))
        (flat, off), pooled = out.tokens, out.pooled
        with torch.no_grad():
            for i, s in enumerate(strings):
                a = tok([s], truncation=True, max_length=enc.MAX_LENGTH, return_tensors="pt")
                hs = full(input_ids=a["input_ids"], attention_mask=a["attention_mask"], output_hidden_states=True)
                hs = hs.hidden_states
                want = hs[8][0, : off[i + 1] - off[i]].half().float().numpy()
                assert np.abs(flat[off[i] : off[i + 1]].astype(np.float32) - want).max() < 1e-2, (call, i)
                assert np.abs(pooled[6][i] - hs[6][0].mean(0).numpy()).max() < 1e-4, (call, i)


def _rows(n, seed, width=16):
    rng = np.random.default_rng(seed)
    texts = {
        "a": [" ".join(rng.choice(WORDS, 4)) + f" {rng.integers(1, 999)}" for _ in range(n)],
        "b": [" ".join(rng.choice(WORDS, 2)) for _ in range(n)],
    }
    E = {}
    for c in ("a", "b"):
        m = rng.normal(size=(n, width))
        E[c] = (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)
    return Rows(["a", "b"], texts, E), rng


def _run(parallel, parts, task):
    rows, rng = _rows(160, 0)
    new, _ = _rows(25, 9)
    y = rng.integers(0, 2 if task == "bin" else 4, 160) if task != "reg" else rng.lognormal(size=160)
    fz = Featurizer(["a", "b"], parts, task != "reg", device=CPU, parallel=parallel)
    return fz.fit_transform(rows, y), fz.transform(new), fz


@pytest.mark.parametrize("parts", [PARTS, ("lexical", "numeracy", "attention"), ("lexical", "neighbors", "pls")])
@pytest.mark.parametrize("task", ["bin", "reg"])
def test_parallel_same_columns(parts, task):
    """The parallel run gives the same columns as the sequential one, bit for bit on the CPU."""
    seq_tr, seq_new, fs = _run(False, parts, task)
    par_tr, par_new, fp = _run(True, parts, task)
    assert fp.how.get("lexical_numeracy") == "forked", fp.how
    for col in ("a", "b"):
        for A, B in ((seq_tr[col], par_tr[col]), (seq_new[col], par_new[col])):
            assert list(A.columns) == list(B.columns)
            assert np.array_equal(A.to_numpy(float), B.to_numpy(float), equal_nan=True), (parts, col)
    if "pls" in parts:
        assert fs.fitted["pls"].counts == fp.fitted["pls"].counts


def test_default_groups():
    X, good = table(160)
    lt = LightTAR(columns=["review", "title"], device="cpu")
    Z = lt.fit_transform(X.iloc[:120], good[:120] + 0.5)
    names = set(Z.columns)
    want = {"review__pca_0", "review__lexical_0", "review__neighbors_all_0", "review__numeracy_n_words"}
    assert want | {"review__attention_0"} <= names
    d = lt.diagnostics()
    assert d["attention_layer"] == 8 and set(d["pls_directions"]) == {"review", "title"}
    assert sum("__pls_" in c for c in names) == sum(d["pls_directions"].values())
    assert lt.transform(X.iloc[120:]).shape == (40, Z.shape[1])


def test_attention_and_pls_alone_and_other_layer():
    X, good = table(160)
    y = (good > 0).astype(int)
    off = dict(lexical=False, neighbors=False, numeracy=False)
    lt = LightTAR(columns=["review", "title"], attention_layer=6, device="cpu", **off)
    Z = lt.fit_transform(X.iloc[:120], y[:120])
    assert {"review__pca_0", "review__attention_0"} <= set(Z.columns)
    assert lt.transform(X.iloc[120:]).shape == (40, Z.shape[1])
    assert lt.diagnostics()["attention_layer"] == 6 and "pls_directions" in lt.diagnostics()
    relative = LightTAR(columns=["review", "title"], attention_layer=0.5, device="cpu", **off)  # 6 of 12 layers
    np.testing.assert_array_equal(relative.fit_transform(X.iloc[:120], y[:120]).to_numpy(), Z.to_numpy())
    low = LightTAR(columns=["review"], attention_layer=4, device="cpu", **off)  # below the middle layer pls reads
    assert low.fit(X.iloc[:120], y[:120]).diagnostics()["attention_layer"] == 4
    with pytest.raises(ValueError, match="out of range"):
        LightTAR(columns=["review"], attention_layer=13, device="cpu", **off).fit(X.iloc[:120], y[:120])
    only_pls = LightTAR(columns=["review"], attention=False, device="cpu", **off)
    Zp = only_pls.fit_transform(X.iloc[:120], y[:120])
    k = only_pls.diagnostics()["pls_directions"]["review"]
    assert [c for c in Zp.columns if "__pls_" in c] == [f"review__pls_{j}" for j in range(k)]


def test_precomputed_encoder_with_the_encoders_own_states():
    """Vectors from the package's own encoder pass give the features of a run that encodes; the fallback encodes the
    cells without a vector."""
    from lighttar import PrecomputedEncoder

    X, good = table(160)
    y = (good > 0).astype(int)
    vectors = {}
    for col in ("review", "title"):
        uniq = sorted(set(X[col]))
        out = enc.encode([enc.passage(col, u) for u in uniq], enc.MODEL_NAME, CPU, pool_layers=(6, 12))
        last = enc.l2_normalised(out.pooled[12])
        vectors[col] = {u: np.stack([last[i], out.pooled[6][i]]) for i, u in enumerate(uniq)}
    kw = dict(columns=["review", "title"], attention=False, device="cpu")
    own = LightTAR(**kw)
    Z = own.fit_transform(X.iloc[:120], y[:120])
    cached = LightTAR(encoder=PrecomputedEncoder(vectors), **kw)
    np.testing.assert_array_equal(cached.fit_transform(X.iloc[:120], y[:120]).to_numpy(), Z.to_numpy())
    np.testing.assert_array_equal(cached.transform(X.iloc[120:]).to_numpy(), own.transform(X.iloc[120:]).to_numpy())
    half = {col: dict(list(v.items())[::2]) for col, v in vectors.items()}
    with pytest.raises(KeyError):
        LightTAR(encoder=PrecomputedEncoder(half), **kw).fit(X.iloc[:120], y[:120])
    filled = LightTAR(encoder=PrecomputedEncoder(half, fallback=True), **kw).fit_transform(X.iloc[:120], y[:120])
    pca = [c for c in Z.columns if "__pca_" in c]
    np.testing.assert_allclose(filled[pca].to_numpy(), Z[pca].to_numpy(), atol=1e-4)
