"""The parts on their own: the chunked TF-IDF and numeracy equal the plain ones, the kernel ridge is sklearn's exact
Ridge (its systems solved to float64 accuracy from a float32 factor), the adaptive PLS count through one factoring
per fold equals refitting the read-out for every count, and an attention head trained in a stack with the other fold
heads is the one trained alone."""

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

import lighttar._parallel as parallel
import lighttar._parts.lexical as lexical
import lighttar._parts.numeracy as numeracy
import lighttar._ridge as ridge
from lighttar._parts.attention import (
    AttnSpec,
    FoldBatcher,
    FoldData,
    _by_stacks,
    _predict_heads,
    _TokenProjection,
    _train_heads,
    token_bank,
)
from lighttar._parts.neighbors import resolved_k
from lighttar._parts.numeracy import NAMES, _to_float, cell_features, numeracy_matrix
from lighttar._parts.pls import BaseResidual, greedy_count
from lighttar._ridge import KernelFolds, spd_solve
from lighttar._targets import Task, folds, oof_metric, targets

CPU = torch.device("cpu")


def _docs(n, seed):
    rng = np.random.default_rng(seed)
    words = [f"w{i}" for i in range(300)] + ["1,500", "3.5", "2019", "$40", "x"]
    return [" ".join(rng.choice(words, size=rng.integers(5, 60))) for _ in range(n)]


def _same(a, b):
    a, b = a.tocsr(), b.tocsr()
    a.sort_indices(), b.sort_indices()
    return (
        a.shape == b.shape
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and np.array_equal(a.data, b.data)
    )


@pytest.fixture
def chunked(monkeypatch):
    """Every text is 'large': the counting and the numeracy go through 3 worker processes."""
    for mod in (lexical, numeracy, parallel):
        monkeypatch.setattr(mod, "PROCESS_MIN_CHARS", 0)
    monkeypatch.setattr(lexical.ChunkedTfidfVectorizer, "_LONG_DOC_CHARS", 0)  # chunk the word n-grams too
    monkeypatch.setattr(parallel, "text_workers", lambda: 3)
    monkeypatch.setattr(lexical, "text_workers", lambda: 3)


def test_chunked_counting_is_identical(chunked):
    train, test = _docs(3500, 0), _docs(1200, 1)
    for kw in lexical.ANALYZERS:
        plain = TfidfVectorizer(sublinear_tf=True, min_df=2, dtype=np.float32, max_features=500, **kw)
        chunk = lexical.ChunkedTfidfVectorizer(sublinear_tf=True, min_df=2, dtype=np.float32, max_features=500, **kw)
        assert _same(plain.fit_transform(train), chunk.fit_transform(train))
        assert plain.vocabulary_ == chunk.vocabulary_ and np.array_equal(plain.idf_, chunk.idf_)
        assert _same(plain.transform(test), chunk.transform(test))


def test_chunked_numeracy_is_identical(chunked):
    texts = _docs(5000, 2)
    plain = np.array(numeracy._numeracy_rows(texts), dtype=float)
    assert np.array_equal(plain, numeracy.numeracy_matrix(texts), equal_nan=True)


def test_forked_job_and_refused_fork():
    """A forked job gives fn's result; a fork that is refused (as filelock does while a thread is inside one of its
    locks) or a pool whose fork is refused gives the same result, computed in this process."""
    import multiprocessing

    assert parallel.start_forked(lambda: [1, 2, 3])() == ([1, 2, 3], "forked")

    def refuse(*args, **kw):
        raise RuntimeError("os.fork is unsafe")

    with pytest.MonkeyPatch.context() as m:
        m.setattr(multiprocessing.get_context("fork").Process, "start", refuse)
        assert parallel.start_forked(lambda: [1, 2, 3])() == ([1, 2, 3], "fallback")
        m.setattr(parallel, "PROCESS_MIN_CHARS", 0)
        m.setattr(parallel, "text_workers", lambda: 2)
        m.setattr(multiprocessing.get_context("fork"), "Process", lambda *a, **kw: refuse())
        assert parallel.process_map(abs, [-1, -2, -3], 1) == [1, 2, 3]


def test_numbers_years_money():
    f = dict(zip(NAMES, cell_features("Built in 1998, price $1,200 (20% off)!")))
    assert f["n_numbers"] == 3
    assert f["n_years"] == 1 and f["max_year"] == 1998
    assert f["has_currency"] == 1.0
    assert np.isclose(f["max_money"], np.log1p(1200))
    assert f["n_percent"] == 1 and f["n_exclaim"] == 1 and f["is_empty"] == 0.0


def test_commas():
    assert _to_float("1,500") == 1500.0
    assert _to_float("12,345.67") == 12345.67
    assert _to_float("1,234,567") == 1234567.0
    assert _to_float("3.5") == 3.5
    assert _to_float(",".join(["1635882"] * 60)) is None  # a list of numbers, not one number


def test_empty_cells():
    for t in ["", "nan", "Unknown Value", None]:
        f = dict(zip(NAMES, cell_features(t)))
        assert f["is_empty"] == 1.0 and f["n_chars"] == 0 and np.isnan(f["first_number"])
    assert numeracy_matrix(["a 1", "a 1", "b"]).shape == (3, len(NAMES))


def test_kernel_folds_is_exact_ridge():
    rng = np.random.RandomState(1)
    dense = rng.rand(120, 300) * (rng.rand(120, 300) > 0.9)
    X, Y = csr_matrix(dense.astype(np.float32)), rng.randn(120, 2)
    f = folds(np.zeros(120), Task(False, 1))
    k = KernelFolds(X, f, CPU)
    model = k.primal(*k.dual(None, 1.0, Y)[:2])
    ref = Ridge(alpha=1.0, solver="svd").fit(X.toarray().astype(np.float64), Y)
    np.testing.assert_allclose(model.W, ref.coef_.T, atol=1e-8)
    np.testing.assert_allclose(model.b, ref.intercept_, atol=1e-8)
    tr, te = f[2]
    ref2 = Ridge(alpha=1.0, solver="svd").fit(X[tr].toarray().astype(np.float64), Y[tr])
    held = k.held_out(2, *k.dual(2, 1.0, Y[tr])).numpy()
    np.testing.assert_allclose(held, X[te].toarray() @ ref2.coef_.T + ref2.intercept_, atol=1e-8)


@pytest.mark.parametrize("cond", [1e2, 1e5, 1e12])
def test_spd_solve_is_a_float64_solve(cond):
    """(K + alpha I)^-1 B from the float32 factor refined in float64, to float64 accuracy; past what float32 can carry
    (cond 1e12) the float64 Cholesky takes over."""
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.standard_normal((300, 300)))[0]
    lam = np.geomspace(1.0, 1.0 / cond, 300)  # the eigenvalues of K + alpha I
    alpha = lam[-1] / 2
    K = (Q * (lam - alpha)) @ Q.T  # positive semi-definite
    B = rng.standard_normal((300, 3))
    want = np.linalg.solve(K + alpha * np.eye(300), B)
    got = spd_solve(torch.as_tensor(K), alpha, torch.as_tensor(B)).numpy()
    assert np.abs(got - want).max() <= 1e-15 * cond * np.abs(want).max() * 300


@pytest.mark.parametrize("is_cls", [True, False])
def test_conjugate_gradient_path_is_the_exact_ridge(monkeypatch, is_cls):
    """Above KERNEL_MAX_ROWS the ridge solves the same dual systems by block conjugate gradients: the same
    out-of-fold predictions, alpha and all-rows model as the exact kernel form, to the solver's tolerance."""
    rng = np.random.default_rng(0)
    X = csr_matrix(rng.random((240, 400)) * (rng.random((240, 400)) < 0.05), dtype=np.float32)
    y = rng.integers(0, 3, 240) if is_cls else X @ rng.normal(size=400) + rng.normal(size=240)
    task = Task(is_cls, 3 if is_cls else 1)
    fl = folds(y, task, 0)
    oof_k, model_k, alpha_k, _ = ridge.cross_fit_sparse(X, y, task, fl, (0.3, 3.0), CPU, 0)
    monkeypatch.setattr(ridge, "KERNEL_MAX_ROWS", 50)
    oof_c, model_c, alpha_c, _ = ridge.cross_fit_sparse(X, y, task, fl, (0.3, 3.0), CPU, 0)
    assert alpha_c == alpha_k
    np.testing.assert_allclose(oof_c, oof_k, atol=1e-5)  # the solver stops at a relative residual of 1e-6
    np.testing.assert_allclose(model_c.predict(X), model_k.predict(X), atol=1e-5)


def test_neighbour_count():
    assert resolved_k("cbrt", 1000) == 10 and resolved_k("cbrt", 1) == 1 and resolved_k(20, 1000) == 20


def _literal_count(Z, y, Y, fold_list, is_cls, n_classes, base):
    """The read-out refitted on [1, base, first j] for every j (the slow form of greedy_count)."""

    def signal(M):
        P = np.zeros((len(y), Y.shape[1]))
        for tr, te in fold_list:
            W = np.linalg.lstsq(np.hstack([np.ones((len(tr), 1)), M[tr]]), Y[tr], rcond=None)[0]
            P[te] = np.hstack([np.ones((len(te), 1)), M[te]]) @ W
        m = oof_metric(P, y, Task(is_cls, n_classes))
        return m if np.isfinite(m) else (0.5 if is_cls else 0.0)

    prev, k = signal(base), 0
    for j in range(1, Z.shape[1] + 1):
        s_j = signal(np.hstack([base, Z[:, :j]]))
        if not s_j > prev:
            break
        k, prev = j, s_j
    return k


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
@pytest.mark.parametrize("seed", range(4))
def test_greedy_count_equals_refitting(task, seed):
    rng = np.random.default_rng(seed)
    n = 240
    base = rng.standard_normal((n, 12))
    Z = rng.standard_normal((n, 8))
    signal = Z[:, : seed + 1].sum(1) + base[:, 0]
    if task == "regression":
        y, t = signal + rng.standard_normal(n), Task(False, 1)
    else:
        n_classes = 2 if task == "binary" else 4
        y = np.digitize(signal + rng.standard_normal(n), np.quantile(signal, np.linspace(0, 1, n_classes + 1)[1:-1]))
        t = Task(True, n_classes)
    fold_list = folds(y, t)
    Y = targets(y, t)
    resid = BaseResidual(base[:, :8], Y, fold_list).extend(base[:, 8:])  # factored in two steps, as in the fit
    k = greedy_count(Z, y, Y, t.is_cls, t.n_classes, resid)
    assert k == _literal_count(Z, y, Y, fold_list, t.is_cls, t.n_classes, base)


def _token_states(n_rows, width, seed):
    """Synthetic token states of four columns ({col: (flat float16, offsets, row -> cell id)}; "a" alone in its length
    bucket, "b", "c", "d" batched together) and a target read from them."""
    rng = np.random.default_rng(seed)
    states, signal = {}, np.zeros(n_rows)
    for col, longest in (("a", 40), ("b", 3), ("c", 6), ("d", 2)):
        lengths = rng.integers(1, longest + 1, n_rows)
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        flat = rng.standard_normal((int(offsets[-1]), width)).astype(np.float16)
        states[col] = (flat, offsets, np.arange(n_rows))
        signal += np.array([flat[offsets[i] : offsets[i + 1], 0].astype(np.float64).max() for i in range(n_rows)])
    return states, signal


def _fold_material(states, cols, y, width, n_rows, seed=1):
    rng = np.random.default_rng(seed)
    folds = []
    for k in range(3):
        rows = rng.permutation(n_rows)
        mu_sd = {c: (rng.normal(size=width).astype(np.float32), 1 + rng.random(width).astype(np.float32)) for c in cols}
        folds.append(FoldData(7 + k, mu_sd, rows[:80], y[rows[:80]], rows[80:90], y[rows[80:90]], rows[90:]))
    return folds


def _run_stacks(states, cols, folds, stacks, width, is_cls, spec):
    """Every fold head trained in the given stacks, then its predictions on all rows (stacked the same way)."""
    bank = token_bank(states, cols, CPU)

    def run(stack):
        part = [folds[k] for k in stack]
        batcher = FoldBatcher(states, cols, [f.mu_sd for f in part], CPU, bank)
        heads = _train_heads(batcher, part, len(cols), width, 2 if is_cls else 1, is_cls, spec, CPU)
        n = len(next(iter(states.values()))[2])
        return _predict_heads(heads, batcher, [np.arange(n)] * len(part), is_cls)

    torch.manual_seed(123)
    preds = [p for stack in stacks for p in _by_stacks(stack, run)]
    return preds, torch.get_rng_state()


@pytest.mark.parametrize("is_cls", [True, False])
def test_stacked_heads_train_as_alone(is_cls):
    """Training the fold heads together (one stack) gives the heads, and leaves the global random state, that training
    each alone gives (dropout on: each head draws its masks from its own seed). Compared through the heads'
    predictions: the bias of a column's score is not determined (the softmax over a cell's tokens ignores it, its
    gradient is rounding noise), so it differs between any two runs that round differently."""
    width, spec, cols = 8, AttnSpec(hidden=4, epochs=6, batch_size=16), ["a", "b", "c", "d"]
    states, signal = _token_states(150, width, 0)
    y = (signal > np.median(signal)).astype(int) if is_cls else signal
    folds = _fold_material(states, cols, y, width, 150)
    batcher = FoldBatcher(states, cols, [f.mu_sd for f in folds], CPU, token_bank(states, cols, CPU))
    assert [g["cols"] for g in batcher.groups] == [["b", "c", "d"]] and batcher.single == [0]
    together, rng_together = _run_stacks(states, cols, folds, [[0, 1, 2]], width, is_cls, spec)
    alone, rng_alone = _run_stacks(states, cols, folds, [[0], [1], [2]], width, is_cls, spec)
    for a, b in zip(together, alone):
        np.testing.assert_allclose(a, b, atol=1e-5)
    assert torch.equal(rng_together, rng_alone)


def test_a_stack_without_memory_runs_in_halves(monkeypatch):
    """A stack of heads the device has no memory for is run in halves, down to single heads: the same heads."""
    import lighttar._parts.attention as attention

    width, spec, cols = 8, AttnSpec(hidden=4, epochs=3, batch_size=16), ["a", "b", "c", "d"]
    states, signal = _token_states(120, width, 0)
    y = (signal > np.median(signal)).astype(int)
    folds = _fold_material(states, cols, y, width, 120)
    whole, _ = _run_stacks(states, cols, folds, [[0, 1, 2]], width, True, spec)
    real = attention._train_heads

    def no_room_for_two(batcher, part, *a, **k):
        if len(part) > 1:
            raise torch.OutOfMemoryError("no room")
        return real(batcher, part, *a, **k)

    monkeypatch.setattr(attention, "_train_heads", no_room_for_two)
    halves, _ = _run_stacks(states, cols, folds, [[0, 1, 2]], width, True, spec)
    for a, b in zip(whole, halves):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_token_projection_gradient():
    """The token projection's weight gradient (summed per row, then over the rows) is the plain product's."""
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.standard_normal((3, 5, 7, 6)))
    W = torch.tensor(rng.standard_normal((3, 4, 6)), requires_grad=True)
    up = torch.as_tensor(rng.standard_normal((3, 5, 7, 4)))
    (_TokenProjection.apply(x, W) * up).sum().backward()
    got = W.grad.clone()
    W.grad = None
    (torch.einsum("gblw,ghw->gblh", x, W) * up).sum().backward()
    torch.testing.assert_close(got, W.grad, rtol=1e-12, atol=1e-12)
