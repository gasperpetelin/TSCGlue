"""Tests for all feature transformers (foundation model embeddings, shapelets, intervals)."""

import numpy as np
import pytest
from aeon.transformations.collection.convolution_based import MultiRocket
from aeon.transformations.collection.convolution_based._hydra import HydraTransformer
from aeon.transformations.collection.interval_based import QUANTTransformer

from tscglue.interval_models import RSTSFRandomTransformer
from tscglue.models_tsfm import Chronos2Embedding, MantisEmbedding
from tscglue.rdst_features import RDSTFloat64
from tscglue.weasel_features import WEASELTransformerV2Unsupervised


def _X(n_samples=20, n_channels=1, n_timepoints=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_channels, n_timepoints)).astype(np.float32)


def _check(Xt, n_samples):
    assert Xt.ndim == 2
    assert Xt.shape[0] == n_samples
    assert np.isfinite(Xt).all()


TRANSFORMERS = [
    pytest.param(lambda: MultiRocket(n_jobs=1, random_state=0), id="multirocket"),
    pytest.param(lambda: HydraTransformer(n_jobs=1, random_state=0), id="hydra"),
    pytest.param(lambda: QUANTTransformer(), id="quant"),
    pytest.param(lambda: RDSTFloat64(n_jobs=1, random_state=0), id="rdst"),
    pytest.param(
        lambda: RSTSFRandomTransformer(n_intervals=30, random_state=0, n_jobs=1, verbose=False),
        id="rstsf-random",
    ),
    pytest.param(lambda: Chronos2Embedding(include_diff=False), id="chronos2"),
    pytest.param(lambda: MantisEmbedding(include_diff=False), id="mantis"),
]

FM_TRANSFORMERS = [
    pytest.param(lambda: Chronos2Embedding(include_diff=False), id="chronos2"),
    pytest.param(lambda: MantisEmbedding(include_diff=False), id="mantis"),
]


@pytest.mark.parametrize("make_transformer", TRANSFORMERS)
@pytest.mark.parametrize("n_channels", [1, 3])
def test_transformer_shape(make_transformer, n_channels):
    X = _X(n_channels=n_channels)
    t = make_transformer()
    Xt = t.fit_transform(X)
    _check(Xt, X.shape[0])


@pytest.mark.parametrize("make_transformer", FM_TRANSFORMERS)
def test_fm_multivariate_channel_scaling(make_transformer):
    """The "concat" path embeds every channel on its own (the "budget" default: see
    test_multivariate_budget.py)."""
    n_channels = 3
    X = _X(n_samples=10, n_channels=n_channels)
    Xt_uni = make_transformer().fit(X[:, :1, :]).transform(X[:, :1, :])
    multi = make_transformer().set_params(multivariate="concat")
    Xt_multi = multi.fit(X).transform(X)
    _check(Xt_multi, X.shape[0])
    assert Xt_multi.shape[1] == n_channels * Xt_uni.shape[1]


def test_mantis_layer_and_output_token():
    X = _X(n_samples=5)
    default = MantisEmbedding(include_diff=False).fit_transform(X)
    last_cls = MantisEmbedding(include_diff=False, layer=-1, output_token="cls_token")
    last_cls = last_cls.fit_transform(X)
    _check(default, len(X))
    _check(last_cls, len(X))
    assert default.shape[1] == 512  # layer 3: [CLS] + patch-token mean
    assert last_cls.shape[1] == 256  # layer 6: [CLS]
    assert not np.allclose(default[:, :256], last_cls)  # a different layer's [CLS]


def test_weasel_multivariate():
    X = _X(n_samples=10, n_channels=3, n_timepoints=16)
    transformer = WEASELTransformerV2Unsupervised(
        word_lengths=(4,), use_first_differences=(False,), n_jobs=1
    )
    Xt = transformer.fit_transform(X)

    assert Xt.shape[0] == len(X)
    assert transformer.transform(X).shape == Xt.shape


def test_weasel_loky_backend_matches_default():
    import pickle

    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 1, 40)).cumsum(axis=2)
    kw = dict(word_lengths=(4,), use_first_differences=(False,), n_jobs=2, random_state=0)
    default = WEASELTransformerV2Unsupervised(**kw)
    loky = WEASELTransformerV2Unsupervised(backend="loky", **kw)
    assert default.backend is None and loky.backend == "loky"

    Xt_default = default.fit_transform(X)
    Xt_loky = loky.fit_transform(X)
    np.testing.assert_array_equal(Xt_default, Xt_loky)
    np.testing.assert_array_equal(default.transform(X), loky.transform(X))
    restored = pickle.loads(pickle.dumps(loky))
    assert restored.backend == "loky"
    np.testing.assert_array_equal(restored.transform(X), Xt_loky)


def test_weasel_loky_uses_processes():
    import os

    from joblib import Parallel, delayed

    t = WEASELTransformerV2Unsupervised(backend="loky", n_jobs=2)
    with t._context():
        pids = set(Parallel(n_jobs=2, prefer="threads")(delayed(os.getpid)() for _ in range(8)))
    assert os.getpid() not in pids


def _loky_workers():
    import psutil

    return [
        c for c in psutil.Process().children(recursive=True)
        if "popen_loky_posix" in " ".join(c.cmdline())
    ]


def test_weasel_loky_closes_workers_after_each_call():
    pytest.importorskip("psutil")
    X = np.random.default_rng(0).normal(size=(30, 1, 40)).cumsum(axis=2)
    kw = dict(word_lengths=(4,), use_first_differences=(False,), n_jobs=2, random_state=0)
    ref = WEASELTransformerV2Unsupervised(**kw).fit_transform(X)
    t = WEASELTransformerV2Unsupervised(backend="loky", **kw)
    for _ in range(2):  # a second call must work after the shutdown
        np.testing.assert_array_equal(t.fit_transform(X), ref)
        assert _loky_workers() == []
        np.testing.assert_array_equal(t.transform(X), ref)
        assert _loky_workers() == []


def test_weasel_loky_closes_workers_on_error():
    pytest.importorskip("psutil")
    X = np.random.default_rng(0).normal(size=(30, 1, 40)).cumsum(axis=2)
    t = WEASELTransformerV2Unsupervised(
        word_lengths=(4,), use_first_differences=(False,), n_jobs=2, backend="loky"
    )
    t.fit_transform(X)

    def boom(X):
        raise RuntimeError("boom")

    t._transform_channels = lambda X: (t.transformers_[0].transform(X), boom(X))
    with pytest.raises(RuntimeError):
        t.transform(X)
    assert _loky_workers() == []


def test_weasel_loky_shutdown_once_per_call(monkeypatch):
    import tscglue.weasel_features as wf

    calls = []
    real = wf.get_reusable_executor
    monkeypatch.setattr(wf, "get_reusable_executor", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    X = np.random.default_rng(0).normal(size=(30, 3, 40)).cumsum(axis=2)
    t = WEASELTransformerV2Unsupervised(
        word_lengths=(4,), use_first_differences=(False,), n_jobs=2, backend="loky", random_state=0
    )
    t.fit_transform(X)
    assert len(calls) == 1
    t.transform(X)
    assert len(calls) == 2


def test_rstsf_random_modes_match():
    X = _X()
    Xt = {}
    for mode in ["fast", "default"]:
        t = RSTSFRandomTransformer(
            n_intervals=30, random_state=42, n_jobs=1, verbose=False, mode=mode
        )
        Xt[mode] = t.fit_transform(X)
    assert Xt["fast"].shape == Xt["default"].shape
    np.testing.assert_allclose(Xt["fast"], Xt["default"], rtol=1e-5, atol=1e-5)


def _weasel_kw(**kw):
    return dict(word_lengths=(4,), use_first_differences=(False,), n_jobs=1, random_state=0, **kw)


def test_weasel_univariate_unchanged():
    from aeon.classification.dictionary_based._weasel_v2 import WEASELTransformerV2

    X = _X(n_samples=12, n_timepoints=32)
    plain = WEASELTransformerV2(
        word_lengths=(4,),
        use_first_differences=(False,),
        feature_selection="none",
        max_feature_count=30_000,
        random_state=0,
        n_jobs=1,
    )
    expected = plain.fit_transform(X, np.zeros(len(X), dtype=int))
    got = WEASELTransformerV2Unsupervised(**_weasel_kw()).fit_transform(X)
    np.testing.assert_array_equal(got, expected)


def test_weasel_multivariate_width_and_independence():
    X = _X(n_samples=10, n_channels=3, n_timepoints=24)
    t = WEASELTransformerV2Unsupervised(**_weasel_kw(multivariate_width=64))
    Xt = t.fit_transform(X)
    assert Xt.shape == (10, 64)
    np.testing.assert_array_equal(t.transform(X), Xt)
    np.testing.assert_array_equal(t.transform(X[3:4]), Xt[3:4])
    again = WEASELTransformerV2Unsupervised(**_weasel_kw(multivariate_width=64)).fit_transform(X)
    np.testing.assert_array_equal(again, Xt)


def test_weasel_multivariate_width_none_stacks_channels():
    X = _X(n_samples=10, n_channels=3, n_timepoints=24)
    Xt = WEASELTransformerV2Unsupervised(**_weasel_kw(multivariate_width=None)).fit_transform(X)
    parts = [
        WEASELTransformerV2Unsupervised(**_weasel_kw()).fit_transform(X[:, c : c + 1])
        for c in range(3)
    ]
    np.testing.assert_array_equal(Xt, np.hstack(parts))
