"""Tests for WEASELTransformerV2Unsupervised."""

import numpy as np
import pytest

from tscglue.features_weasel import WEASELTransformerV2Unsupervised


def _X(n_samples=20, n_channels=1, n_timepoints=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_channels, n_timepoints)).astype(np.float32)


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
