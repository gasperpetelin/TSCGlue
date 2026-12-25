"""Tests for the foundation model embeddings (Chronos2, Mantis).

Multivariate width and budget tests are in test_multivariate_budget.py.
"""

import numpy as np
import pytest

from tscglue.features_tsfm import Chronos2Embedding, MantisEmbedding


def _X(n_samples=20, n_channels=1, n_timepoints=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_channels, n_timepoints)).astype(np.float32)


def _check(Xt, n_samples):
    assert Xt.ndim == 2
    assert Xt.shape[0] == n_samples
    assert np.isfinite(Xt).all()


FM_TRANSFORMERS = [
    pytest.param(lambda: Chronos2Embedding(include_diff=False), id="chronos2"),
    pytest.param(lambda: MantisEmbedding(include_diff=False), id="mantis"),
]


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
