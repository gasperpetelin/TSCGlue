"""Checks every feature transformer must pass."""

import pickle

import numpy as np
import pytest
from aeon.transformations.collection.convolution_based import MultiRocket
from aeon.transformations.collection.convolution_based._hydra import HydraTransformer
from aeon.transformations.collection.interval_based import QUANTTransformer

from tscglue.features_drcif import DrCIFExtractor
from tscglue.features_rdst import RDSTFloat64
from tscglue.features_rstsf import RSTSFRandomTransformer
from tscglue.features_tsfm import Chronos2Embedding, MantisEmbedding
from tscglue.features_weasel import WEASELTransformerV2Unsupervised

TRANSFORMERS = [
    pytest.param(lambda: MultiRocket(n_jobs=1, random_state=0), id="multirocket"),
    pytest.param(lambda: HydraTransformer(n_jobs=1, random_state=0), id="hydra"),
    pytest.param(lambda: QUANTTransformer(), id="quant"),
    pytest.param(lambda: RDSTFloat64(n_jobs=1, random_state=0), id="rdst"),
    pytest.param(
        lambda: RSTSFRandomTransformer(n_intervals=30, random_state=0, n_jobs=1, verbose=False),
        id="rstsf-random",
    ),
    pytest.param(lambda: DrCIFExtractor(n_intervals=30, random_state=0), id="drcif"),
    pytest.param(
        lambda: WEASELTransformerV2Unsupervised(
            word_lengths=(4,), use_first_differences=(False,), n_jobs=1, random_state=0
        ),
        id="weasel",
    ),
    pytest.param(lambda: Chronos2Embedding(include_diff=False), id="chronos2"),
    pytest.param(lambda: MantisEmbedding(include_diff=False), id="mantis"),
]


def _X(n_samples=20, n_channels=1, n_timepoints=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_channels, n_timepoints)).astype(np.float32)


@pytest.mark.parametrize("make_transformer", TRANSFORMERS)
@pytest.mark.parametrize("n_channels", [1, 3])
def test_transformer_shape(make_transformer, n_channels):
    X = _X(n_channels=n_channels)
    Xt = make_transformer().fit_transform(X)
    assert Xt.ndim == 2
    assert Xt.shape[0] == X.shape[0]
    assert np.isfinite(Xt).all()


@pytest.mark.parametrize("make_transformer", TRANSFORMERS)
@pytest.mark.parametrize("n_channels", [1, 3])
def test_series_are_independent(make_transformer, n_channels):
    """A series gets the same features alone as it gets in a batch."""
    X = _X(n_samples=6, n_channels=n_channels)
    t = make_transformer()
    t.fit_transform(X)
    together = np.asarray(t.transform(X))
    for i in range(len(X)):
        np.testing.assert_allclose(
            np.asarray(t.transform(X[i : i + 1]))[0], together[i], rtol=1e-3, atol=1e-4
        )


@pytest.mark.parametrize("make_transformer", TRANSFORMERS)
def test_pickled_transformer_gives_the_same_features(make_transformer):
    """Fitted models are saved with pickle, so a loaded one must agree."""
    X = _X()
    t = make_transformer()
    t.fit_transform(X)
    restored = pickle.loads(pickle.dumps(t))
    np.testing.assert_allclose(
        np.asarray(restored.transform(X)), np.asarray(t.transform(X)), rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("make_transformer", TRANSFORMERS)
def test_width_does_not_depend_on_the_number_of_series(make_transformer):
    """Train and test features must line up column for column."""
    t = make_transformer()
    n_train = np.asarray(t.fit_transform(_X(n_samples=20))).shape[1]
    assert np.asarray(t.transform(_X(n_samples=5, seed=1))).shape[1] == n_train


@pytest.mark.parametrize("make_transformer", TRANSFORMERS)
def test_same_seed_gives_the_same_features(make_transformer):
    X = _X()
    a = np.asarray(make_transformer().fit_transform(X))
    b = np.asarray(make_transformer().fit_transform(X))
    np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("make_transformer", TRANSFORMERS)
def test_constant_series_give_finite_features(make_transformer):
    X = _X(n_samples=6)
    X[:2] = 0.0
    Xt = np.asarray(make_transformer().fit_transform(X))
    assert np.isfinite(Xt).all()


@pytest.mark.parametrize("make_transformer", TRANSFORMERS)
def test_n_jobs_does_not_change_the_features(make_transformer):
    if "n_jobs" not in make_transformer().get_params():
        pytest.skip("no n_jobs parameter")
    X = _X()
    one = np.asarray(make_transformer().set_params(n_jobs=1).fit_transform(X))
    two = np.asarray(make_transformer().set_params(n_jobs=2).fit_transform(X))
    np.testing.assert_allclose(one, two, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("make_transformer", TRANSFORMERS)
def test_input_is_not_changed(make_transformer):
    X = _X()
    before = X.copy()
    t = make_transformer()
    t.fit_transform(X)
    t.transform(X)
    np.testing.assert_array_equal(X, before)
