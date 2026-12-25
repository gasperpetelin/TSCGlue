"""Checks every feature transformer must pass: output shape and independent series."""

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
def test_series_are_independent(make_transformer):
    """A series gets the same features alone as it gets in a batch."""
    X = _X(n_samples=6)
    t = make_transformer()
    t.fit_transform(X)
    together = np.asarray(t.transform(X))
    for i in range(len(X)):
        np.testing.assert_allclose(
            np.asarray(t.transform(X[i : i + 1]))[0], together[i], rtol=1e-3, atol=1e-4
        )
