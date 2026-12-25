"""Tests for RSTSFRandomTransformer."""

import numpy as np

from tscglue.features_rstsf import RSTSFRandomTransformer


def _X(n_samples=20, n_channels=1, n_timepoints=64, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_channels, n_timepoints)).astype(np.float32)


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
