"""Helpers shared by the tests."""

import numpy as np


def make_X(n_samples=20, n_channels=1, n_timepoints=64, seed=0):
    """Random float32 series, shape (n_samples, n_channels, n_timepoints)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_channels, n_timepoints)).astype(np.float32)
