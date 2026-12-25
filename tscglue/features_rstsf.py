"""RSTSF random-interval transformer."""

__all__ = ["RSTSFRandomTransformer"]

import numpy as np
from aeon.transformations.collection import (
    ARCoefficientTransformer,
    PeriodogramTransformer,
)
from aeon.transformations.collection.interval_based import RandomIntervals
from aeon.utils.numba.general import first_order_differences_3d
from aeon.utils.validation import check_n_jobs
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer


class _FastRandomIntervals:
    """Wraps aeon's RandomIntervals fit, replaces transform with vectorized numpy.

    Aeon's _transform_interval does `[[f] for f in feature(seg)]` — a Python
    loop over every sample for every interval. The feature functions already
    accept 2D (n_samples, length) and return 1D, so we just call them directly.

    fit is 100% identical to aeon (same RNG, same deduplication), so intervals_
    and all results are bit-for-bit identical.
    """

    def __init__(self, n_intervals=100, min_interval_length=3, random_state=None):
        self._ri = RandomIntervals(
            n_intervals=n_intervals,
            min_interval_length=min_interval_length,
            random_state=random_state,
            n_jobs=1,
        )

    def fit(self, X, y=None):
        self._ri.fit(X, y)
        return self

    def transform(self, X):
        intervals = self._ri.intervals_
        Xt = np.empty((X.shape[0], len(intervals)), dtype=X.dtype)
        for i, (start, end, dim, feature, dilation) in enumerate(intervals):
            seg = X[:, dim, start:end:dilation]  # (n_samples, length)
            Xt[:, i] = feature(seg)
        return Xt


def _make_series_transforms(X):
    """Return (original, diff, periodogram, AR) representations."""
    lags = int(12 * (X.shape[2] / 100.0) ** 0.25)
    series_transformers = [
        FunctionTransformer(func=first_order_differences_3d, validate=False),
        PeriodogramTransformer(),
        ARCoefficientTransformer(order=lags, replace_nan=True),
    ]
    transforms = [X] + [t.fit_transform(X) for t in series_transformers]
    return transforms, series_transformers


class RSTSFRandomTransformer(BaseEstimator, TransformerMixin):
    """Feature extraction stage of RSTSFRandom, usable as a standalone transformer.

    Applies RandomIntervals to the same 4 series representations as RSTSF
    (original, first differences, periodogram, AR coefficients). The result is
    a fixed-width feature matrix that can be fed to any downstream classifier.

    Parameters
    ----------
    n_intervals : int, default=600
    min_interval_length : int, default=3
    mode : str, default="fast"
        Implementation to use for interval extraction.
        "fast"    - vectorised numpy transform (much faster than aeon default).
        "default" - aeon's RandomIntervals unmodified.
    random_state : None, int or RandomState, default=None
    n_jobs : int, default=1
    verbose : bool, default=True
    """

    _REP_NAMES = ["raw", "diff", "periodogram", "ar"]

    def __init__(
        self,
        n_intervals=600,
        min_interval_length=3,
        mode="fast",
        random_state=None,
        n_jobs=1,
        verbose=False,
    ):
        self.n_intervals = n_intervals
        self.min_interval_length = min_interval_length
        self.mode = mode
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose

    def _log(self, msg):
        if self.verbose:
            print(f"[RSTSFRandomTransformer] {msg}")

    def _make_ri(self):
        if self.mode == "fast":
            return _FastRandomIntervals(
                n_intervals=self.n_intervals,
                min_interval_length=self.min_interval_length,
                random_state=self.random_state,
            )
        elif self.mode == "default":
            return RandomIntervals(
                n_intervals=self.n_intervals,
                min_interval_length=self.min_interval_length,
                random_state=self.random_state,
                n_jobs=1,
            )
        else:
            raise ValueError(f"mode must be 'fast' or 'default', got '{self.mode}'")

    def fit(self, X, y=None):
        from time import perf_counter

        self._n_jobs = check_n_jobs(self.n_jobs)

        t0 = perf_counter()
        transforms, self._series_transformers = _make_series_transforms(X)
        self._log(f"series transforms: {perf_counter() - t0:.2f}s")

        self._ri_transformers = []
        for name, t in zip(self._REP_NAMES, transforms):
            t0 = perf_counter()
            ri = self._make_ri()
            ri.fit(t)
            self._ri_transformers.append(ri)
            self._log(f"fit RI  rep={name}: {perf_counter() - t0:.2f}s")
        return self

    def transform(self, X):
        from time import perf_counter

        # Derive each representation (diff/periodogram/AR) one at a time instead of
        # holding X plus all 3 full-size derived series simultaneously: at most X
        # plus one derived representation is alive at any point.
        reps = [None, *self._series_transformers]
        parts = []
        for name, ri, series_transformer in zip(self._REP_NAMES, self._ri_transformers, reps):
            t0 = perf_counter()
            t = X if series_transformer is None else series_transformer.transform(X)
            self._log(f"transform series rep={name}: {perf_counter() - t0:.2f}s")

            t0 = perf_counter()
            part = ri.transform(t)
            del t
            self._log(f"transform RI  rep={name}: {perf_counter() - t0:.2f}s")
            parts.append(part)
        return np.hstack(parts)
