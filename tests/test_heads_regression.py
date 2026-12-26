"""Tests for the regression heads in tscglue.heads_regression."""

import numpy as np
import pytest
from sklearn.base import clone

from tscglue.heads_regression import (
    CaruanaRegressor,
    MeanRegressor,
    MedianRegressor,
    NNLSRegressor,
)


def _members(n=200, seed=0):
    """One informative member (y plus a little noise) and three noise members."""
    rng = np.random.default_rng(seed)
    y = rng.normal(10.0, 3.0, n)
    good = y + rng.normal(0, 0.5, n)
    noise = rng.normal(10.0, 3.0, (n, 3))
    return np.column_stack([good, noise]), y


def _rmse(p, y):
    return float(np.sqrt(((p - y) ** 2).mean()))


@pytest.mark.parametrize(
    "head", [MeanRegressor(), MedianRegressor(), NNLSRegressor(), CaruanaRegressor()]
)
def test_heads_predict_inside_the_training_range(head):
    X, y = _members()
    p = head.fit(X, y).predict(X * 10)
    assert p.shape == y.shape
    assert p.min() >= y.min() and p.max() <= y.max()


def test_median_ignores_one_wild_member():
    X, y = _members()
    X[:, 3] = 1e6  # one member is far off
    mean_err = _rmse(MeanRegressor().fit(X, y).predict(X), y)
    median_err = _rmse(MedianRegressor().fit(X, y).predict(X), y)
    assert median_err < mean_err
    expected = np.clip(np.median(X, axis=1), y.min(), y.max())
    np.testing.assert_allclose(MedianRegressor().fit(X, y).predict(X), expected)


def test_nnls_picks_the_informative_member():
    X, y = _members()
    head = NNLSRegressor().fit(X, y)
    assert (head.coef_ >= 0).all()
    assert np.argmax(head.coef_) == 0
    assert _rmse(head.predict(X), y) < _rmse(MeanRegressor().fit(X, y).predict(X), y)


@pytest.mark.parametrize("metric", ["rmse", "mae"])
def test_caruana_picks_the_informative_member(metric):
    X, y = _members()
    head = CaruanaRegressor(metric=metric).fit(X, y)
    assert np.argmax(head.weights_) == 0
    np.testing.assert_allclose(head.weights_.sum(), 1.0)
    assert _rmse(head.predict(X), y) < _rmse(MeanRegressor().fit(X, y).predict(X), y)


def test_heads_are_cloneable_and_score():
    X, y = _members()
    head = clone(CaruanaRegressor(metric="mae", ensemble_size=10))
    assert head.get_params() == {"metric": "mae", "ensemble_size": 10}
    assert head.fit(X, y).score(X, y) > 0.5
