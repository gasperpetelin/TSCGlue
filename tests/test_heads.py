"""Tests for the final heads in tscglue.heads."""

import numpy as np
import pytest
from sklearn.base import clone

from tscglue import utils
from tscglue.heads import Blend, Caruana, Mean, WMean, blend_candidates


def _members(n=120, n_classes=3, seed=0):
    """One informative member (mostly right, a bit overconfident) and three noise members."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, n)
    good = np.full((n, n_classes), 0.02)
    hit = rng.random(n) < 0.8
    good[np.arange(n), np.where(hit, y, (y + 1) % n_classes)] = 0.96
    good /= good.sum(axis=1, keepdims=True)
    noise = rng.dirichlet(np.ones(n_classes), size=(3, n))
    return np.hstack([good, *noise]), y


def _log_loss(p, y):
    return -np.log(p[np.arange(len(y)), y]).mean()


@pytest.mark.parametrize("n_classes", [2, 3])
@pytest.mark.parametrize(
    "make_head",
    [Mean, WMean, lambda c: WMean(c, weights=False), Caruana],
    ids=["mean", "wmean", "wmean-no-weights", "caruana"],
)
def test_heads_return_distributions(make_head, n_classes):
    X, y = _members(n_classes=n_classes)
    p = make_head(n_classes).fit(X, y).predict_proba(X)
    assert p.shape == (len(X), n_classes)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)


def test_wmean_beats_plain_mean():
    X, y = _members()
    assert _log_loss(WMean(3).fit(X, y).predict_proba(X), y) < _log_loss(
        Mean(3).predict_proba(X), y
    )


def test_caruana_picks_the_informative_member():
    X, y = _members()
    head = Caruana(3).fit(X, y)
    assert np.argmax(head.weights_) == 0
    np.testing.assert_allclose(head.weights_.sum(), 1.0)


def test_heads_are_cloneable():
    assert clone(Caruana(3, seed=1)).get_params() == Caruana(3, seed=1).get_params()


def test_heads_predict_labels_and_score():
    X, y = _members()
    head = WMean(3).fit(X, y)
    np.testing.assert_array_equal(head.classes_, [0, 1, 2])
    np.testing.assert_array_equal(head.predict(X), head.predict_proba(X).argmax(axis=1))
    assert head.score(X, y) > 0.5


def test_blend_fit_predict():
    X, y = _members()
    splits = utils.get_folds(y, y, n_splits=4, random_state=0)
    blend = Blend(3, blend_candidates([0, 1], [0, 1, 2, 3])).fit(X, y, splits)
    p = blend.predict_proba(X)
    assert p.shape == (len(X), 3)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-9)
    assert set(blend.weights_) == {"mean-L1", "wmean-T-ll-L1", "wmean-T-ll-L0L1",
                                   "caruana-T-ll-L1", "caruana-T-ll-L0L1"}
    np.testing.assert_allclose(sum(blend.weights_.values()), 1.0)
    assert all(len(heads) == 4 for heads in blend.fold_heads_.values())
