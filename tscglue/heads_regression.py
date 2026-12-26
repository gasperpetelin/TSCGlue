"""Final heads that combine member predictions for regression.

Every head is a scikit-learn regressor. ``fit(X, y)`` and ``predict(X)`` take ``X`` of shape
``(n_samples, n_members)``: the members' predictions side by side, so ``np.column_stack`` of
the members' ``(n_samples,)`` arrays. Predictions are clipped to the range of the training ``y``.
"""

import numpy as np
from scipy.optimize import nnls
from sklearn.base import BaseEstimator, RegressorMixin

_LOSSES = {
    "rmse": lambda y, p: np.sqrt(((y - p) ** 2).mean(axis=0)),
    "mae": lambda y, p: np.abs(y - p).mean(axis=0),
}


class Head(RegressorMixin, BaseEstimator):
    """A scikit-learn regressor that combines the members' predictions."""

    def _fit_range(self, y):
        self.y_min_, self.y_max_ = float(np.min(y)), float(np.max(y))

    def _clip(self, p):
        return np.clip(p, self.y_min_, self.y_max_)


class MeanRegressor(Head):
    """Plain average of the members."""

    def fit(self, X, y):
        self._fit_range(y)
        return self

    def predict(self, X):
        return self._clip(np.asarray(X, dtype=float).mean(axis=1))


class MedianRegressor(Head):
    """Median of the members: one wild member does not move it."""

    def fit(self, X, y):
        self._fit_range(y)
        return self

    def predict(self, X):
        return self._clip(np.median(np.asarray(X, dtype=float), axis=1))


class NNLSRegressor(Head):
    """Non-negative weights and a free intercept, fit by least squares."""

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        x_mean, y_mean = X.mean(axis=0), y.mean()
        self.coef_, _ = nnls(X - x_mean, y - y_mean)
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        self._fit_range(y)
        return self

    def predict(self, X):
        return self._clip(np.asarray(X, dtype=float) @ self.coef_ + self.intercept_)


class CaruanaRegressor(Head):
    """Greedy ensemble selection (Caruana et al. 2004): ``ensemble_size`` rounds, with
    replacement, each adding the member that lowers ``metric`` (``rmse`` or ``mae``) the most.
    The ensemble is cut to its best round. The weights are the member counts over the size."""

    def __init__(self, metric="rmse", ensemble_size=50):
        self.metric = metric
        self.ensemble_size = ensemble_size

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        loss = _LOSSES[self.metric]
        total = np.zeros(len(y))
        picked, scores = [], []
        for i in range(self.ensemble_size):
            s = loss(y[:, None], (total[:, None] + X) / (i + 1))
            best = int(np.argmin(s))
            picked.append(best)
            scores.append(s[best])
            total += X[:, best]
        size = int(np.argmin(scores)) + 1
        self.weights_ = np.bincount(picked[:size], minlength=X.shape[1]) / size
        self._fit_range(y)
        return self

    def predict(self, X):
        return self._clip(np.asarray(X, dtype=float) @ self.weights_)
