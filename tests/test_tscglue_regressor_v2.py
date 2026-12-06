"""Tests for TSCGlueRegressorV2."""

import tempfile

import numpy as np

from tscglue.regressor_v2 import TSCGlueRegressorV2


def test_regressor_v2_fit_predict():
    rng = np.random.default_rng(0)
    X_train = rng.standard_normal((40, 2, 30)).astype(np.float32)
    X_test = rng.standard_normal((15, 2, 30)).astype(np.float32)
    y_train = X_train[:, 0, :].mean(axis=1) + 0.1 * rng.standard_normal(40)

    with tempfile.TemporaryDirectory() as tmp_dir:
        model = TSCGlueRegressorV2(random_state=0, k_folds=3, n_jobs=2, runs_dir=tmp_dir)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    assert y_pred.shape == (len(X_test),)
    assert np.isfinite(y_pred).all()
    assert np.isclose(sum(model.blend_weights_.values()), 1.0)
    # the blend is convex over clipped models, so predictions stay in the training range
    tol = 1e-6 * np.ptp(y_train)
    assert y_pred.min() >= y_train.min() - tol
    assert y_pred.max() <= y_train.max() + tol
