"""Tests for TSCGlueRegressor."""

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from tscglue.regressor import TSCGlueRegressor, _GuardedScaler, _series_stats


def _make_regression_data(n_train=40, n_test=15, n_channels=1, n_timesteps=30, seed=0):
    rng = np.random.default_rng(seed)
    X_train = rng.standard_normal((n_train, n_channels, n_timesteps)).astype(np.float32)
    X_test = rng.standard_normal((n_test, n_channels, n_timesteps)).astype(np.float32)
    y_train = X_train[:, 0, :].mean(axis=1) + 0.1 * rng.standard_normal(n_train)
    return X_train, y_train, X_test


def _model(tmp_path, **kwargs):
    return TSCGlueRegressor(random_state=0, k_folds=3, n_jobs=2, runs_dir=str(tmp_path), **kwargs)


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    X_train, y_train, X_test = _make_regression_data()
    model = _model(tmp_path_factory.mktemp("regressor"), eval_metric="r2")
    model.fit(X_train, y_train)
    return model, y_train, X_test


def test_predict_is_finite_and_inside_the_training_range(fitted):
    model, y_train, X_test = fitted
    pred = model.predict(X_test)
    assert pred.shape == (len(X_test),)
    assert np.isfinite(pred).all()
    assert pred.min() >= y_train.min() - 1e-6 and pred.max() <= y_train.max() + 1e-6


def test_blend_weights_and_per_model_predictions(fitted):
    model, _, X_test = fitted
    np.testing.assert_allclose(model.blend_.weights_.sum(), 1.0)
    per_model = model.predict_per_model(X_test)
    assert set(per_model) == set(model.blend_members_) | {"blend"}
    np.testing.assert_allclose(per_model["blend"], model.predict(X_test))


def test_summary_reports_the_eval_metric(fitted):
    model, _, _ = fitted
    scores = model.summary()
    assert {"blend"} <= {entry["model"] for entry in scores}
    for entry in scores:
        assert entry["eval_metric"] == "r2"
        assert np.isfinite(entry["oof_score"]), entry["model"]
    assert len(model.summary(return_transforms=True)) > len(scores)


def test_every_stacker_is_scored_and_predicts(fitted):
    model, _, X_test = fitted
    stackers = {"stack-nnls", "stack-ridge", "stack-etr", "stack-rf", "stack-mlp"}
    assert stackers <= {entry["model"] for entry in model.summary()}
    assert stackers <= set(model.predict_per_model(X_test))


def test_predict_batching_matches_unbatched(fitted):
    model, _, X_test = fitted
    np.testing.assert_allclose(
        model.predict(X_test, predict_batch_size=4), model.predict(X_test), atol=1e-6
    )
    with pytest.raises(ValueError):
        model.predict(X_test, predict_batch_size=0)


def test_missing_values_are_imputed_with_a_mask_channel(tmp_path):
    X_train, y_train, X_test = _make_regression_data()
    X_train[0, 0, 3] = np.nan
    X_test[1, 0, 5] = np.nan
    model = _model(tmp_path)
    model.fit(X_train, y_train)
    assert model.mask_channels_ == [0]
    assert np.isfinite(model.predict(X_test)).all()


def test_unequal_length_series(tmp_path):
    X_train, y_train, X_test = _make_regression_data()
    X_train = [x[:, : 20 + i % 10] for i, x in enumerate(X_train)]
    X_test = [x[:, : 20 + i % 10] for i, x in enumerate(X_test)]
    model = _model(tmp_path)
    model.fit(X_train, y_train)
    assert np.isfinite(model.predict(X_test)).all()


def test_eval_metric_is_checked():
    with pytest.raises(AssertionError):
        TSCGlueRegressor(eval_metric="accuracy")


def test_guarded_scaler_floors_the_spread_and_clips():
    """A near-constant training column must not blow up on a test case."""
    rng = np.random.default_rng(0)
    X = rng.normal(5.0, 1.0, (20, 3))
    X[:, 0] = 7.0 + rng.normal(0, 1e-9, 20)
    test = X.copy()
    test[:, 0] = 7.1
    out = _GuardedScaler(StandardScaler()).fit(X).transform(test)
    assert np.abs(out).max() <= 5.0
    assert out[0, 0] == 5.0


def test_series_stats():
    X = np.array([[[1.0, 2.0, 3.0, 4.0]]])
    np.testing.assert_allclose(
        _series_stats(X)[0], [2.5, np.std([1, 2, 3, 4]), 1.0, 4.0, 1.0, 4.0, 1.0]
    )
