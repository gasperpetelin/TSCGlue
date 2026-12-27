"""TSCGlueRegressor: time series regression by stacking, built like TSCGlueClassifier's best preset.

1. Feature blocks (multirocket, hydra, quant, rdst, rstsf, weasel, mantis, chronos2, tsfresh,
   drcif) are fitted once on the training series, each in its own subprocess.
2. Base models (a clipped RidgeCV and an ExtraTrees per representation, and a Rotation Forest
   on the tsfresh features, which is FreshPRINCE) are fitted fold by fold on the standardised
   target. The ridge models see every block standardised, with a floor on the spread and the
   scaled features clipped to [-5, 5], so a near-constant column cannot blow up. Their
   out-of-fold predictions are the stacking matrix.
3. Base models whose out-of-fold R² is 0 or less are dropped (the best one is always kept).
4. Five stackers (non-negative linear, ridge, ExtraTrees, RandomForest, MLP) are fitted fold
   by fold on the stacking matrix. The ExtraTrees stacker also sees a few statistics of each series.
5. The served prediction is a Caruana blend of the kept base models and the stackers.

``eval_metric`` is one of ``rmse``, ``mae`` and ``r2``. It is the out-of-fold score every model
reports in ``summary``, and ``mae`` makes the blend minimise the absolute error (otherwise rmse).
"""

import multiprocessing
import os
import shutil
import threading
import uuid
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from aeon.regression.base import BaseRegressor
from aeon.regression.sklearn import RotationForestRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tscglue.heads_regression import CaruanaRegressor, NNLSRegressor
from tscglue.models import (
    MISSING_VALUE_MODES,
    DictMultiScaler,
    _fit_transform_in_subprocess,
    _fit_transform_inline,
    _load_feature_dict,
    _transform_in_subprocess,
    _transform_inline,
    fold_major,
    generate_folds,
    impute_missing,
)
from tscglue.tabular import ClippedRegressor, MLPRegressorThreadLimited, NoScaler, SparseScaler
from tscglue.unequal_length import FrontPadResample
from tscglue.utils import (
    FeatureSpec,
    ModelSpec,
    _noop,
    _run_in_subprocess,
    count_gpus,
    log,
    read_array,
    read_model,
    save_array,
    save_model,
)


def _rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def _mae(y, p):
    return float(np.mean(np.abs(y - p)))


_METRICS = {"rmse": _rmse, "mae": _mae, "r2": r2_score}

# Feature blocks of each model group (the order decides the feature seeds), and the scaler of
# every block.
_GROUPS = {
    "multirockethydra": ("multirocket", "hydra"),
    "quant": ("quant",),
    "rdst": ("rdst",),
    "rstsf-random": ("rstsf-random",),
    "weasel": ("weasel",),
    "fm": ("mantis", "chronos2"),
    "tsfresh": ("tsfresh",),
    "drcif": ("drcif",),
}
_SCALERS = {
    "multirocket": StandardScaler,
    "hydra": SparseScaler,
    "quant": NoScaler,
    "rdst": StandardScaler,
    "rstsf-random": NoScaler,
    "weasel": NoScaler,
    "mantis": StandardScaler,
    "chronos2": StandardScaler,
    "tsfresh": NoScaler,
    "drcif": NoScaler,
}
# model name -> (group, regressor kind)
_MODELS = {f"{group}-{kind}": (group, kind) for group in _GROUPS for kind in ("ridge", "etr")}
_MODELS["tsfresh-rotf"] = ("tsfresh", "rotf")  # FreshPRINCE
_STACKERS = {
    "stack-nnls": "nnls",
    "stack-ridge": "ridge",
    "stack-etr": "etr",
    "stack-rf": "rf",
    "stack-mlp": "mlp",
}
_STATS_STACKERS = {"stack-etr"}  # stackers that also see the statistics of each series
_FEATURE_CLIP = 5.0
_RIDGE_ALPHAS = np.logspace(-1, 6, 15)


class _GuardedScaler:
    """A scaler whose standard deviation has a floor (1e-3 * |mean| + 1e-8) and whose output
    is clipped to [-5, 5]. A near-constant training column then cannot blow up on a test
    case."""

    def __init__(self, scaler):
        self.scaler = scaler

    def fit(self, X, y=None):
        self.scaler.fit(X)
        if hasattr(self.scaler, "scale_") and hasattr(self.scaler, "mean_"):
            floor = 1e-3 * np.abs(self.scaler.mean_) + 1e-8
            self.scaler.scale_ = np.maximum(self.scaler.scale_, floor)
        return self

    def transform(self, X, y=None):
        return np.clip(self.scaler.transform(X), -_FEATURE_CLIP, _FEATURE_CLIP)


def _make_scalers(group, kind):
    """Ridge sees every block standardised and guarded. The trees keep the scalers of
    ``_SCALERS``: they do not need the standardising."""
    if kind != "ridge":
        return {f: _SCALERS[f]() for f in _GROUPS[group]}
    return {
        f: _GuardedScaler(SparseScaler() if f == "hydra" else StandardScaler())
        for f in _GROUPS[group]
    }


def _series_stats(X, max_channels=8):
    """Mean, std, min, max, first value, last value and slope of every series, for the first
    ``max_channels`` channels of the prepared X (no NaN): ``(n_cases, 7 * channels)``."""
    X = np.asarray(X, dtype=float)[:, :max_channels]
    t = np.arange(X.shape[-1]) - (X.shape[-1] - 1) / 2
    slope = ((X - X.mean(axis=-1, keepdims=True)) * t).sum(axis=-1) / max((t**2).sum(), 1e-12)
    return np.concatenate(
        [X.mean(-1), X.std(-1), X.min(-1), X.max(-1), X[..., 0], X[..., -1], slope], axis=1
    )


class _RidgeCVSafe(BaseEstimator, RegressorMixin):
    """RidgeCV that refits with the eigen decomposition when the SVD does not converge."""

    def fit(self, X, y):
        try:
            self.ridge_ = RidgeCV(alphas=_RIDGE_ALPHAS).fit(X, y)
        except np.linalg.LinAlgError:
            self.ridge_ = RidgeCV(alphas=_RIDGE_ALPHAS, gcv_mode="eigen").fit(X, y)
        return self

    def predict(self, X):
        return self.ridge_.predict(X)


def _make_regressor(kind, seed, n_jobs):
    if kind == "ridge":
        # clipped to the training target range, so a rare p >> n fold cannot go off scale
        return ClippedRegressor(regressor=_RidgeCVSafe())
    if kind == "etr":
        return ExtraTreesRegressor(
            n_estimators=200, max_features="sqrt", random_state=seed, n_jobs=n_jobs
        )
    if kind == "rotf":
        return RotationForestRegressor(n_estimators=200, n_jobs=n_jobs, random_state=seed)
    if kind == "nnls":
        return NNLSRegressor()
    raise ValueError(f"Unknown regressor kind: {kind}")


def _train_one_model(
    fold_number, model_id, model_name, train_idx, val_idx, model_seed, directory,
    feature_specs, model_dir, n_jobs,
):
    """One base model on one fold: fit on the train rows, predict the validation rows."""
    y = read_array("y", directory)
    feature_dict = _load_feature_dict(directory, feature_specs)
    group, kind = _MODELS[model_name]
    scaler = DictMultiScaler(scalers=_make_scalers(group, kind))
    reg = _make_regressor(kind, model_seed, n_jobs)
    start = perf_counter()
    reg.fit(scaler.fit_transform(feature_dict, idx=train_idx), y[train_idx])
    preds = reg.predict(scaler.transform(feature_dict, idx=val_idx))
    _, model_size = save_model((scaler, reg), model_id, model_dir, None, fold_number)
    return val_idx, preds, model_size, perf_counter() - start, model_id, fold_number


def _predict_one_model(model_id, directory, feature_specs, model_dir, fold):
    feature_dict = _load_feature_dict(directory, feature_specs)
    scaler, reg = read_model(model_id, model_dir, None, fold)
    start = perf_counter()
    preds = reg.predict(scaler.transform(feature_dict))
    return preds, perf_counter() - start, model_id


class TSCGlueRegressor(BaseRegressor):
    # NaNs are imputed in _prepare_x (see ``missing_values``), so aeon must let them through.
    _tags = {
        "capability:multivariate": True,
        "capability:missing_values": True,
        # Unequal lengths are made equal by FrontPadResample in _prepare_x.
        "capability:unequal_length": True,
        "X_inner_type": ["numpy3D", "np-list"],
    }

    def __init__(
        self,
        random_state=None,
        k_folds=10,
        n_jobs=1,
        verbose=0,
        n_repetitions=1,
        n_gpus=0,
        runs_dir=None,
        eval_metric="rmse",
        prune_constant=True,
        compute_dtype=None,
        predict_batch_size=None,
        n_jobs_per_model=2,
        missing_values="impute_mask",
        save_trace=False,
        drop_nonpositive_r2=True,
    ):
        assert n_gpus in (0, 1, -1), f"n_gpus must be 0, 1, or -1; got {n_gpus}"
        # How NaNs in X are handled, in fit and predict alike. See TSCGlueClassifier:
        # "impute_mask" imputes and appends a 0/1 mask channel for every channel that had a NaN
        # in the training data, "impute" only imputes, "error" raises on any NaN.
        assert missing_values in MISSING_VALUE_MODES, (
            f"missing_values must be one of {MISSING_VALUE_MODES}; got {missing_values!r}"
        )
        assert int(n_jobs_per_model) >= 1, (
            f"n_jobs_per_model must be at least 1; got {n_jobs_per_model}"
        )
        assert isinstance(eval_metric, str) and eval_metric in _METRICS, (
            f"eval_metric must be one of {sorted(_METRICS)}; got {eval_metric!r}"
        )
        assert predict_batch_size is None or predict_batch_size > 0, (
            f"predict_batch_size must be positive; got {predict_batch_size}"
        )
        super().__init__()
        self.random_state = random_state
        self.k_folds = int(k_folds)
        self.n_jobs = int(n_jobs)
        # Fold models run n_jobs // n_jobs_per_model at a time, each with n_jobs_per_model
        # threads (at most n_jobs).
        self.n_jobs_per_model = int(n_jobs_per_model)
        self.n_gpus = int(n_gpus)
        self.verbose = int(verbose)
        self.n_repetitions = int(n_repetitions)
        self.runs_dir = runs_dir
        self.eval_metric = eval_metric
        self.prune_constant = prune_constant
        self.compute_dtype = np.dtype(compute_dtype) if compute_dtype is not None else None
        self.predict_batch_size = predict_batch_size
        self.missing_values = missing_values
        # save_trace=True keeps the run folder (features, out-of-fold files) instead of
        # deleting it; cleanup() deletes everything.
        self.save_trace = save_trace
        # Base models with an out-of-fold R² <= 0 are no better than the mean and are left out
        # of the stack (the best one is always kept).
        self.drop_nonpositive_r2 = bool(drop_nonpositive_r2)

        self._batch_for_call = None
        self._n_predict_traces = 0
        self.feature_seed = np.random.default_rng(random_state)
        self._run_id = uuid.uuid4().hex[:16]
        self._base_dir = Path(
            ".", runs_dir if runs_dir is not None else "tscglue_runs", self._run_id
        )
        self._model_dir = self._base_dir / "models"
        self._tmpdir: Path | None = self._base_dir / "features_training"

        self.model_specs = self._build_model_specs()
        all_features: dict[str, FeatureSpec] = {}
        for spec in self.model_specs:
            for ft in spec.features:
                all_features.setdefault(ft.get_feature_id(), ft)
        self.features_list = list(all_features.values())

        self._oof_scores: list[dict] = []
        self._transform_times: list[dict] = []

    # ----------------- model specs -----------------

    def _get_seed(self) -> int:
        return int(self.feature_seed.integers(0, 2**31 - 1, dtype=np.int32))

    def _make_feature_spec(self, feature_name: str, group_rng: np.random.Generator) -> FeatureSpec:
        """Seedless for the deterministic transforms."""
        use_subprocess = feature_name not in ("multirocket", "rdst", "rstsf-random")
        support_gpu = feature_name in ("hydra", "mantis", "chronos2")
        if feature_name in ("quant", "mantis", "chronos2", "tsfresh"):
            return FeatureSpec(
                feature_name=feature_name, use_subprocess=use_subprocess, support_gpu=support_gpu
            )
        return FeatureSpec(
            feature_name=feature_name,
            feature_seed=int(group_rng.integers(0, 2**31 - 1)),
            use_subprocess=use_subprocess,
            support_gpu=support_gpu,
        )

    def _build_model_specs(self) -> list[ModelSpec]:
        """One FeatureSpec and seed per feature name, so each block is computed once and feeds
        every model that uses it."""
        group_rng = np.random.default_rng(self._get_seed())
        features: dict[str, FeatureSpec] = {}
        for name, (group, _) in _MODELS.items():
            for ft_name in _GROUPS[group]:
                if ft_name not in features:
                    features[ft_name] = self._make_feature_spec(ft_name, group_rng)
        specs = []
        for name, (group, _) in _MODELS.items():
            model_seed = self._get_seed()
            fold_rng = np.random.default_rng(model_seed)
            fold_seeds = tuple(
                int(fold_rng.integers(0, 2**31 - 1)) for _ in range(self.n_repetitions)
            )
            specs.append(
                ModelSpec(
                    model_name=name,
                    model_seed=model_seed,
                    level=0,
                    features=tuple(features[f] for f in _GROUPS[group]),
                    fold_seeds=fold_seeds,
                )
            )
        return specs

    # ----------------- unequal length and missing values -----------------

    def _equalize_length(self, X, fit=False):
        """Make a list of different-length series equal-length, before anything else.

        Fitted on train only when the train series differ in length; equal-length train
        data never gets a transformer, so its path is unchanged. A model fitted with one
        applies it to every X, equal-length or not.
        """
        unequal = not isinstance(X, np.ndarray) and len({np.shape(x)[-1] for x in X}) > 1
        if fit:
            self.length_transformer_ = FrontPadResample().fit(X) if unequal else None
        transformer = getattr(self, "length_transformer_", None)
        if transformer is not None:
            return transformer.transform(X)
        if unequal:
            raise ValueError(
                "X has series of different lengths but the model was fitted on equal-length series"
            )
        return X

    def _prepare_x(self, X, fit=False):
        """Apply ``missing_values`` to X: the array the rest of fit/predict works on.

        With ``fit=True`` this also records ``mask_channels_``, the channels that get a
        mask channel from then on.
        """
        X = np.asarray(self._equalize_length(X, fit))
        mode = self.missing_values
        if np.issubdtype(X.dtype, np.floating):
            missing = np.isnan(X)
            nan_channels = np.flatnonzero(missing.any(axis=(0, 2))).tolist()
        else:
            missing, nan_channels = None, []
        if nan_channels and mode == "error":
            raise ValueError(
                f"X has missing values in channels {nan_channels} and missing_values='error'"
            )
        if fit:
            self.mask_channels_ = nan_channels if mode == "impute_mask" else []
        mask_channels = getattr(self, "mask_channels_", [])
        if not fit and mode == "impute_mask":
            unmasked = sorted(set(nan_channels) - set(mask_channels))
            if unmasked:
                warnings.warn(
                    f"Channels {unmasked} have missing values at predict time but had none "
                    "during fit; they are imputed without a mask channel.",
                    UserWarning,
                    stacklevel=3,
                )
        if not nan_channels and not mask_channels:
            return X
        filled = impute_missing(X)
        if not mask_channels:
            return filled
        if missing is None:
            observed = np.ones((X.shape[0], len(mask_channels), X.shape[2]), dtype=filled.dtype)
        else:
            observed = (~missing[:, mask_channels]).astype(filled.dtype)
        return np.concatenate([filled, observed], axis=1)

    # ----------------- utils -----------------

    def _feature_device(self, ft: FeatureSpec) -> str:
        return "cuda" if self.n_gpus != 0 and ft.support_gpu else "cpu"

    def _total_jobs(self) -> int:
        return (os.cpu_count() or 1) if self.n_jobs == -1 else self.n_jobs

    def _threads_per_model(self) -> int:
        return min(self.n_jobs_per_model, self._total_jobs())

    def _n_workers(self) -> int:
        return max(1, self._total_jobs() // self._threads_per_model())

    def _resolve_batch_size(self, per_call) -> int | None:
        bs = self.predict_batch_size if per_call is None else per_call
        if bs is not None and bs <= 0:
            raise ValueError(f"predict_batch_size must be positive; got {bs}")
        return bs

    def _to_target(self, p):
        """Standardised predictions back to the units of y."""
        return p * self.y_std_ + self.y_mean_

    def _score(self, y, p) -> float:
        """``eval_metric`` of predictions ``p`` (standardised) against ``y``."""
        return _METRICS[self.eval_metric](y, self._to_target(p))

    def cleanup(self):
        if self._base_dir.exists():
            shutil.rmtree(self._base_dir)

    def summary(self, return_transforms: bool = False) -> list[dict]:
        if return_transforms:
            return self._transform_times + self._oof_scores
        return self._oof_scores

    # ----------------- features -----------------

    def fit_transform_features(self, X: np.ndarray, fit_start_time=None) -> None:
        os.makedirs(self._model_dir, exist_ok=True)
        directory = str(self._tmpdir)
        X_path = str(self._tmpdir / "X.npy")

        def _fit_one(ft):
            t0 = perf_counter()
            device = self._feature_device(ft)
            args = (
                ft.feature_name,
                ft.feature_seed,
                self.n_jobs,
                X_path,
                str(self._model_dir),
                directory,
                ft.get_feature_id(),
                self._dtype_,
            )
            tail = (device, self.prune_constant, len(getattr(self, "mask_channels_", [])))
            if ft.use_subprocess:
                _run_in_subprocess(
                    _fit_transform_in_subprocess, (*args, self.verbose, *tail)
                )
            else:
                _fit_transform_inline(*args, *tail)
            Xt = read_array(f"Xt_{ft.get_feature_id()}", directory)
            elapsed = perf_counter() - t0
            log(
                f"Fit+transformed {ft.get_feature_id()} [{device}] features {Xt.shape} "
                f"({Xt.nbytes / (1024 * 1024):.2f} MB) in {elapsed:.4f}s",
                level=1,
                start_time=fit_start_time,
                verbose=self.verbose,
            )
            self._transform_times.append(
                {"model": ft.get_feature_id(), "level": None, "train_time": [elapsed]}
            )

        self._run_lanes(_fit_one)

    def compute_features(self, X: np.ndarray, directory: str, start_time=None) -> None:
        X_path = f"{directory}/X.npy"

        def _transform_one(ft):
            t0 = perf_counter()
            args = (ft.get_feature_id(), X_path, str(self._model_dir), directory, self._dtype_)
            if ft.use_subprocess:
                _run_in_subprocess(_transform_in_subprocess, (*args, self.verbose))
            else:
                _transform_inline(*args)
            Xt = read_array(f"Xt_{ft.get_feature_id()}", directory)
            log(
                f"Computed {ft.get_feature_id()} [{self._feature_device(ft)}] features "
                f"{Xt.shape} in {perf_counter() - t0:.4f}s",
                level=1,
                start_time=start_time,
                verbose=self.verbose,
            )

        self._run_lanes(_transform_one)

    def _run_lanes(self, run_one) -> None:
        """Run ``run_one`` on every feature: the GPU features on a thread of their own while
        the main thread does the CPU ones, or all in turn without a GPU."""
        if self.n_gpus == 0:
            for ft in self.features_list:
                run_one(ft)
            return
        gpu_features, cpu_features = FeatureSpec.split_lanes(self.features_list)
        gpu_error: list[BaseException] = []

        def _run_gpu_queue():
            try:
                for ft in gpu_features:
                    run_one(ft)
            except Exception as e:
                gpu_error.append(e)

        gpu_thread = threading.Thread(target=_run_gpu_queue, daemon=True)
        gpu_thread.start()
        for ft in cpu_features:
            run_one(ft)
        gpu_thread.join()
        if gpu_error:
            raise RuntimeError("GPU feature extraction failed") from gpu_error[0]

    # ----------------- training -----------------

    def _fit(self, X, y):
        fit_start = perf_counter()
        X = self._prepare_x(X, fit=True)
        y = np.asarray(y, dtype=float)
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) or 1.0
        z = (y - self.y_mean_) / self.y_std_  # every model works on the standardised target
        self._dtype_ = self.compute_dtype if self.compute_dtype is not None else X.dtype
        n_torch, n_smi = count_gpus()
        log(
            f"Starting fit, run_dir={self._base_dir}, n_jobs={self.n_jobs}, n_gpus={self.n_gpus} "
            f"(torch {n_torch}, smi {n_smi}), eval_metric={self.eval_metric}",
            level=1,
            start_time=fit_start,
            verbose=self.verbose,
        )
        os.makedirs(self._model_dir, exist_ok=True)
        os.makedirs(self._tmpdir, exist_ok=True)
        save_array(X, "X", str(self._tmpdir), dtype=self._dtype_)
        save_array(z, "y", str(self._tmpdir))

        mp_ctx = multiprocessing.get_context("forkserver")
        try:
            with ProcessPoolExecutor(max_workers=self._n_workers(), mp_context=mp_ctx) as executor:
                for _ in range(self._n_workers()):
                    executor.submit(_noop)
                self.fit_transform_features(X, fit_start_time=fit_start)
                stacker_fold_seed = self._get_seed()

                oof, train_times = self._fit_base_models(executor, z, fit_start)
                r2 = {m: r2_score(y, self._to_target(oof[m])) for m in oof}
                self.kept_models_ = (
                    [m for m in oof if r2[m] > 0] if self.drop_nonpositive_r2 else list(oof)
                )
                if not self.kept_models_:
                    self.kept_models_ = [max(r2, key=r2.get)]
                for m in oof:
                    self._oof_scores.append(
                        {
                            "model": m,
                            "level": 0,
                            "kept": m in self.kept_models_,
                            "eval_metric": self.eval_metric,
                            "oof_score": self._score(y, oof[m]),
                            "train_time": train_times[m],
                        }
                    )
                log(
                    f"Kept {len(self.kept_models_)} of {len(oof)} base models",
                    level=1,
                    start_time=fit_start,
                    verbose=self.verbose,
                )

                stats = _series_stats(X)
                stack_oof = self._fit_stackers(oof, z, stats, stacker_fold_seed, fit_start)
                for m, p in stack_oof.items():
                    self._oof_scores.append(
                        {"model": m, "level": 1, "kept": True, "eval_metric": self.eval_metric,
                         "oof_score": self._score(y, p)}
                    )

                members = self.kept_models_ + list(stack_oof)
                matrix = np.column_stack(
                    [oof[m] for m in self.kept_models_] + [stack_oof[m] for m in stack_oof]
                )
                self.blend_members_ = members
                self.blend_ = CaruanaRegressor(
                    metric="mae" if self.eval_metric == "mae" else "rmse"
                ).fit(matrix, z)
                self._oof_scores.append(
                    {"model": "blend", "level": 2, "kept": True, "eval_metric": self.eval_metric,
                     "oof_score": self._score(y, self.blend_.predict(matrix))}
                )
                weights = ", ".join(
                    f"{m}={w:.2f}" for m, w in zip(members, self.blend_.weights_) if w > 0
                )
                log(f"Fitted the blend: {weights}", level=1, start_time=fit_start,
                    verbose=self.verbose)
                self.oof_predictions_ = {
                    m: self._to_target(p)
                    for m, p in {**oof, **stack_oof, "blend": self.blend_.predict(matrix)}.items()
                }
                log("Fit complete", level=1, start_time=fit_start, verbose=self.verbose)
        finally:
            if not self.save_trace and self._tmpdir and self._tmpdir.exists():
                shutil.rmtree(self._tmpdir)
                self._tmpdir = None
            if self.save_trace and self._tmpdir:
                self.features_training_dir_ = str(self._tmpdir)

    def _fit_base_models(self, executor, z, fit_start):
        """Fold-train every base model. Returns ``({model id: out-of-fold predictions},
        {model id: train times})``, in the standardised units."""
        n = len(z)
        tasks = []
        for spec in self.model_specs:
            fold_rng = np.random.default_rng(spec.model_seed)
            fold_counter = 0
            for fold_seed in spec.fold_seeds:
                folds = generate_folds(
                    z, n_splits=self.k_folds, n_repetitions=1, random_state=fold_seed
                )
                for train_idx, val_idx in folds:
                    tasks.append(
                        (
                            fold_counter,
                            spec.get_model_id(),
                            spec.model_name,
                            train_idx,
                            val_idx,
                            int(fold_rng.integers(0, 2**31 - 1)),
                            str(self._tmpdir),
                            list(spec.features),
                            str(self._model_dir),
                            self._threads_per_model(),
                        )
                    )
                    fold_counter += 1
        tasks = fold_major(tasks, fold_index=0)
        log(
            f"Starting training with {min(self._n_workers(), len(tasks))} workers for "
            f"{len(tasks)} fold models",
            level=2,
            start_time=fit_start,
            verbose=self.verbose,
        )
        futures = {executor.submit(_train_one_model, *t): t for t in tasks}
        total = {s.get_model_id(): np.zeros(n) for s in self.model_specs}
        count = {s.get_model_id(): np.zeros(n) for s in self.model_specs}
        times: dict[str, list[float]] = defaultdict(list)
        for future in as_completed(futures):
            task = futures[future]
            try:
                val_idx, preds, model_size, dur, model_id, fold = future.result()
            except Exception as e:
                raise RuntimeError(
                    f"Worker failed during training {task[1]} fold {task[0]}: {e}"
                ) from e
            total[model_id][val_idx] += preds
            count[model_id][val_idx] += 1
            times[model_id].append(dur)
            log(
                f"Trained {model_id} in {dur:.4f}s for f-{fold} "
                f"({model_size / (1024 * 1024):.2f} MB)",
                level=2,
                start_time=fit_start,
                verbose=self.verbose,
            )
        return {m: total[m] / count[m] for m in total}, times

    def _stack_input(self, name, matrix, stats):
        """What a stacker sees: the base models' predictions, and for some the series stats."""
        return np.hstack([matrix, stats]) if name in _STATS_STACKERS else matrix

    def _fit_stackers(self, oof, z, stats, stacker_fold_seed, fit_start):
        """Fold-train the stackers on the kept base models' out-of-fold predictions (and, for
        some, the statistics of the series). Returns ``{stacker name: out-of-fold
        predictions}``."""
        matrix = np.column_stack([oof[m] for m in self.kept_models_])
        splits = generate_folds(
            z, n_splits=self.k_folds, n_repetitions=1, random_state=stacker_fold_seed
        )
        self.stack_models_: dict[str, list] = {}
        stack_oof = {}
        for name, kind in _STACKERS.items():
            seed = self._get_seed()
            pred = np.zeros(len(z))
            fitted = []
            data = self._stack_input(name, matrix, stats)
            for train_idx, val_idx in splits:
                model = _make_stacker(kind, seed, self._total_jobs())
                model.fit(data[train_idx], z[train_idx])
                pred[val_idx] = model.predict(data[val_idx])
                fitted.append(model)
            self.stack_models_[name] = fitted
            stack_oof[name] = pred
            log(f"Trained stacker {name}", level=2, start_time=fit_start, verbose=self.verbose)
        return stack_oof

    # ----------------- prediction -----------------

    # aeon marks predict typing.final, but its _predict hook takes X alone, so overriding is
    # the only way through for a per-call argument.
    def predict(self, X, predict_batch_size=None):
        self._batch_for_call = predict_batch_size
        try:
            return super().predict(X)
        finally:
            self._batch_for_call = None

    def _predict(self, X):
        out = self._predict_per_model_prepared(self._prepare_x(X), self._batch_for_call)
        return out["blend"]

    def predict_per_model(self, X, predict_batch_size=None) -> dict[str, np.ndarray]:
        """Predictions of the kept base models, the stackers and the blend (key ``blend``), in
        the units of y. ``predict_batch_size`` caps how many cases are in flight at once."""
        return self._predict_per_model_prepared(self._prepare_x(X), predict_batch_size)

    def _predict_per_model_prepared(self, X, predict_batch_size=None) -> dict[str, np.ndarray]:
        predict_start = perf_counter()
        batch_size = self._resolve_batch_size(predict_batch_size)
        n_samples = X.shape[0]
        mp_ctx = multiprocessing.get_context("forkserver")
        # One executor for the whole call, so forkserver warmup is paid once.
        with ProcessPoolExecutor(max_workers=self._n_workers(), mp_context=mp_ctx) as executor:
            for _ in range(self._n_workers()):
                executor.submit(_noop)
            if batch_size is None or batch_size >= n_samples:
                parts = [self._predict_batch(X, executor, predict_start)]
            else:
                parts = [
                    self._predict_batch(X[start : start + batch_size], executor, predict_start)
                    for start in range(0, n_samples, batch_size)
                ]
        return {m: self._to_target(np.concatenate([p[m] for p in parts])) for m in parts[0]}

    def _predict_batch(self, X, executor, predict_start) -> dict[str, np.ndarray]:
        """One pass of the predict pipeline over ``X``, in the standardised units. The feature
        files are removed before returning (kept in ``predict_<i>/`` with ``save_trace``)."""
        if self.save_trace:
            trace_dir = self._base_dir / f"predict_{self._n_predict_traces}"
            self._n_predict_traces += 1
        else:
            trace_dir = self._base_dir
        features_infer = trace_dir / "features_inference"
        os.makedirs(features_infer, exist_ok=True)
        try:
            save_array(X, "X", str(features_infer), dtype=self._dtype_)
            self.compute_features(X, str(features_infer), start_time=predict_start)

            kept = set(self.kept_models_)
            tasks = [
                (spec.get_model_id(), str(features_infer), list(spec.features),
                 str(self._model_dir), fold)
                for spec in self.model_specs
                if spec.get_model_id() in kept
                for fold in range(self.k_folds * spec.n_repetitions)
            ]
            tasks = fold_major(tasks, fold_index=4)
            futures = {executor.submit(_predict_one_model, *t): t for t in tasks}
            total = {m: np.zeros(X.shape[0]) for m in self.kept_models_}
            count = dict.fromkeys(self.kept_models_, 0)
            for future in as_completed(futures):
                try:
                    preds, dur, model_id = future.result()
                except Exception as e:
                    raise RuntimeError(
                        f"Worker failed during prediction {futures[future][0]}: {e}"
                    ) from e
                total[model_id] += preds
                count[model_id] += 1
                log(f"Predicted {model_id} in {dur:.4f}s", level=2, start_time=predict_start,
                    verbose=self.verbose)
            out = {m: total[m] / count[m] for m in self.kept_models_}

            matrix = np.column_stack([out[m] for m in self.kept_models_])
            stats = _series_stats(X)
            for name, fitted in self.stack_models_.items():
                data = self._stack_input(name, matrix, stats)
                out[name] = np.mean([model.predict(data) for model in fitted], axis=0)
            members = np.column_stack([out[m] for m in self.blend_members_])
            out["blend"] = self.blend_.predict(members)
            if self.save_trace:
                for name, p in out.items():
                    save_array(self._to_target(p), f"pred_{name}", str(trace_dir))
            return out
        finally:
            if not self.save_trace and features_infer.exists():
                shutil.rmtree(features_infer)


def _make_stacker(kind, seed, n_jobs):
    if kind == "etr":
        return ExtraTreesRegressor(n_estimators=200, random_state=seed, n_jobs=n_jobs)
    if kind == "rf":
        return RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=n_jobs)
    if kind == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPRegressorThreadLimited(
                hidden_layer_sizes=(32,), alpha=1e-2, max_iter=1000, random_state=seed,
                n_jobs=n_jobs,
            ),
        )
    return _make_regressor(kind, seed, n_jobs)
