import multiprocessing
import os
import threading
import shutil
import uuid
import warnings
from collections import defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import polars as pl
from aeon.classification.base import BaseClassifier
from aeon.transformations.collection.convolution_based import MultiRocket
from aeon.transformations.collection.convolution_based._hydra import HydraTransformer
from aeon.transformations.collection.feature_based import TSFresh
from aeon.transformations.collection.interval_based import QUANTTransformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold, chi2
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from tscglue import utils
from tscglue.drcif_features import DrCIFExtractor
from tscglue.features_gpu import HydraTransformerDevice
from tscglue.heads import Blend, blend_candidates
from tscglue.interval_models import RSTSFRandomTransformer
from tscglue.models_tsfm import Chronos2Embedding, MantisEmbedding
from tscglue.rdst_features import RDSTFloat64
from tscglue.tabular import (
    AutoSelectKBestClassifier,
    MLPClassifierThreadLimited,
    NoScaler,
    RareClassSafeLogisticCV,
    RidgeClassifierCVDecisionProba,
    SparseScaler,
)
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
    score_predictions,
)
from tscglue.weasel_features import WEASELTransformerV2Unsupervised


MODELS_DICTIONARY = {
    "quant-etc": (
        {"quant": NoScaler},
        lambda seed=None, n_jobs=1, **_: ExtraTreesClassifier(
            n_estimators=200,
            max_features=0.1,
            criterion="entropy",
            random_state=seed,
            n_jobs=n_jobs,
        ),
    ),
    "rdst-p-ridgecv": (
        {"rdst": StandardScaler},
        lambda n_jobs=1, **_: RidgeClassifierCVDecisionProba(
            alphas=np.logspace(-4, 4, 20), n_jobs=n_jobs
        ),
    ),
    "probability-ridgecv": (
        {"probabilities": StandardScaler},
        lambda n_jobs=1, **_: RidgeClassifierCVDecisionProba(
            alphas=np.logspace(-3, 3, 20), n_jobs=n_jobs
        ),
    ),
    "probability-ridgecv-balanced": (
        {"probabilities": StandardScaler},
        lambda n_jobs=1, **_: RidgeClassifierCVDecisionProba(
            alphas=np.logspace(-3, 3, 20), class_weight="balanced", n_jobs=n_jobs
        ),
    ),
    "probability-logisticcv": (
        {"probabilities": StandardScaler},
        lambda n_jobs=1, **_: RareClassSafeLogisticCV(Cs=np.logspace(-3, 3, 20), n_jobs=n_jobs),
    ),
    "probability-logisticcv-balanced": (
        {"probabilities": StandardScaler},
        lambda n_jobs=1, **_: RareClassSafeLogisticCV(
            Cs=np.logspace(-3, 3, 20), class_weight="balanced", n_jobs=n_jobs
        ),
    ),
    "probability-et": (
        {"probabilities": NoScaler},
        lambda seed=None, n_jobs=1, **_: ExtraTreesClassifier(
            n_estimators=1000,
            random_state=seed,
            n_jobs=n_jobs,
        ),
    ),
    "probability-et-balanced": (
        {"probabilities": NoScaler},
        lambda seed=None, n_jobs=1, **_: ExtraTreesClassifier(
            n_estimators=1000,
            class_weight="balanced",
            random_state=seed,
            n_jobs=n_jobs,
        ),
    ),
    "probability-rf": (
        {"probabilities": NoScaler},
        lambda seed=None, n_jobs=1, **_: RandomForestClassifier(
            n_estimators=200, random_state=seed, n_jobs=n_jobs
        ),
    ),
    "probability-rf-balanced": (
        {"probabilities": NoScaler},
        lambda seed=None, n_jobs=1, **_: RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=n_jobs
        ),
    ),
    "probability-nn": (
        {"probabilities": StandardScaler},
        lambda seed=None, n_jobs=1, **_: MLPClassifierThreadLimited(
            hidden_layer_sizes=(100,), max_iter=500, random_state=seed, n_jobs=n_jobs
        ),
    ),
    "multirockethydra-bestk-p-ridgecv": (
        {"hydra": SparseScaler, "multirocket": StandardScaler},
        lambda prepruned_features=False, n_jobs=1, **_: AutoSelectKBestClassifier(
            variance_filter=not prepruned_features, n_jobs=n_jobs
        ),
    ),
    "weasel-bestk-p-ridgecv": (
        {"weasel": NoScaler},
        lambda prepruned_features=False, n_jobs=1, **_: AutoSelectKBestClassifier(
            k=30000, score_func=chi2, variance_filter=not prepruned_features, n_jobs=n_jobs
        ),
    ),
    "fm-p-ridgecv": (
        {"mantis": StandardScaler, "chronos2": StandardScaler},
        lambda n_jobs=1, **_: RidgeClassifierCVDecisionProba(
            alphas=np.logspace(-3, 3, 10), n_jobs=n_jobs
        ),
    ),
    "rstsf-random-etc": (
        {"rstsf-random": NoScaler},
        lambda seed=None, n_jobs=1, **_: ExtraTreesClassifier(
            n_estimators=200,
            criterion="entropy",
            class_weight="balanced",
            max_features="sqrt",
            n_jobs=n_jobs,
            random_state=seed,
        ),
    ),
    "multirockethydra-etc": (
        {"hydra": NoScaler, "multirocket": NoScaler},
        lambda seed=None, n_jobs=1, **_: ExtraTreesClassifier(
            n_estimators=200,
            criterion="entropy",
            max_features="sqrt",
            random_state=seed,
            n_jobs=n_jobs,
        ),
    ),
    "rdst-etc": (
        {"rdst": NoScaler},
        lambda seed=None, n_jobs=1, **_: ExtraTreesClassifier(
            n_estimators=200,
            criterion="entropy",
            max_features="sqrt",
            random_state=seed,
            n_jobs=n_jobs,
        ),
    ),
    "fm-etc": (
        {"mantis": NoScaler, "chronos2": NoScaler},
        lambda seed=None, n_jobs=1, **_: ExtraTreesClassifier(
            n_estimators=200,
            criterion="entropy",
            max_features="sqrt",
            random_state=seed,
            n_jobs=n_jobs,
        ),
    ),
    "weasel-etc": (
        {"weasel": NoScaler},
        lambda seed=None, n_jobs=1, **_: ExtraTreesClassifier(
            n_estimators=200,
            criterion="entropy",
            max_features="sqrt",
            random_state=seed,
            n_jobs=n_jobs,
        ),
    ),
    "quant-p-ridgecv": (
        {"quant": StandardScaler},
        lambda n_jobs=1, **_: RidgeClassifierCVDecisionProba(
            alphas=np.logspace(-3, 3, 10), n_jobs=n_jobs
        ),
    ),
    "rstsf-random-p-ridgecv": (
        {"rstsf-random": StandardScaler},
        lambda n_jobs=1, **_: RidgeClassifierCVDecisionProba(
            alphas=np.logspace(-3, 3, 10), n_jobs=n_jobs
        ),
    ),
}


# How TSCGlueEnhancedV4 treats NaNs in X (the ``missing_values`` parameter).
MISSING_VALUE_MODES = ("impute_mask", "impute", "error")

# Fold label of the single model file optimize_for_inference writes for a merged model.
MERGED_FOLD = "merged"


def impute_missing(X: np.ndarray) -> np.ndarray:
    """Fill NaNs in a (n_cases, n_channels, n_timepoints) array, one series at a time.

    Interior gaps are linearly interpolated, leading and trailing gaps take the nearest
    observed value, and a series with no observed value at all becomes 0. Returns ``X``
    itself when it holds no NaN, otherwise a filled copy.
    """
    X = np.asarray(X)
    if not np.issubdtype(X.dtype, np.floating):
        return X
    missing = np.isnan(X)
    if not missing.any():
        return X
    out = X.copy()
    t = np.arange(X.shape[-1])
    for i, c in zip(*np.nonzero(missing.any(axis=-1))):
        observed = ~missing[i, c]
        out[i, c] = np.interp(t, t[observed], X[i, c, observed]) if observed.any() else 0.0
    return out


def duplicate_single_case_classes(X, y) -> tuple[np.ndarray, np.ndarray, list]:
    """Append a copy of the training case of every class that has exactly one.

    Fold training needs at least 2 cases per class, so that every training part keeps every
    class. As in AutoGluon's ``augment_rare_classes``, a 1-case class gets one identical copy,
    and the two copies land in different folds. Returns ``(X, y, duplicated_labels)``, with
    ``X`` and ``y`` unchanged when no class has a single case.
    """
    y = np.asarray(y)
    labels, counts = np.unique(y, return_counts=True)
    single = labels[counts == 1]
    if len(single) == 0:
        return X, y, []
    idx = np.flatnonzero(np.isin(y, single))
    X = np.asarray(X)
    return np.concatenate([X, X[idx]]), np.concatenate([y, y[idx]]), single.tolist()


def get_model_v6(name, seed=None, n_jobs=1, model_dir=None, prepruned_features=False, **kwargs):
    """Returns (DictMultiScaler, classifier) for feature and stacking models."""
    if name not in MODELS_DICTIONARY:
        raise ValueError(f"Unknown model name: {name}")
    scalers, head = MODELS_DICTIONARY[name]
    scaler = DictMultiScaler(scalers={feat: cls() for feat, cls in scalers.items()})
    clf = head(
        seed=seed,
        n_jobs=n_jobs,
        model_dir=model_dir,
        prepruned_features=prepruned_features,
        **kwargs,
    )
    return scaler, clf


def get_feature_transformer(
    feature_type: str,
    seed: int,
    n_jobs: int = 1,
    device: str = "cpu",
    n_mask_channels: int = 0,
):
    match feature_type:
        case "multirocket":
            return MultiRocket(n_jobs=n_jobs, random_state=seed)
        case "rdst":
            return RDSTFloat64(n_jobs=n_jobs, random_state=seed)
        case "quant":
            return QUANTTransformer()
        case "hydra":
            if device != "cpu":
                # HydraTransformerDevice takes no n_jobs -- the device path has no CPU
                # work worth budgeting.
                return HydraTransformerDevice(random_state=seed, device=device)
            return HydraTransformer(n_jobs=n_jobs, random_state=seed)
        case "mantis":
            return MantisEmbedding(device=device, n_mask_channels=n_mask_channels)
        case "chronos2":
            return Chronos2Embedding(device=device, n_mask_channels=n_mask_channels)
        case "tsfresh":
            return TSFresh(default_fc_parameters="efficient", n_jobs=n_jobs)
        case "rstsf-random":
            return RSTSFRandomTransformer(n_jobs=n_jobs, random_state=seed)
        case "drcif":
            return DrCIFExtractor(random_state=seed, n_jobs=n_jobs)
        case "weasel":
            return WEASELTransformerV2Unsupervised(random_state=seed, n_jobs=n_jobs)
        case _:
            raise ValueError(f"Unknown feature transformer type: {feature_type}")


def _transform_in_subprocess(
    feature_id, X_path, model_dir, output_dir, dtype=np.float64, verbose=0
):
    X = np.load(X_path, allow_pickle=True)
    transformer = read_model(f"transformer_{feature_id}", model_dir)
    t0 = perf_counter()
    Xt = transformer.transform(X)
    if verbose >= 3:
        print(f"[subprocess] transform {feature_id}: {perf_counter() - t0:.4f}s")
    if dtype is not None:
        Xt = np.asarray(Xt, dtype=dtype)
    save_array(Xt, f"Xt_{feature_id}", output_dir)


def _wrap_variance_filter(transformer):
    return Pipeline([("features", transformer), ("var", VarianceThreshold())])


def _fit_transform_in_subprocess(
    feature_name,
    feature_seed,
    n_jobs,
    X_path,
    model_dir,
    output_dir,
    feature_id,
    dtype=np.float64,
    verbose=0,
    device="cpu",
    variance_filter=False,
    n_mask_channels=0,
):
    X = np.load(X_path, allow_pickle=True)
    transformer = get_feature_transformer(
        feature_name,
        seed=feature_seed,
        n_jobs=n_jobs,
        device=device,
        n_mask_channels=n_mask_channels,
    )
    if variance_filter:
        transformer = _wrap_variance_filter(transformer)
    t0 = perf_counter()
    Xt = transformer.fit_transform(X)
    if verbose >= 3:
        print(f"[subprocess] fit_transform {feature_id}: {perf_counter() - t0:.4f}s")
    save_model(transformer, f"transformer_{feature_id}", model_dir)
    if dtype is not None:
        Xt = np.asarray(Xt, dtype=dtype)
    save_array(Xt, f"Xt_{feature_id}", output_dir)


def _transform_inline(feature_id, X_path, model_dir, output_dir, dtype=np.float64):
    X = np.load(X_path, allow_pickle=True)
    transformer = read_model(f"transformer_{feature_id}", model_dir)
    Xt = transformer.transform(X)
    if dtype is not None:
        Xt = np.asarray(Xt, dtype=dtype)
    save_array(Xt, f"Xt_{feature_id}", output_dir)


def _fit_transform_inline(
    feature_name,
    feature_seed,
    n_jobs,
    X_path,
    model_dir,
    output_dir,
    feature_id,
    dtype=np.float64,
    device="cpu",
    variance_filter=False,
    n_mask_channels=0,
):
    X = np.load(X_path, allow_pickle=True)
    transformer = get_feature_transformer(
        feature_name,
        seed=feature_seed,
        n_jobs=n_jobs,
        device=device,
        n_mask_channels=n_mask_channels,
    )
    if variance_filter:
        transformer = _wrap_variance_filter(transformer)
    Xt = transformer.fit_transform(X)
    save_model(transformer, f"transformer_{feature_id}", model_dir)
    if dtype is not None:
        Xt = np.asarray(Xt, dtype=dtype)
    save_array(Xt, f"Xt_{feature_id}", output_dir)


def _load_feature_dict_v10(directory, feature_specs):
    """Load feature arrays using read_array with (feat_type, repetition) specs."""
    feature_dict = {}
    for feat_spec in feature_specs:
        feat_id = feat_spec.get_feature_id()
        feature_dict[feat_spec.feature_name] = read_array(f"Xt_{feat_id}", directory)
    return feature_dict


def _predict_one_model_v10(
    model_id, model_name, directory, feature_specs, model_dir, fold, n_jobs=None
):
    """Prediction function - loads model from disk, loads data via read_array.

    ``n_jobs``, if given, replaces the model's own ``n_jobs`` for this prediction.
    """
    feature_dict = _load_feature_dict_v10(directory, feature_specs)

    scaler, clf = read_model(model_id, model_dir, None, fold)
    if n_jobs is not None:
        clf.n_jobs = n_jobs
    start_predict = perf_counter()

    proba = clf.predict_proba(scaler.transform(feature_dict))

    predict_dur = perf_counter() - start_predict
    return (proba, clf.classes_, predict_dur, model_id)


def _train_one_model_v10(
    fold_number,
    model_id,
    model_name,
    train_idx,
    val_idx,
    model_seed,
    directory,
    feature_specs,
    model_dir,
    model_kwargs=None,
):
    """Training function - loads data via read_array, saves model to disk."""
    y = read_array("y", directory)
    feature_dict = _load_feature_dict_v10(directory, feature_specs)

    scaler, clf = get_model_v6(model_name, seed=model_seed, model_dir=model_dir, **(model_kwargs or {}))
    start_train = perf_counter()

    clf.fit(scaler.fit_transform(feature_dict, idx=train_idx), y[train_idx])
    proba = clf.predict_proba(scaler.transform(feature_dict, idx=val_idx))
    _, model_size = save_model((scaler, clf), model_id, model_dir, None, fold_number)

    train_dur = perf_counter() - start_train
    return (train_idx, val_idx, proba, clf.classes_, model_size, train_dur, model_id, fold_number)


class TSCGlueEnhancedV4(BaseClassifier):
    # NaNs are imputed in _prepare_x (see ``missing_values``), so aeon must let them through.
    _tags = {"capability:multivariate": True, "capability:missing_values": True}

    MEAN_STACKER_NAME = "probability-stack-mean"
    BALANCED_MEAN_STACKER_NAME = "probability-stack-mean-balanced"
    # Kept out of the means: ridge softmax probabilities are under-confident (decision
    # values sit near [-1, 1]), so averaging them in untempered pulls the mean toward uniform.
    MEAN_STACKER_EXCLUDE = ("probability-ridgecv", "probability-ridgecv-balanced")

    # TODO remove: duplicates the scaler keys in MODELS_DICTIONARY. Keep the
    # (multirocket, hydra) order when replacing it, feature seeds are drawn in it.
    def _get_feature_names(self, model_name: str) -> tuple[str, ...]:
        """Return required feature type names for a model."""
        if model_name in ("multirockethydra-bestk-p-ridgecv", "multirockethydra-etc"):
            return ("multirocket", "hydra")
        elif model_name in ("quant-etc", "quant-p-ridgecv"):
            return ("quant",)
        elif model_name in ("rdst-p-ridgecv", "rdst-etc"):
            return ("rdst",)
        elif model_name in ("rstsf-random-etc", "rstsf-random-p-ridgecv"):
            return ("rstsf-random",)
        elif model_name in ("fm-p-ridgecv", "fm-etc"):
            return ("mantis", "chronos2")
        elif model_name in ("weasel-bestk-p-ridgecv", "weasel-etc"):
            return ("weasel",)
        else:
            raise ValueError(f"Unknown model {model_name}")

    def _make_feature_spec(self, feature_name: str, group_rng: np.random.Generator) -> FeatureSpec:
        """Create a single FeatureSpec. Seedless for deterministic transforms like quant."""
        use_subprocess = feature_name not in ("multirocket", "rdst", "rstsf-random")
        support_gpu = feature_name in ("hydra", "mantis", "chronos2")
        if feature_name in ("quant", "mantis", "chronos2"):
            return FeatureSpec(
                feature_name=feature_name,
                use_subprocess=use_subprocess,
                support_gpu=support_gpu,
            )
        return FeatureSpec(
            feature_name=feature_name,
            feature_seed=int(group_rng.integers(0, 2**31 - 1)),
            use_subprocess=use_subprocess,
            support_gpu=support_gpu,
        )

    def build_model_specs(self, model_names: list[str]) -> list[ModelSpec]:
        """Build ModelSpec list from a flat list of model names.

        Models are accumulated into groups that share feature seeds.
        A duplicate model name starts a new group.
        """
        # Split flat list into groups: a new group starts when a name is repeated
        groups: list[list[str]] = []
        seen: set[str] = set()
        for name in model_names:
            if name in seen:
                groups.append([])
                seen = set()
            if not groups:
                groups.append([])
            groups[-1].append(name)
            seen.add(name)

        all_models: list[ModelSpec] = []
        for group in groups:
            group_rng = np.random.default_rng(self._get_feature_seed())

            # Build FeatureSpecs per group, deduped by feature name within group
            group_features: dict[str, FeatureSpec] = {}
            for model_name in group:
                for ft_name in self._get_feature_names(model_name):
                    if ft_name not in group_features:
                        group_features[ft_name] = self._make_feature_spec(ft_name, group_rng)

            for model_name in group:
                features = tuple(
                    group_features[ft_name] for ft_name in self._get_feature_names(model_name)
                )
                model_seed = self._get_feature_seed()
                fold_seed_rng = np.random.default_rng(model_seed)
                fold_seeds = tuple(
                    int(fold_seed_rng.integers(0, 2**31 - 1)) for _ in range(self.n_repetitions)
                )
                spec = ModelSpec(
                    model_name=model_name,
                    model_seed=model_seed,
                    level=0,
                    features=features,
                    fold_seeds=fold_seeds,
                )
                all_models.append(spec)

        return all_models

    def __init__(
        self,
        random_state=None,
        k_folds=10,
        n_jobs=1,
        verbose=0,
        n_repetitions=1,
        n_gpus=0,
        runs_dir=None,
        eval_metric="accuracy",
        preset="medium",
        prune_constant=True,
        compute_dtype=None,
        predict_batch_size=None,
        fold_method="round-robin",
        n_jobs_per_model=2,
        missing_values="impute_mask",
        save_trace=False,
    ):
        assert n_gpus in (0, 1, -1), f"n_gpus must be 0, 1, or -1; got {n_gpus}"
        # How NaNs in X are handled, in fit and predict alike:
        # "impute_mask" (default): impute (see impute_missing), then append a 0/1 mask
        #     channel (1 = observed, 0 = imputed) for every channel that had a NaN in the
        #     training data. Those channels are stored in ``mask_channels_`` and get their
        #     mask at predict time too; a channel that only has NaNs at predict time is
        #     imputed without a mask, with a warning. Channels must keep their order.
        #     Training data without NaNs gets no mask, so it runs exactly as without this.
        # "impute": impute only, never add mask channels.
        # "error": raise a ValueError on any NaN.
        assert missing_values in MISSING_VALUE_MODES, (
            f"missing_values must be one of {MISSING_VALUE_MODES}; got {missing_values!r}"
        )
        assert int(n_jobs_per_model) >= 1, (
            f"n_jobs_per_model must be at least 1; got {n_jobs_per_model}"
        )
        assert eval_metric in _VALID_EVAL_METRICS, (
            f"eval_metric must be one of {_VALID_EVAL_METRICS}; got {eval_metric!r}"
        )
        # "round-robin" (default): stratified round-robin folds for any class size.
        # "stratified-kfold": StratifiedKFold, unstratified KFold when every class is smaller
        # than k_folds.
        assert fold_method in utils.FOLD_METHODS, (
            f"fold_method must be one of {utils.FOLD_METHODS}; got {fold_method!r}"
        )
        assert preset in _ENHANCED_PRESETS, (
            f"preset must be one of {_ENHANCED_PRESETS}; got {preset!r}"
        )
        super().__init__()
        self.preset = preset
        self.prune_constant = prune_constant

        if preset == "low":
            self.model_names = list(_ENHANCED_LOW_MODELS)
            # Only one stacker is trained here, so the served head has to be
            # known pre-fit rather than picked from fitted candidates.
            self.stacking_models = [_ENHANCED_SERVED_HEAD[(preset, eval_metric)]]
        elif preset == "medium":
            self.model_names = list(_ENHANCED_MEDIUM_MODELS)
            self.stacking_models = list(_ENHANCED_PLAIN_STACKERS)
        else:  # high, best (= high, served through the wmean-T-ll-L2 blend)
            self.model_names = list(_ENHANCED_HIGH_MODELS)
            self.stacking_models = list(_ENHANCED_HIGH_STACKERS)

        self.k_folds = int(k_folds)
        self.fold_method = fold_method
        self.random_state = random_state
        self.n_jobs = int(n_jobs)
        # Fold models run n_jobs // n_jobs_per_model at a time, each with n_jobs_per_model
        # threads (at most n_jobs): fewer models in RAM at once on the same cores.
        self.n_jobs_per_model = int(n_jobs_per_model)
        self.n_gpus = int(n_gpus)
        # save_trace=True keeps the intermediate files in the run folder instead of deleting
        # them (for debugging and offline stacker/blend experiments):
        #   features_training/: X, y, the transform of every feature block (Xt_*), the
        #       out-of-fold probabilities of every base model and stacker (pred_*) and the
        #       stacking matrix (Xt_probabilities); see get_oof_predictions.
        #   predict_<i>/ (one per predict pass, or per batch with predict_batch_size):
        #       the test transforms (features_inference/), the stacking matrix (features/)
        #       and the test probabilities of every base model and stacker (pred_*).
        # The feature transforms can take several GB per run; cleanup() deletes everything.
        self.save_trace = save_trace
        self._n_predict_traces = 0
        self.verbose = int(verbose)
        self.n_repetitions = int(n_repetitions)
        self.compute_dtype = np.dtype(compute_dtype) if compute_dtype is not None else None
        self.runs_dir = runs_dir
        self.eval_metric = eval_metric
        assert predict_batch_size is None or predict_batch_size > 0, (
            f"predict_batch_size must be positive; got {predict_batch_size}"
        )
        self.predict_batch_size = predict_batch_size
        self._batch_for_call = None
        self.missing_values = missing_values

        self.cv_splits = None
        self.feature_seed = np.random.default_rng(random_state)

        self._run_id = uuid.uuid4().hex[:16]
        self._base_dir = Path(
            ".", runs_dir if runs_dir is not None else "tscglue_runs", self._run_id
        )
        self._model_dir = self._base_dir / "models"
        self._tmpdir: Path | None = self._base_dir / "features_training"

        # Build model specs from flat list; derive unique features
        self.model_specs = self.build_model_specs(self.model_names)
        self.best_model = (
            self.stacking_models[0] if self.stacking_models else self.model_specs[0].get_model_id()
        )
        all_features: dict[str, FeatureSpec] = {}
        for spec in self.model_specs:
            for ft in spec.features:
                fid = ft.get_feature_id()
                if fid not in all_features:
                    all_features[fid] = ft
        self.features_list = list(all_features.values())

        self._oof_scores: list[dict] = []
        self._transform_times: list[dict] = []
        self._probability_columns: list[tuple[int, str, Any]] | None = None

    # ----------------- missing values -----------------

    def _prepare_x(self, X, fit=False):
        """Apply ``missing_values`` to X: the array the rest of fit/predict works on.

        With ``fit=True`` this also records ``mask_channels_``, the channels that get a
        mask channel from then on.
        """
        X = np.asarray(X)
        # getattr defaults: models pickled before ``missing_values`` existed behave as before
        mode = getattr(self, "missing_values", "error")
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
        """Device a feature transformer is built for."""
        return "cuda" if self.n_gpus != 0 and ft.support_gpu else "cpu"


    def _get_feature_seed(self) -> int:
        return int(self.feature_seed.integers(0, 2**31 - 1, dtype=np.int32))

    def _total_jobs(self) -> int:
        return (os.cpu_count() or 1) if self.n_jobs == -1 else self.n_jobs

    def _threads_per_model(self) -> int:
        """Threads each fold model gets: n_jobs_per_model, at most n_jobs."""
        return min(self.n_jobs_per_model, self._total_jobs())

    def _n_workers(self) -> int:
        """Fold models run at once: n_jobs // threads per model, at least 1."""
        return max(1, self._total_jobs() // self._threads_per_model())

    def _resolve_batch_size(self, per_call) -> int | None:
        bs = self.predict_batch_size if per_call is None else per_call
        if bs is not None and bs <= 0:
            raise ValueError(f"predict_batch_size must be positive; got {bs}")
        return bs

    def _require_tmpdir(self) -> Path:
        if self._tmpdir is None:
            raise RuntimeError("Temporary directory not available.")
        return self._tmpdir

    def _label_to_python(self, value: Any) -> Any:
        return value.item() if isinstance(value, np.generic) else value

    def _missing_classes(self, classes) -> list:
        """Labels seen in ``y`` that a fitted model cannot predict.

        Every fold model has to cover all of ``self.classes_``: the OOF matrix and
        the per-model prediction blocks are assembled with one column per class, so
        a model with a narrower ``classes_`` leaves NaN columns behind and cannot be
        stacked or served. When any model comes back short, fit raises.
        """
        seen = {str(c) for c in np.asarray(classes)}
        return [self._label_to_python(c) for c in self.classes_ if str(c) not in seen]

    def _probability_key(self, level: int, model_name: str, cls: Any) -> tuple[int, str, Any]:
        return int(level), model_name, self._label_to_python(cls)

    def _probability_sort_key(self, key: tuple[int, str, Any]) -> tuple[int, str, Any]:
        level, model_name, cls = key
        return level, model_name, self._label_to_python(cls)

    def _aggregate_prediction_matrix(
        self,
        predictions: list[dict],
        n_samples: int,
        probability_columns: Iterable[tuple[int, str, Any]],
    ) -> np.ndarray:
        columns = list(probability_columns)
        if not columns:
            return np.empty((n_samples, 0), dtype=np.float64)

        col_to_idx = {col: i for i, col in enumerate(columns)}
        prob_sum = np.zeros((n_samples, len(columns)), dtype=np.float64)
        prob_count = np.zeros((n_samples, len(columns)), dtype=np.int32)

        for pred in predictions:
            key = self._probability_key(pred["level"], pred["model"], pred["class"])
            col_idx = col_to_idx.get(key)
            if col_idx is None:
                continue
            row_idx = int(pred["index"])
            prob_sum[row_idx, col_idx] += float(pred["probability"])
            prob_count[row_idx, col_idx] += 1

        prob_array = np.full((n_samples, len(columns)), np.nan, dtype=np.float64)
        np.divide(prob_sum, prob_count, out=prob_array, where=prob_count > 0)
        return prob_array

    def cleanup(self):
        if self._base_dir.exists():
            shutil.rmtree(self._base_dir)

    def _feature_input(self, ft: str, X: np.ndarray) -> np.ndarray:
        return X.astype(np.float64) if ft == "rdst" else X

    # ----------------- aeon API -----------------

    # aeon marks these typing.final, but its _predict/_predict_proba hooks take X alone,
    # so overriding is the only way through for a per-call argument.
    def predict_proba(self, X, predict_batch_size=None):
        self._batch_for_call = predict_batch_size
        try:
            return super().predict_proba(X)
        finally:
            self._batch_for_call = None

    def predict(self, X, predict_batch_size=None):
        self._batch_for_call = predict_batch_size
        try:
            return super().predict(X)
        finally:
            self._batch_for_call = None

    @staticmethod
    def _in_batches(fn, X, batch_size):
        n_samples = X.shape[0]
        if batch_size is None or batch_size >= n_samples:
            return fn(X)
        return np.concatenate(
            [fn(X[start : start + batch_size]) for start in range(0, n_samples, batch_size)]
        )

    def _mean_members(self, pool=None) -> list[str]:
        """Mean members of ``pool`` (default: every stacker), minus its ridge.

        The pool is an argument because ``high`` builds two means from two
        disjoint-except-``probability-nn`` halves of ``stacking_models``.
        """
        pool = self.stacking_models if pool is None else pool
        return [m for m in pool if m not in self.MEAN_STACKER_EXCLUDE]

    def _mean_pools(self) -> dict[str, list[str]]:
        """Mean candidate name -> the stackers it averages, for this preset."""
        if self.preset == "low":
            return {}
        pools = {self.MEAN_STACKER_NAME: _ENHANCED_PLAIN_STACKERS}
        if self.preset == "high":
            pools[self.BALANCED_MEAN_STACKER_NAME] = _ENHANCED_BALANCED_STACKERS
        return {name: self._mean_members(pool) for name, pool in pools.items()}

    def _predict_proba(self, X):
        return self._served_proba(self._prepare_x(X))

    def _served_proba(self, X):
        """Probabilities of the served head for an already-prepared X (see _prepare_x)."""
        batch_size = self._resolve_batch_size(self._batch_for_call)
        probas = self._predict_proba_per_model_prepared(X, predict_batch_size=batch_size)
        if self.best_model == _ENHANCED_BLEND_HEAD:
            return self.blend_.predict(np.stack([probas[m] for m in self.blend_members_]))
        mean_pools = self._mean_pools()
        if self.best_model in mean_pools:
            return np.mean([probas[m] for m in mean_pools[self.best_model]], axis=0)
        return probas[self.best_model]

    def _predict(self, X):
        X = self._prepare_x(X)
        probas = self._served_proba(X)
        return self.classes_[np.argmax(probas, axis=1)]

    # ----------------- prediction row helpers -----------------

    # TODO replace the list of per-(sample, class) dicts with per-model sum/count
    # arrays; this and _aggregate_prediction_matrix then go away. The bookkeeping
    # alone costs ~30s to predict 10k samples at preset="high".
    def add_probabilities(self, probas, classes, model_name, level, indices=None):
        preds = []
        row_indices = np.arange(len(probas)) if indices is None else np.asarray(indices)
        for idx, row in zip(row_indices, probas):
            for scls, prob in zip(classes, row):
                preds.append(
                    {
                        "index": int(idx),
                        "model": model_name,
                        "level": level,
                        "class": self._label_to_python(scls),
                        "probability": float(self._label_to_python(prob)),
                    }
                )
        return preds

    # ----------------- OOF persistence -----------------

    def _save_model_predictions(self, predictions, model_name, n_samples, level):
        model_preds = [p for p in predictions if p["model"] == model_name]
        if not model_preds:
            return predictions
        classes = sorted({self._label_to_python(p["class"]) for p in model_preds})
        class_to_idx = {c: i for i, c in enumerate(classes)}
        prob_sum = np.zeros((n_samples, len(classes)), dtype=np.float64)
        prob_count = np.zeros((n_samples, len(classes)), dtype=np.int32)
        for p in model_preds:
            idx = p["index"]
            cidx = class_to_idx[p["class"]]
            prob_sum[idx, cidx] += p["probability"]
            prob_count[idx, cidx] += 1
        prob_array = np.where(prob_count > 0, prob_sum / prob_count, np.nan)
        d = str(self._require_tmpdir())
        save_array(prob_array, f"pred_{model_name}", d)
        save_array(np.array([level] + classes, dtype=object), f"pred_{model_name}_meta", d)
        return [p for p in predictions if p["model"] != model_name]

    def _load_model_predictions(self, model_name):
        d = str(self._require_tmpdir())
        prob_array = read_array(f"pred_{model_name}", d)
        meta = read_array(f"pred_{model_name}_meta", d, allow_pickle=True, mmap_mode=None)
        level = int(meta[0])
        classes = list(meta[1:])
        return prob_array, level, classes

    def _compute_oof_score(self, y, model_name) -> float:
        """Score a model's cached OOF predictions, skipping rows it never predicted."""
        prob_array, _level, classes = self._load_model_predictions(model_name)
        valid = ~np.isnan(prob_array).any(axis=1)
        if not np.any(valid):
            return 0.0
        return score_predictions(
            y[np.where(valid)[0]], prob_array[valid], classes, self.eval_metric
        )

    def _build_probability_array(self, n_samples: int, levels=(0,)):
        """OOF probabilities of every model at ``levels``, side by side.

        Returns the matrix and its column keys (``None, None`` when there are no
        columns); inference rebuilds the same matrix from those keys.
        """
        d = self._require_tmpdir()
        prob_files = sorted(p for p in d.glob("pred_*.npy") if not p.name.endswith("_meta.npy"))
        cols, names = [], []
        for path in prob_files:
            model_name = path.stem[5:]  # strip pred_
            prob_array, level, classes = self._load_model_predictions(model_name)
            if level not in levels:
                continue
            for i, cls in enumerate(classes):
                names.append(self._probability_key(level, model_name, cls))
                cols.append(prob_array[:, i])
        if not cols:
            return None, None
        order = sorted(range(len(names)), key=lambda i: self._probability_sort_key(names[i]))
        return np.column_stack([cols[i] for i in order]), [names[i] for i in order]

    # ----------------- features: train transformers + compute arrays -----------------

    def fit_transform_features(self, X: np.ndarray, fit_start_time=None) -> None:
        os.makedirs(self._model_dir, exist_ok=True)
        directory = str(self._tmpdir)
        X_path = str(self._tmpdir / "X.npy")

        def _log_feature(ft, t0):
            Xt = read_array(f"Xt_{ft.get_feature_id()}", directory)
            size_mb = Xt.nbytes / (1024 * 1024)
            elapsed = perf_counter() - t0
            device = self._feature_device(ft)
            log(
                f"Fit+transformed {ft.get_feature_id()} [{device}] features {Xt.shape} ({size_mb:.2f} MB) dtype={Xt.dtype} in {elapsed:.4f}s",
                level=1,
                start_time=fit_start_time,
                verbose=self.verbose,
            )
            self._transform_times.append(
                {
                    "model": ft.get_feature_id(),
                    "level": None,
                    "oof_accuracy": None,
                    "train_time": [elapsed],
                }
            )

        def _fit_one(ft):
            t0 = perf_counter()
            device = self._feature_device(ft)
            if ft.use_subprocess:
                _run_in_subprocess(
                    _fit_transform_in_subprocess,
                    (
                        ft.feature_name,
                        ft.feature_seed,
                        self.n_jobs,
                        X_path,
                        str(self._model_dir),
                        directory,
                        ft.get_feature_id(),
                        self.compute_dtype,
                        self.verbose,
                        device,
                        self.prune_constant,
                        len(getattr(self, "mask_channels_", [])),
                    ),
                )
            else:
                _fit_transform_inline(
                    ft.feature_name,
                    ft.feature_seed,
                    self.n_jobs,
                    X_path,
                    str(self._model_dir),
                    directory,
                    ft.get_feature_id(),
                    self.compute_dtype,
                    device,
                    self.prune_constant,
                    len(getattr(self, "mask_channels_", [])),
                )
            _log_feature(ft, t0)

        if self.n_gpus == 0:
            for ft in self.features_list:
                _fit_one(ft)
            return

        gpu_features, cpu_features = FeatureSpec.split_lanes(self.features_list)
        gpu_error: list[BaseException] = []

        def _run_gpu_queue():
            try:
                for ft in gpu_features:
                    _fit_one(ft)
            except Exception as e:
                gpu_error.append(e)

        gpu_thread = threading.Thread(target=_run_gpu_queue, daemon=True)
        gpu_thread.start()

        for ft in cpu_features:
            _fit_one(ft)

        gpu_thread.join()
        if gpu_error:
            raise RuntimeError("GPU feature extraction failed") from gpu_error[0]

    def compute_features(self, X: np.ndarray, directory: str, start_time=None) -> None:
        compute_start = perf_counter()
        X_path = f"{directory}/X.npy"

        def _log_feature(ft, t0):
            Xt = read_array(f"Xt_{ft.get_feature_id()}", directory)
            size_mb = Xt.nbytes / (1024 * 1024)
            device = self._feature_device(ft)
            log(
                f"Computed {ft.get_feature_id()} [{device}] features {Xt.shape} ({size_mb:.2f} MB) dtype={Xt.dtype} in {perf_counter() - t0:.4f}s",
                level=1,
                start_time=compute_start if start_time is None else start_time,
                verbose=self.verbose,
            )

        def _transform_one(ft):
            t0 = perf_counter()
            if ft.use_subprocess:
                _run_in_subprocess(
                    _transform_in_subprocess,
                    (
                        ft.get_feature_id(),
                        X_path,
                        str(self._model_dir),
                        directory,
                        self.compute_dtype,
                        self.verbose,
                    ),
                )
            else:
                _transform_inline(
                    ft.get_feature_id(),
                    X_path,
                    str(self._model_dir),
                    directory,
                    self.compute_dtype,
                )
            _log_feature(ft, t0)

        if self.n_gpus == 0:
            for ft in self.features_list:
                _transform_one(ft)
            return

        gpu_features, cpu_features = FeatureSpec.split_lanes(self.features_list)
        gpu_error: list[BaseException] = []

        def _run_gpu_queue():
            try:
                for ft in gpu_features:
                    _transform_one(ft)
            except Exception as e:
                gpu_error.append(e)

        gpu_thread = threading.Thread(target=_run_gpu_queue, daemon=True)
        gpu_thread.start()

        for ft in cpu_features:
            _transform_one(ft)

        gpu_thread.join()
        if gpu_error:
            raise RuntimeError("GPU feature extraction failed") from gpu_error[0]

    # ----------------- training -----------------

    def _fit(self, X, y):
        fit_start = perf_counter()
        # Fresh fold models: nothing is merged until optimize_for_inference is called.
        self.merged_models_ = set()
        # Everything below sees the imputed (+ mask) array, with single cases duplicated.
        X = self._prepare_x(X, fit=True)
        X, y, duplicated = duplicate_single_case_classes(X, y)
        if self.compute_dtype is None:
            self.compute_dtype = np.asarray(X).dtype
        log(
            f"Starting fit, run_dir={self._base_dir}, n_jobs={self.n_jobs}",
            level=1,
            start_time=fit_start,
            verbose=self.verbose,
        )
        _cpu_max = os.cpu_count() or 1
        _cpu_used = _cpu_max if self.n_jobs == -1 else self.n_jobs
        log(
            f"CPUs set/available/used/ {_cpu_used}/{_cpu_max}/{_cpu_used}",
            level=1,
            start_time=fit_start,
            verbose=self.verbose,
        )
        _gpu_torch, _gpu_smi = count_gpus()
        _gpu_used = 1 if self.n_gpus != 0 else 0
        log(
            f"GPUs set/available[torch]/available[smi]/used/ {_gpu_used}/{_gpu_torch}/{_gpu_smi}/{_gpu_used}",
            level=1,
            start_time=fit_start,
            verbose=self.verbose,
        )
        _direction = "minimize" if self.eval_metric == "log_loss" else "maximize"
        log(
            f"Eval metric: {self.eval_metric} ({_direction})",
            level=1,
            start_time=fit_start,
            verbose=self.verbose,
        )

        os.makedirs(self._model_dir, exist_ok=True)
        os.makedirs(self._tmpdir, exist_ok=True)

        t0 = perf_counter()
        save_array(X, "X", str(self._tmpdir), dtype=self.compute_dtype)
        save_array(y, "y", str(self._tmpdir))
        log(
            f"Saved X and y to disk in {perf_counter() - t0:.2f}s (dtype={self.compute_dtype})",
            level=2,
            start_time=fit_start,
            verbose=self.verbose,
        )

        if duplicated:
            log(
                f"Duplicated the single training case of {len(duplicated)} classes "
                f"{duplicated} so that every fold's training part has every class",
                level=1,
                start_time=fit_start,
                verbose=self.verbose,
            )

        if self.cv_splits is None:
            self.cv_splits = []

        mp_ctx = multiprocessing.get_context("forkserver")

        try:
            with ProcessPoolExecutor(max_workers=self._n_workers(), mp_context=mp_ctx) as executor:
                warm = [executor.submit(_noop) for _ in range(self._n_workers())]
                predictions = []

                self.fit_transform_features(X, fit_start_time=fit_start)
                stacker_fold_seed = self._get_feature_seed()

                # -------- level 0 --------
                expected_folds = {
                    spec.get_model_id(): self.k_folds * spec.n_repetitions
                    for spec in self.model_specs
                }
                tasks = []
                for spec in self.model_specs:
                    fold_rng = np.random.default_rng(spec.model_seed)
                    fold_counter = 0
                    for fold_seed in spec.fold_seeds:
                        rep_splits = generate_folds(
                            X, y, n_splits=self.k_folds, n_repetitions=1, random_state=fold_seed,
                            fold_method=self.fold_method,
                        )
                        for _, (train_idx, val_idx) in enumerate(rep_splits):
                            fold_model_seed = int(fold_rng.integers(0, 2**31 - 1))
                            tasks.append(
                                (
                                    fold_counter,
                                    spec.get_model_id(),
                                    spec.model_name,
                                    train_idx,
                                    val_idx,
                                    fold_model_seed,
                                    str(self._tmpdir),
                                    list(spec.features),
                                    str(self._model_dir),
                                )
                            )
                            fold_counter += 1
                tasks = fold_major(tasks, fold_index=0)

                n_workers = min(self._n_workers(), len(tasks))
                log(
                    f"Starting training with {n_workers} workers for {len(tasks)} models",
                    level=2,
                    start_time=fit_start,
                    verbose=self.verbose,
                )

                base_kwargs = {
                    "prepruned_features": self.prune_constant,
                    "n_jobs": self._threads_per_model(),
                }
                futures = {
                    executor.submit(_train_one_model_v10, *t, model_kwargs=base_kwargs): t
                    for t in tasks
                }
                model_groups = defaultdict(list)
                model_train_times: dict[str, list[float]] = defaultdict(list)

                for future in as_completed(futures):
                    task = futures[future]
                    fold_number = task[0]
                    model_id_task = task[1]
                    try:
                        (
                            train_idx,
                            val_idx,
                            proba,
                            classes_,
                            model_size,
                            train_dur,
                            model_id_result,
                            fold_number,
                        ) = future.result()
                    except Exception as e:
                        raise RuntimeError(
                            f"Worker failed during training {model_id_task} fold {fold_number}: {e}"
                        ) from e

                    log(
                        f"Trained {model_id_result} in {train_dur:.4f}s for f-{fold_number} "
                        f"({model_size / (1024 * 1024):.2f} MB)",
                        level=2,
                        start_time=fit_start,
                        verbose=self.verbose,
                    )

                    missing = self._missing_classes(classes_)
                    if missing:
                        for pending in futures:
                            pending.cancel()
                        raise RuntimeError(
                            f"{model_id_result} fold {fold_number} predicts "
                            f"{len(classes_)}/{self.n_classes_} classes (missing {missing}): "
                            "its training part lacks a class, so the models cannot be "
                            "stacked. fold_method='round-robin' keeps every class in every "
                            "training part."
                        )

                    new_preds = self.add_probabilities(
                        probas=proba,
                        classes=classes_,
                        model_name=model_id_result,
                        level=0,
                        indices=val_idx,
                    )
                    predictions.extend(new_preds)

                    model_groups[model_id_result].append(fold_number)
                    model_train_times[model_id_result].append(train_dur)
                    if len(model_groups[model_id_result]) == expected_folds[model_id_result]:
                        log(
                            f"Completed training for model {model_id_result}",
                            level=2,
                            start_time=fit_start,
                            verbose=self.verbose,
                        )
                        del model_groups[model_id_result]

                        predictions = self._save_model_predictions(
                            predictions, model_id_result, n_samples=X.shape[0], level=0
                        )
                        oof_score = self._compute_oof_score(y, model_id_result)
                        self._oof_scores.append(
                            {
                                "model": model_id_result,
                                "level": 0,
                                "eval_metric": self.eval_metric,
                                "oof_score": oof_score,
                                "train_time": model_train_times.pop(model_id_result),
                            }
                        )
                        log(
                            f"OOF {self.eval_metric} (base) {model_id_result}: {oof_score}",
                            level=1,
                            start_time=fit_start,
                            verbose=self.verbose,
                        )

                # -------- stacking --------
                prob_array, self._probability_columns = self._build_probability_array(
                    n_samples=X.shape[0]
                )
                if not self.stacking_models:
                    return
                log(
                    "Starting stacking model training", level=2, start_time=fit_start,
                    verbose=self.verbose,
                )
                if prob_array is None or np.isnan(prob_array).any():
                    raise RuntimeError(
                        "The base models' out-of-fold probabilities contain NaN, so the "
                        "stacking models cannot be fitted."
                    )

                save_array(prob_array, "Xt_probabilities", str(self._tmpdir))

                stacker_splits = generate_folds(
                    X, y, n_splits=self.k_folds, n_repetitions=1, random_state=stacker_fold_seed,
                    fold_method=self.fold_method,
                )
                self._fit_stacking_level(
                    executor, X, y, self.stacking_models, "probabilities", stacker_splits,
                    level=1, fit_start=fit_start,
                )

                log("Fit complete", level=1, start_time=fit_start, verbose=self.verbose)
                self._select_best_model()
                if self.best_model == _ENHANCED_BLEND_HEAD:
                    self._fit_blend_head(X, y, fit_start)

        finally:
            if not self.save_trace and self._tmpdir and self._tmpdir.exists():
                cleanup_start = perf_counter()
                shutil.rmtree(self._tmpdir)
                log(
                    f"Cleaned up tmpdir in {perf_counter() - cleanup_start:.2f}s",
                    level=2,
                    start_time=fit_start,
                    verbose=self.verbose,
                )
                self._tmpdir = None
            if self.save_trace and self._tmpdir:
                self.features_training_dir_ = str(self._tmpdir)
            log("Executor shutdown complete", level=2, start_time=fit_start, verbose=self.verbose)

    def _fit_stacking_level(
        self, executor, X, y, model_names, feature_name, splits, level, fit_start
    ) -> None:
        """Fold-train ``model_names`` on the saved ``Xt_<feature_name>`` array.

        Saves each model's OOF probabilities under ``level`` and records its OOF score.
        Raises when a fold model misses a class.
        """
        stack_tasks = []
        for model_name in model_names:
            stack_fold_rng = np.random.default_rng(self._get_feature_seed())
            for fold_no, (train_idx, val_idx) in enumerate(splits):
                stack_fold_seed = int(stack_fold_rng.integers(0, 2**31 - 1))
                stack_tasks.append(
                    (
                        fold_no,
                        model_name,  # model_id = model_name for stacking
                        model_name,
                        train_idx,
                        val_idx,
                        stack_fold_seed,
                        str(self._tmpdir),
                        [FeatureSpec(feature_name=feature_name)],
                        str(self._model_dir),
                    )
                )

        n_workers = min(self._n_workers(), len(stack_tasks))
        log(
            f"Starting stacking training with {n_workers} workers for {len(stack_tasks)} models",
            level=2,
            start_time=fit_start,
            verbose=self.verbose,
        )

        predictions = []
        stack_kwargs = {"n_jobs": self._threads_per_model()}
        futures = {
            executor.submit(_train_one_model_v10, *t, model_kwargs=stack_kwargs): t
            for t in stack_tasks
        }
        model_groups = defaultdict(list)
        model_train_times: dict[str, list[float]] = defaultdict(list)

        for future in as_completed(futures):
            task = futures[future]
            fold_number = task[0]
            model_id_task = task[1]
            try:
                (
                    train_idx,
                    val_idx,
                    proba,
                    classes_,
                    model_size,
                    train_dur,
                    model_id_result,
                    fold_number,
                ) = future.result()
            except Exception as e:
                raise RuntimeError(
                    f"Worker failed during stacking training {model_id_task} "
                    f"fold {fold_number}: {e}"
                ) from e

            log(
                f"Trained {model_id_result} in {train_dur:.4f}s for f-{fold_number} "
                f"({model_size / (1024 * 1024):.2f} MB)",
                level=2,
                start_time=fit_start,
                verbose=self.verbose,
            )

            missing = self._missing_classes(classes_)
            if missing:
                for pending in futures:
                    pending.cancel()
                raise RuntimeError(
                    f"Stacker {model_id_result} fold {fold_number} predicts "
                    f"{len(classes_)}/{self.n_classes_} classes (missing {missing}): its "
                    "training part lacks a class. fold_method='round-robin' keeps every "
                    "class in every training part."
                )

            new_preds = self.add_probabilities(
                probas=proba,
                classes=classes_,
                model_name=model_id_result,
                level=level,
                indices=val_idx,
            )
            predictions.extend(new_preds)

            model_groups[model_id_result].append(fold_number)
            model_train_times[model_id_result].append(train_dur)
            if len(model_groups[model_id_result]) == len(splits):
                log(
                    f"Completed training for model {model_id_result}",
                    level=2,
                    start_time=fit_start,
                    verbose=self.verbose,
                )
                del model_groups[model_id_result]

                predictions = self._save_model_predictions(
                    predictions, model_id_result, n_samples=X.shape[0], level=level
                )
                oof_score = self._compute_oof_score(y, model_id_result)
                self._oof_scores.append(
                    {
                        "model": model_id_result,
                        "level": level,
                        "eval_metric": self.eval_metric,
                        "oof_score": oof_score,
                        "train_time": model_train_times.pop(model_id_result),
                    }
                )
                label = "stack" if level == 1 else "meta"
                log(
                    f"OOF {self.eval_metric} ({label}) {model_id_result}: {oof_score}",
                    level=1,
                    start_time=fit_start,
                    verbose=self.verbose,
                )

    def _select_best_model(self):
        self.best_model = _ENHANCED_SERVED_HEAD[(self.preset, self.eval_metric)]
        log(
            f"Serving {self.best_model} (preset={self.preset}, eval_metric={self.eval_metric})",
            level=1,
            verbose=self.verbose,
        )

    def _fit_blend_head(self, X, y, fit_start):
        """Fit ``wmean-T-ll-L2`` (``tscglue.heads.Blend``) on base and stacker OOF probabilities.

        Its heads get held-out predictions from the same kind of folds as the levels below
        (``k_folds``, ``fold_method``). Rows a member never predicted are left out of the fit.
        Its seed is drawn only here, so the other presets keep theirs.
        """
        d = self._require_tmpdir()
        prob_files = sorted(p for p in d.glob("pred_*.npy") if not p.name.endswith("_meta.npy"))
        names, probs = [], []
        for path in prob_files:
            name = path.stem[5:]  # strip pred_
            prob, _level, classes = self._load_model_predictions(name)
            order = [classes.index(self._label_to_python(c)) for c in self.classes_]
            names.append(name)
            probs.append(prob[:, order])
        P = np.stack(probs)
        class_idx = {self._label_to_python(c): i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_idx[self._label_to_python(v)] for v in y])
        rows = np.isfinite(P).all(axis=(0, 2))
        l1 = [names.index(m) for m in self._mean_members(_ENHANCED_BALANCED_STACKERS)]
        self.blend_members_ = names
        splits = generate_folds(
            X[rows], y[rows], n_splits=self.k_folds, n_repetitions=1,
            random_state=self._get_feature_seed(), fold_method=self.fold_method,
        )
        candidates = blend_candidates(l1, list(range(len(names))))
        self.blend_ = Blend(candidates).fit(P[:, rows], y_idx[rows], splits)
        weights = ", ".join(f"{c}={w:.2f}" for c, w in self.blend_.weights_.items())
        log(f"Fitted {_ENHANCED_BLEND_HEAD}: {weights}", level=1, start_time=fit_start,
            verbose=self.verbose)

    # ----------------- inspection helpers -----------------

    def _get_training_dir(self) -> str:
        d = getattr(self, "features_training_dir_", None) or (
            str(self._tmpdir) if self._tmpdir else None
        )
        if not self.save_trace or not d or not os.path.exists(d):
            raise RuntimeError(
                f"Not available. Set save_trace=True before fitting. "
                f"save_trace={self.save_trace}, dir={d}"
            )
        return d

    def get_oof_predictions(self) -> pl.DataFrame:
        """Out-of-fold probabilities of every base model and stacker (needs save_trace=True)."""
        d = self._get_training_dir()
        frames = []
        for f in sorted(os.listdir(d)):
            if f.startswith("pred_") and f.endswith(".npy") and not f.endswith("_meta.npy"):
                model_name = f[5:-4]
                prob_array = read_array(f"pred_{model_name}", d)
                meta = read_array(f"pred_{model_name}_meta", d, allow_pickle=True, mmap_mode=None)
                _, classes = int(meta[0]), list(meta[1:])
                schema = [f"{model_name}|{cls}" for cls in classes]
                frames.append(pl.DataFrame(prob_array, schema=schema))
        return pl.DataFrame() if not frames else pl.concat(frames, how="horizontal")

    def summary(self, return_transforms: bool = False) -> list[dict]:
        if return_transforms:
            return self._transform_times + self._oof_scores
        return self._oof_scores

    # ----------------- inference -----------------

    def _predict_proba_batch(self, X: np.ndarray, executor, predict_start) -> dict[str, np.ndarray]:
        """One full pass of the predict pipeline over ``X``.

        Batch-local: ``predictions`` holds row indices relative to ``X``, and the feature
        files are removed before returning (kept in ``predict_<i>/`` with ``save_trace``).
        """
        if self.save_trace:  # kept, one folder per pass so passes do not overwrite each other
            trace_dir = self._base_dir / f"predict_{self._n_predict_traces}"
            self._n_predict_traces += 1
        else:
            trace_dir = self._base_dir
        features_infer = trace_dir / "features_inference"
        features_stack = trace_dir / "features"

        os.makedirs(features_infer, exist_ok=True)
        self._tmpdir = features_infer

        try:
            # compute features (transform-only; transformers already trained)
            save_array(X, "X", str(features_infer), dtype=self.compute_dtype)
            self.compute_features(X, str(features_infer), start_time=predict_start)
            log(
                "Computed and saved features for prediction", level=1, start_time=predict_start,
                verbose=self.verbose,
            )

            predictions = []
            # ---- level 0 predictions ----
            tasks = []
            for spec in self.model_specs:
                n_folds = self.k_folds * spec.n_repetitions
                for fold in self._predict_folds(spec.get_model_id(), n_folds):
                    tasks.append(
                        (
                            spec.get_model_id(),
                            spec.model_name,
                            str(features_infer),
                            list(spec.features),
                            str(self._model_dir),
                            fold,
                        )
                    )
            merged_tasks = [t for t in tasks if t[5] == MERGED_FOLD]
            tasks = fold_major([t for t in tasks if t[5] != MERGED_FOLD], fold_index=5)
            predictions.extend(
                self._predict_merged(merged_tasks, level=0, predict_start=predict_start)
            )

            log(
                f"Starting prediction with {self._n_workers()} workers for {len(tasks)} "
                "first-level models",
                level=1,
                start_time=predict_start,
                verbose=self.verbose,
            )

            futures = {executor.submit(_predict_one_model_v10, *t): t for t in tasks}
            for future in as_completed(futures):
                task = futures[future]
                model_id_task = task[0]
                try:
                    proba, classes_, predict_dur, model_id_res = future.result()
                except Exception as e:
                    raise RuntimeError(
                        f"Worker failed during prediction {model_id_task}: {e}"
                    ) from e

                log(
                    f"Predicted {model_id_res} in {predict_dur:.4f}s",
                    level=2,
                    start_time=predict_start,
                    verbose=self.verbose,
                )
                predictions.extend(self.add_probabilities(proba, classes_, model_id_res, level=0))

            log(
                "Completed all first-level model predictions", level=1, start_time=predict_start,
                verbose=self.verbose,
            )

            # ---- build stacking matrix ----
            if not self.save_trace and features_infer.exists():
                shutil.rmtree(features_infer)
            os.makedirs(features_stack, exist_ok=True)
            self._tmpdir = features_stack

            prob_array = self._aggregate_prediction_matrix(
                predictions=predictions,
                n_samples=X.shape[0],
                probability_columns=self._probability_columns,
            )

            save_array(X, "X", str(features_stack), dtype=self.compute_dtype)
            save_array(prob_array, "Xt_probabilities", str(features_stack))

            # ---- stacking predictions ----
            predictions.extend(
                self._predict_stacking_level(
                    executor, self.stacking_models, "probabilities", features_stack,
                    level=1, predict_start=predict_start,
                )
            )

            levels = {m: 1 for m in self.stacking_models}
            model_ids = [spec.get_model_id() for spec in self.model_specs] + self.stacking_models
            out = {}
            for model_id in model_ids:
                level = levels.get(model_id, 0)
                cols = [self._probability_key(level, model_id, cls) for cls in self.classes_]
                out[model_id] = self._aggregate_prediction_matrix(
                    predictions=predictions,
                    n_samples=X.shape[0],
                    probability_columns=cols,
                )
                if self.save_trace:  # same layout as the out-of-fold files of fit
                    classes = [self._label_to_python(c) for c in self.classes_]
                    save_array(out[model_id], f"pred_{model_id}", str(trace_dir))
                    save_array(
                        np.array([level] + classes, dtype=object), f"pred_{model_id}_meta",
                        str(trace_dir),
                    )
            return out

        finally:
            if not self.save_trace:
                for d in (features_infer, features_stack):
                    if d.exists():
                        shutil.rmtree(d)
            self._tmpdir = None

    def _predict_stacking_level(
        self, executor, model_names, feature_name, directory, level, predict_start
    ) -> list[dict]:
        """Every fold model of ``model_names`` on the saved ``Xt_<feature_name>`` array."""
        stack_tasks = []
        for model_name in model_names:
            for fold in self._predict_folds(model_name, self.k_folds):
                stack_tasks.append(
                    (
                        model_name,  # model_id = model_name for stacking
                        model_name,
                        str(directory),
                        [FeatureSpec(feature_name=feature_name)],
                        str(self._model_dir),
                        fold,
                    )
                )
        merged_tasks = [t for t in stack_tasks if t[5] == MERGED_FOLD]
        stack_tasks = [t for t in stack_tasks if t[5] != MERGED_FOLD]
        predictions = self._predict_merged(merged_tasks, level=level, predict_start=predict_start)

        label = "stacking" if level == 1 else "meta-stacking"
        log(
            f"Starting prediction with {self._n_workers()} workers for {len(stack_tasks)} "
            f"{label} models",
            level=1,
            start_time=predict_start,
            verbose=self.verbose,
        )

        futures = {executor.submit(_predict_one_model_v10, *t): t for t in stack_tasks}
        for future in as_completed(futures):
            task = futures[future]
            model_id_task = task[0]
            try:
                proba, classes_, predict_dur, model_id_res = future.result()
            except Exception as e:
                raise RuntimeError(
                    f"Worker failed during {label} prediction {model_id_task}: {e}"
                ) from e

            log(
                f"Predicted {model_id_res} in {predict_dur:.4f}s",
                level=2,
                start_time=predict_start,
                verbose=self.verbose,
            )
            predictions.extend(self.add_probabilities(proba, classes_, model_id_res, level=level))

        log(
            f"Completed all {label} model predictions", level=1, start_time=predict_start,
            verbose=self.verbose,
        )
        return predictions

    def predict_proba_per_model(
        self, X: np.ndarray, predict_batch_size=None
    ) -> dict[str, np.ndarray]:
        """Per-model probabilities, optionally a batch of cases at a time.

        ``predict_batch_size`` caps how many cases are in flight through the whole
        pipeline, so peak RAM and run-dir disk scale with the batch rather than with
        ``len(X)``. Each batch re-pays the pipeline's fixed costs (a subprocess spawn per
        subprocess-lane feature, a re-read of every fold-model pickle), so sizes belong in
        the hundreds or thousands. Results are not bit-reproducible across batch sizes --
        hydra is convolved in float32, putting the heads it feeds at ~1e-10 in probability.
        NaNs in X are handled as set by ``missing_values``.
        """
        return self._predict_proba_per_model_prepared(
            self._prepare_x(X), predict_batch_size=predict_batch_size
        )

    def _predict_proba_per_model_prepared(
        self, X: np.ndarray, predict_batch_size=None
    ) -> dict[str, np.ndarray]:
        """predict_proba_per_model for an X that has already been through _prepare_x."""
        predict_start = perf_counter()
        log("Starting prediction", level=1, start_time=predict_start, verbose=self.verbose)

        if self._probability_columns is None:
            raise RuntimeError(
                "Probability column metadata missing. Fit the model before predicting."
            )

        batch_size = self._resolve_batch_size(predict_batch_size)
        n_samples = X.shape[0]
        mp_ctx = multiprocessing.get_context("forkserver")

        try:
            # One executor for the whole call, so forkserver warmup is paid once.
            with ProcessPoolExecutor(max_workers=self._n_workers(), mp_context=mp_ctx) as executor:
                warm = [executor.submit(_noop) for _ in range(self._n_workers())]

                if batch_size is None or batch_size >= n_samples:
                    return self._predict_proba_batch(X, executor, predict_start)

                log(
                    f"Predicting {n_samples} cases in batches of {batch_size}",
                    level=1,
                    start_time=predict_start,
                    verbose=self.verbose,
                )
                out = None
                for start in range(0, n_samples, batch_size):
                    part = self._predict_proba_batch(
                        X[start : start + batch_size], executor, predict_start
                    )
                    if out is None:
                        out = {
                            name: np.empty((n_samples, proba.shape[1]), dtype=proba.dtype)
                            for name, proba in part.items()
                        }
                    for name, proba in part.items():
                        out[name][start : start + len(proba)] = proba
                    del part
                return out

        finally:
            log(
                "Executor shutdown complete", level=1, start_time=predict_start,
                verbose=self.verbose,
            )

    def predict_per_model(self, X: np.ndarray, predict_batch_size=None) -> dict[str, np.ndarray]:
        proba_per_model = self.predict_proba_per_model(X, predict_batch_size=predict_batch_size)
        return {
            name: self.classes_[np.argmax(proba, axis=1)] for name, proba in proba_per_model.items()
        }

    # ----------------- inference optimisation -----------------

    def _predict_folds(self, model_id: str, n_folds: int):
        """Fold files to predict ``model_id`` with: its merged file, or one per fold."""
        if model_id in getattr(self, "merged_models_", ()):
            return [MERGED_FOLD]
        return range(n_folds)

    def _predict_merged(self, tasks, level: int, predict_start) -> list[dict]:
        """Predict merged forests in this process, one at a time, each with all ``n_jobs``.

        A merged forest holds the trees of all its folds. In a worker it would run on that
        worker's ``n_jobs_per_model`` threads, a fraction of the budget the folds shared, so
        it is predicted here with the whole budget before the fold models go to the workers.
        """
        predictions = []
        for task in tasks:
            try:
                proba, classes_, predict_dur, model_id = _predict_one_model_v10(
                    *task, n_jobs=self.n_jobs
                )
            except Exception as e:
                raise RuntimeError(f"Prediction failed for merged {task[0]}: {e}") from e
            log(
                f"Predicted merged {model_id} in {predict_dur:.4f}s ({self.n_jobs} threads)",
                level=2,
                start_time=predict_start,
                verbose=self.verbose,
            )
            predictions.extend(self.add_probabilities(proba, classes_, model_id, level=level))
        return predictions

    def optimize_for_inference(self, *, merge_models: bool = True):
        """Rewrite the fitted models so that prediction is cheaper, without changing it.

        Without this call nothing changes. Returns ``self``.

        Parameters
        ----------
        merge_models : bool, default=True
            Replace the fold models of every forest model, ExtraTrees and RandomForest, at
            every level (base models and stackers), by a single forest holding all of their
            trees; no tree is dropped. A forest's probability is the mean of its trees'
            probabilities and every fold has the same number of trees, so the merged forest
            gives the mean over the folds, as before, up to floating-point summation order.
            Each such model is then loaded, given its features and predicted once instead of
            once per fold, and its fold files are replaced by the merged one. At predict time
            the merged forests run in the main process, one at a time, each with all
            ``n_jobs`` threads, before the other models' folds go to the workers. Models whose
            folds do not all use ``NoScaler``, or disagree on classes, features or tree count,
            are left as they are. The models merged so far are in ``merged_models_``.
        """
        self._check_is_fitted()
        if merge_models:
            merged = set(getattr(self, "merged_models_", ()))
            models = [
                (spec.get_model_id(), self.k_folds * spec.n_repetitions)
                for spec in self.model_specs
            ] + [(name, self.k_folds) for name in self.stacking_models]
            for model_id, n_folds in models:
                if model_id not in merged and self._merge_forests(model_id, n_folds):
                    merged.add(model_id)
            self.merged_models_ = merged
            log(
                f"Merged the fold models of {len(merged)} forest models: {sorted(merged)}",
                level=1,
                verbose=self.verbose,
            )
        return self

    def _merge_forests(self, model_id: str, n_folds: int) -> bool:
        """Save ``model_id``'s fold forests as one forest; False if they cannot be merged."""
        folds = [read_model(model_id, self._model_dir, None, fold) for fold in range(n_folds)]
        scalers = [scaler for scaler, _ in folds]
        forests = [clf for _, clf in folds]
        first = forests[0]
        mergeable = (
            type(first) in (ExtraTreesClassifier, RandomForestClassifier)
            and all(type(f) is type(first) for f in forests)
            # NoScaler blocks make every fold's transform the same concatenation
            and all(isinstance(s, NoScaler) for sc in scalers for s in sc.scalers_.values())
            and all(
                np.array_equal(f.classes_, first.classes_)
                and f.n_features_in_ == first.n_features_in_
                and f.n_outputs_ == first.n_outputs_
                # equal tree counts keep the mean over all trees equal to the mean over folds
                and len(f.estimators_) == len(first.estimators_)
                for f in forests
            )
        )
        if not mergeable:
            return False
        first.estimators_ = [tree for f in forests for tree in f.estimators_]
        first.n_estimators = len(first.estimators_)
        save_model((scalers[0], first), model_id, str(self._model_dir), None, MERGED_FOLD)
        for fold in range(n_folds):  # same naming as utils.save_model
            os.remove(f"{self._model_dir}/{model_id}_f_{fold}.pkl")
        return True


# ---------------------------------------------------------------------------
# Level-0 (base) pools, one per preset. Single source of truth: the presets
# select among these rather than each redeclaring a list.
# ---------------------------------------------------------------------------

# The five representations every preset builds on.
_ENHANCED_BASE_MODELS = [
    "multirockethydra-bestk-p-ridgecv",
    "quant-etc",
    "rdst-p-ridgecv",
    "rstsf-random-etc",
    "fm-p-ridgecv",
]

# low = medium minus the ``weasel`` and ``fm`` representations (README preset table).
_ENHANCED_LOW_MODELS = [name for name in _ENHANCED_BASE_MODELS if name != "fm-p-ridgecv"]

# medium = the base five plus weasel.
_ENHANCED_MEDIUM_MODELS = _ENHANCED_BASE_MODELS + ["weasel-bestk-p-ridgecv"]

# high = every representation twice, once behind a RidgeCV head and once behind an
# ExtraTrees head. All names are distinct, so build_model_specs puts them in one
# group with a single FeatureSpec/seed per feature name: each representation is
# computed exactly once and feeds both of its heads.
_ENHANCED_HIGH_MODELS = [
    "multirockethydra-bestk-p-ridgecv",
    "multirockethydra-etc",
    "quant-etc",
    "quant-p-ridgecv",
    "rdst-p-ridgecv",
    "rdst-etc",
    "rstsf-random-etc",
    "rstsf-random-p-ridgecv",
    "fm-p-ridgecv",
    "fm-etc",
    "weasel-bestk-p-ridgecv",
    "weasel-etc",
]


def generate_folds(
    X, y, n_splits=5, n_repetitions=5, random_state=0, stratify=True, fold_method="round-robin"
):
    all_folds = []
    for i in range(n_repetitions):
        folds = utils.get_folds(
            X, y, n_splits=n_splits, random_state=random_state + i, stratify=stratify,
            fold_method=fold_method,
        )
        all_folds.extend(folds)
    return all_folds


def fold_major(tasks, fold_index):
    """``tasks`` ordered fold by fold (fold 0 of every model, then fold 1, ...), keeping the model
    order within a fold. The task lists are built model by model; queued that way, the workers
    start on every fold of the first model at once, which in the presets is the heaviest
    (multirocket + hydra). Each task carries its own seed, so the order does not change results.
    """
    return sorted(tasks, key=lambda task: task[fold_index])


_VALID_EVAL_METRICS = {"accuracy", "f1", "log_loss", "roc_auc"}


_ENHANCED_PRESETS = ("low", "medium", "high", "best")

# Level-1 pools. ``high`` is the union of the plain and
# balanced pools; ``probability-nn`` is a member of both (MLPClassifier has no
# ``class_weight``, so there is no balanced counterpart to add), which is why the
# union has 9 members and not 10.
_ENHANCED_PLAIN_STACKERS = [
    "probability-ridgecv",
    "probability-logisticcv",
    "probability-et",
    "probability-nn",
    "probability-rf",
]
_ENHANCED_BALANCED_STACKERS = [
    "probability-ridgecv-balanced",
    "probability-logisticcv-balanced",
    "probability-et-balanced",
    "probability-nn",
    "probability-rf-balanced",
]
_ENHANCED_HIGH_STACKERS = _ENHANCED_PLAIN_STACKERS + [
    name for name in _ENHANCED_BALANCED_STACKERS if name not in _ENHANCED_PLAIN_STACKERS
]

# Head served by ``best`` for every eval_metric: temperature + weights over the
# heads mean-L1, wmean-T-ll-{L1,L0L1} and caruana-T-ll-{L1,L0L1}, fit on their
# held-out predictions (tscglue.heads.Blend).
_ENHANCED_BLEND_HEAD = "wmean-T-ll-L2"

# The served head for every (preset, eval_metric) pair. At ``medium``/``high``
# every head is trained regardless, so eval_metric only picks which already
# fitted head is served — no extra compute. At ``low`` a single stacker is
# trained, so this table is also read in __init__ to decide *which* one.
_ENHANCED_SERVED_HEAD = {
    ("low", "accuracy"): "probability-ridgecv",
    ("low", "f1"): "probability-et",
    ("low", "roc_auc"): "probability-et",
    ("low", "log_loss"): "probability-et",
    ("medium", "accuracy"): "probability-stack-mean",
    ("medium", "f1"): "probability-stack-mean",
    ("medium", "roc_auc"): "probability-stack-mean",
    ("medium", "log_loss"): "probability-et",
    ("high", "accuracy"): "probability-stack-mean-balanced",
    ("high", "f1"): "probability-stack-mean-balanced",
    ("high", "roc_auc"): "probability-stack-mean-balanced",
    ("high", "log_loss"): "probability-et",
    ("best", "accuracy"): _ENHANCED_BLEND_HEAD,
    ("best", "f1"): _ENHANCED_BLEND_HEAD,
    ("best", "roc_auc"): _ENHANCED_BLEND_HEAD,
    ("best", "log_loss"): _ENHANCED_BLEND_HEAD,
}


class TSCGlueClassifier(TSCGlueEnhancedV4):
    """The recommended TSCGlue stack: currently :class:`TSCGlueEnhancedV4`.

    A stable name for whichever version is current, so callers do not have to
    track the V-number. Everything -- presets, stacker pools, served-head table,
    GPU hydra, constant-column pruning -- is inherited from V4 untouched.
    """


def select_rows(arr, idx):
    """Rows of `arr` picked out by `idx`, or `arr` itself when `idx` is None."""
    if idx is None:
        return arr
    return arr[idx]


# Bytes of input rows per chunk in DictMultiScaler.transform (rows = this // row size).
TRANSFORM_CHUNK_BYTES = 64 * 1024 * 1024


class DictMultiScaler(BaseEstimator, TransformerMixin):
    """
    Like MultiScaler but receives a dict of numpy arrays keyed by feature group name.

    Parameters
    ----------
    scalers : dict
        Maps feature group name to scaler instance.
        Example: {'hydra': SparseScaler(), 'multirocket': StandardScaler()}
    """

    def __init__(self, scalers):
        self.scalers = scalers

    def fit(self, X: dict[str, np.ndarray], y=None, idx=None):
        self.scalers_ = {}
        for key, scaler in self.scalers.items():
            if key in X:
                self.scalers_[key] = scaler
                if idx is not None:
                    scaler.fit(X[key][idx])
                else:
                    scaler.fit(X[key])
        return self

    def transform(self, X: dict[str, np.ndarray], idx=None):
        keys = [key for key in self.scalers_ if key in X]
        if not keys:
            return np.empty((next(iter(X.values())).shape[0], 0))

        widths = [X[key].shape[1] for key in keys]
        n_samples = X[keys[0]].shape[0] if idx is None else len(idx)
        dtype = np.result_type(*(X[key].dtype for key in keys))

        # Pre-allocate the full output once and fill it a block of rows at a time, so
        # only one chunk of selected rows and its scaled copy exist alongside it, instead of
        # a full copy of the rows plus a full scaled copy. The scalers are row-wise (each
        # value uses its column's fitted statistics), so the result is the same.
        out = np.empty((n_samples, sum(widths)), dtype=dtype)
        rows = None if idx is None else np.asarray(idx)
        col = 0
        for key, width in zip(keys, widths):
            scaler = self.scalers_[key]
            chunk_rows = max(1, TRANSFORM_CHUNK_BYTES // max(1, width * X[key].dtype.itemsize))
            for start in range(0, n_samples, chunk_rows):
                stop = min(start + chunk_rows, n_samples)
                chunk = X[key][start:stop] if rows is None else X[key][rows[start:stop]]
                out[start:stop, col:col + width] = scaler.transform(chunk)
            col += width

        return out

    def fit_transform(self, X: dict[str, np.ndarray], y=None, idx=None):
        return self.fit(X, y, idx=idx).transform(X, idx=idx)
