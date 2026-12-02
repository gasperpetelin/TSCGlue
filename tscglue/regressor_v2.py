"""TSCGlueRegressorV2: a stacking regressor for time series extrinsic regression.

Self-contained: it uses TSCGlue's feature transformers (and aeon / scikit-learn), but none of
the classifier code (``models.py``) or the first regressor (``models_regressor.py``).

Pipeline
--------
1. Ten feature blocks are fitted once on the training series, without the target:
   multirocket, hydra, quant, rdst, rstsf, weasel, mantis, chronos2, tsfresh, drcif.
   Each block runs in its own subprocess and is saved to disk; constant columns are dropped
   and non-finite values set to 0.
2. Sixteen base models, a ridge and an ExtraTrees per representation, are trained with K-fold
   cross-validation (one shared split), giving every training case one out-of-fold prediction
   per model. Fold models run in a pool of ``n_jobs`` processes, one BLAS thread each.
3. Base models with an out-of-fold R^2 <= 0 are dropped (at least the best one is kept).
4. Three stackers (non-negative linear, ridge, ExtraTrees) are trained with K-fold on the kept
   base models' out-of-fold predictions.
5. A Caruana greedy blend over the kept base models and the stackers, fitted on out-of-fold
   predictions by RMSE, gives the final prediction.

All models work on the standardised target; predictions are transformed back at the end.

Guards against ridge prediction spikes
--------------------------------------
- Scaled features: the standard deviation has a floor and scaled values are clipped to
  ``[-Z_CLIP, Z_CLIP]``, so a near-constant training column cannot explode on a test case.
- Ridge alphas start at ``RIDGE_ALPHAS[0]`` (features and target are standardised), so the ridge
  does not interpolate the training targets when there are many more features than cases.
- Every ridge and linear-stacker prediction is clipped to its training target range. The blend
  is a convex combination, so the final prediction stays within the training target range.
"""

import multiprocessing
import pickle
import shutil
import uuid
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
from aeon.regression.base import BaseRegressor
from scipy.optimize import nnls
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

Z_CLIP = 5.0
STD_FLOOR_REL = 1e-3
STD_FLOOR_ABS = 1e-8
RIDGE_ALPHAS = np.logspace(-1, 6, 15)
STACK_RIDGE_ALPHAS = np.logspace(-3, 3, 13)
BLEND_ROUNDS = 50

BLOCKS = (
    "multirocket",
    "hydra",
    "quant",
    "rdst",
    "rstsf",
    "weasel",
    "mantis",
    "chronos2",
    "tsfresh",
    "drcif",
)
REPRESENTATIONS = {
    "multirockethydra": ("multirocket", "hydra"),
    "quant": ("quant",),
    "rdst": ("rdst",),
    "rstsf": ("rstsf",),
    "weasel": ("weasel",),
    "fm": ("mantis", "chronos2"),
    "tsfresh": ("tsfresh",),
    "drcif": ("drcif",),
}
HEADS = ("ridge", "et")
BASE_MODELS = {
    f"{rep}-{head}": (blocks, head) for rep, blocks in REPRESENTATIONS.items() for head in HEADS
}
STACKERS = ("stack-nnls", "stack-ridge", "stack-et")


# ----------------------------------------------------------------------------- feature blocks


def _make_block(name, seed, n_jobs):
    """An unfitted feature transformer for block ``name``."""
    if name == "multirocket":
        from aeon.transformations.collection.convolution_based import MultiRocket

        return MultiRocket(n_jobs=n_jobs, random_state=seed)
    if name == "hydra":
        from aeon.transformations.collection.convolution_based import HydraTransformer

        return HydraTransformer(n_jobs=n_jobs, random_state=seed)
    if name == "quant":
        from aeon.transformations.collection.interval_based import QUANTTransformer

        return QUANTTransformer()
    if name == "rdst":
        from tscglue.rdst_features import RDSTFloat64

        return RDSTFloat64(n_jobs=n_jobs, random_state=seed)
    if name == "rstsf":
        from tscglue.interval_models import RSTSFRandomTransformer

        return RSTSFRandomTransformer(n_jobs=n_jobs, random_state=seed)
    if name == "weasel":
        from tscglue.weasel_features import WEASELTransformerV2Unsupervised

        return WEASELTransformerV2Unsupervised(random_state=seed, n_jobs=n_jobs)
    if name == "mantis":
        from tscglue.models_tsfm import MantisEmbedding

        return MantisEmbedding()
    if name == "chronos2":
        from tscglue.models_tsfm import Chronos2Embedding

        return Chronos2Embedding()
    if name == "tsfresh":
        from aeon.transformations.collection.feature_based import TSFresh

        return TSFresh(default_fc_parameters="efficient", n_jobs=n_jobs)
    if name == "drcif":
        from tscglue.drcif_features import DrCIFExtractor

        return DrCIFExtractor(random_state=seed, n_jobs=n_jobs)
    raise ValueError(f"unknown feature block {name!r}")


def _finite(Xt):
    Xt = np.asarray(Xt, dtype=np.float32)
    return np.nan_to_num(Xt, nan=0.0, posinf=0.0, neginf=0.0, copy=False)


def _fit_block(name, seed, n_jobs, X_path, model_dir, feature_dir):
    """Fit block ``name`` on the saved training series; save the transformer and its features."""
    X = np.load(X_path)
    transformer = _make_block(name, seed, n_jobs)
    Xt = _finite(transformer.fit_transform(X))
    keep = np.flatnonzero(Xt.max(axis=0) != Xt.min(axis=0))
    if len(keep) == 0:  # every column constant: keep one so the heads still have an input
        keep = np.arange(min(1, Xt.shape[1]))
    with open(Path(model_dir) / f"transformer_{name}.pkl", "wb") as f:
        pickle.dump((transformer, keep), f)
    np.save(Path(feature_dir) / f"Xt_{name}.npy", np.ascontiguousarray(Xt[:, keep]))


def _transform_block(name, X_path, model_dir, feature_dir):
    """Transform the saved series with the fitted block ``name``; save its features."""
    X = np.load(X_path)
    with open(Path(model_dir) / f"transformer_{name}.pkl", "rb") as f:
        transformer, keep = pickle.load(f)
    Xt = _finite(transformer.transform(X))
    np.save(Path(feature_dir) / f"Xt_{name}.npy", np.ascontiguousarray(Xt[:, keep]))


def _run_isolated(target, *args):
    """Run ``target(*args)`` in a fresh process, so its memory is released when it ends."""
    process = multiprocessing.get_context("forkserver").Process(target=target, args=args)
    process.start()
    process.join()
    if process.exitcode != 0:
        raise RuntimeError(
            f"{target.__name__} {args[0]!r} failed with exit code {process.exitcode}"
        )


# ----------------------------------------------------------------------------- scalers and heads


class _ClippedStandardScaler:
    """Standardise with a floor on the standard deviation, then clip to ``[-Z_CLIP, Z_CLIP]``."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0, dtype=np.float64).astype(np.float32)
        std = X.std(axis=0, dtype=np.float64)
        floor = STD_FLOOR_REL * np.abs(self.mean_) + STD_FLOOR_ABS
        self.scale_ = np.maximum(std, floor).astype(np.float32)
        return self

    def transform(self, X):
        Z = (np.asarray(X, dtype=np.float32) - self.mean_) / self.scale_
        return np.clip(Z, -Z_CLIP, Z_CLIP, out=Z)


class _ClippedSparseScaler:
    """Hydra's sparse scaling (masked standardisation of sqrt counts), clipped like the above."""

    def fit(self, X):
        S = np.sqrt(np.clip(np.asarray(X, dtype=np.float32), 0, None))
        epsilon = (S == 0).mean(axis=0) ** 4 + 1e-8
        self.mean_ = S.mean(axis=0)
        self.scale_ = (S.std(axis=0) + epsilon).astype(np.float32)
        return self

    def transform(self, X):
        S = np.sqrt(np.clip(np.asarray(X, dtype=np.float32), 0, None))
        Z = (S - self.mean_) * (S != 0) / self.scale_
        return np.clip(Z, -Z_CLIP, Z_CLIP, out=Z)


def _fit_ridge(alphas, X, y):
    """RidgeCV; refit with the eigendecomposition GCV if the SVD path does not converge."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return RidgeCV(alphas=alphas).fit(X, y)
        except np.linalg.LinAlgError:
            return RidgeCV(alphas=alphas, gcv_mode="eigen").fit(X, y)


class _BlockRidge:
    """Per-block clipped scaling, then RidgeCV; predictions clipped to the training range."""

    def __init__(self, blocks):
        self.blocks = blocks

    def _scaled(self, Xs):
        return np.hstack([s.transform(X) for s, X in zip(self.scalers_, Xs, strict=True)])

    def fit(self, Xs, y):
        self.scalers_ = [
            (_ClippedSparseScaler() if block == "hydra" else _ClippedStandardScaler()).fit(X)
            for block, X in zip(self.blocks, Xs, strict=True)
        ]
        self.ridge_ = _fit_ridge(RIDGE_ALPHAS, self._scaled(Xs), y)
        self.low_, self.high_ = float(y.min()), float(y.max())
        return self

    def predict(self, Xs):
        return np.clip(self.ridge_.predict(self._scaled(Xs)), self.low_, self.high_)


class _BlockExtraTrees:
    """ExtraTrees on the concatenated raw blocks (bounded by the training targets)."""

    def __init__(self, seed):
        self.seed = seed

    def fit(self, Xs, y):
        self.trees_ = ExtraTreesRegressor(
            n_estimators=200, max_features="sqrt", random_state=self.seed, n_jobs=1
        ).fit(np.hstack(Xs), y)
        return self

    def predict(self, Xs):
        return self.trees_.predict(np.hstack(Xs))


def _make_head(model_name, seed):
    blocks, head = BASE_MODELS[model_name]
    return _BlockRidge(blocks) if head == "ridge" else _BlockExtraTrees(seed)


class _NonNegativeLinear:
    """y ~ intercept + P @ w with w >= 0; predictions clipped to the training range."""

    def fit(self, P, y):
        self.p_mean_ = P.mean(axis=0)
        self.y_mean_ = float(y.mean())
        self.coef_, _ = nnls(P - self.p_mean_, y - self.y_mean_)
        self.low_, self.high_ = float(y.min()), float(y.max())
        return self

    def predict(self, P):
        out = (P - self.p_mean_) @ self.coef_ + self.y_mean_
        return np.clip(out, self.low_, self.high_)


class _ClippedRidge:
    def fit(self, P, y):
        self.ridge_ = _fit_ridge(STACK_RIDGE_ALPHAS, P, y)
        self.low_, self.high_ = float(y.min()), float(y.max())
        return self

    def predict(self, P):
        return np.clip(self.ridge_.predict(P), self.low_, self.high_)


def _make_stacker(name, seed, n_jobs):
    if name == "stack-nnls":
        return _NonNegativeLinear()
    if name == "stack-ridge":
        return _ClippedRidge()
    if name == "stack-et":
        return ExtraTreesRegressor(n_estimators=200, random_state=seed, n_jobs=n_jobs)
    raise ValueError(f"unknown stacker {name!r}")


# ----------------------------------------------------------------------------- fold workers


def _save(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _load_blocks(feature_dir, blocks):
    return [np.load(Path(feature_dir) / f"Xt_{b}.npy", mmap_mode="r") for b in blocks]


def _train_base_fold(model_name, fold, train_idx, val_idx, seed, feature_dir, model_dir):
    """Fit one base model on one fold; save it; return its out-of-fold predictions."""
    start = perf_counter()
    with threadpool_limits(limits=1):
        blocks, _ = BASE_MODELS[model_name]
        y = np.load(Path(feature_dir) / "y.npy")
        Xs = _load_blocks(feature_dir, blocks)
        model = _make_head(model_name, seed).fit([X[train_idx] for X in Xs], y[train_idx])
        pred = model.predict([X[val_idx] for X in Xs])
    _save(model, Path(model_dir) / f"{model_name}_f{fold}.pkl")
    return model_name, fold, val_idx, pred, perf_counter() - start


def _predict_base_fold(model_name, fold, feature_dir, model_dir):
    """Predict the saved test features with one base model's fold model."""
    with threadpool_limits(limits=1):
        blocks, _ = BASE_MODELS[model_name]
        model = _load(Path(model_dir) / f"{model_name}_f{fold}.pkl")
        pred = model.predict([np.asarray(X) for X in _load_blocks(feature_dir, blocks)])
    return model_name, fold, pred


def _caruana(C, y, rounds=BLEND_ROUNDS):
    """Greedy ensemble selection with replacement (Caruana et al., 2004) by RMSE.

    ``C`` holds one column of out-of-fold predictions per candidate. Returns non-negative
    weights summing to 1: how often each candidate was picked.
    """
    counts = np.zeros(C.shape[1])
    current = np.zeros(len(y))
    for k in range(1, rounds + 1):
        trial = (current[:, None] * (k - 1) + C) / k
        best = int(np.argmin(((trial - y[:, None]) ** 2).mean(axis=0)))
        counts[best] += 1
        current = trial[:, best]
    return counts / rounds


def _scores(pred, y):
    rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
    total = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((pred - y) ** 2)) / total if total > 0 else 0.0
    return {"rmse": rmse, "r2": r2}


# ----------------------------------------------------------------------------- the regressor


class TSCGlueRegressorV2(BaseRegressor):
    """Stacking regressor for time series extrinsic regression; see the module docstring.

    Parameters
    ----------
    random_state : int or None
        Seed for the feature blocks, the fold splits and the tree models.
    k_folds : int, default=10
        Folds for the base models and the stackers (at most the number of training cases).
    n_jobs : int, default=1
        Threads for feature extraction and processes for fold training (one thread each).
    verbose : int, default=0
        1 prints progress per stage; 2 also per fold model.
    runs_dir : str or None
        Directory for the run folder (features and fitted models); default ``tscglue_runs``.

    Attributes
    ----------
    oof_scores_ : dict
        Out-of-fold RMSE and R^2 (on the standardised target) per base model and stacker.
    stack_inputs_ : list of str
        Base models used by the stackers and the blend (out-of-fold R^2 > 0).
    blend_weights_ : dict
        Blend weight per candidate (kept base models and stackers); weights sum to 1.
    """

    _tags = {"capability:multivariate": True}

    def __init__(self, random_state=None, k_folds=10, n_jobs=1, verbose=0, runs_dir=None):
        self.random_state = random_state
        self.k_folds = k_folds
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.runs_dir = runs_dir
        super().__init__()

    # ----------------------------------------------------------------------------- helpers

    def _log(self, message, level=1):
        if self.verbose >= level:
            print(f"[{perf_counter() - self._t0:8.1f}s] {message}", flush=True)

    def _pool(self):
        return ProcessPoolExecutor(
            max_workers=max(1, int(self.n_jobs)),
            mp_context=multiprocessing.get_context("forkserver"),
        )

    # ----------------------------------------------------------------------------- fit

    def _fit(self, X, y):
        self._t0 = perf_counter()
        rng = np.random.default_rng(self.random_state)
        block_seeds = {b: int(rng.integers(2**31 - 1)) for b in BLOCKS}
        split_seed, stack_seed, model_seed = (int(s) for s in rng.integers(2**31 - 1, size=3))

        run_dir = Path(self.runs_dir or "tscglue_runs") / uuid.uuid4().hex[:16]
        self.run_dir_ = run_dir
        model_dir, feature_dir = run_dir / "models", run_dir / "features_train"
        model_dir.mkdir(parents=True, exist_ok=True)
        feature_dir.mkdir(parents=True, exist_ok=True)

        y = np.asarray(y, dtype=np.float64)
        self.y_mean_ = float(y.mean())
        self.y_scale_ = float(y.std()) or 1.0
        yz = (y - self.y_mean_) / self.y_scale_
        n = len(yz)
        X_path = feature_dir / "X.npy"
        np.save(X_path, np.asarray(X, dtype=np.float64))
        np.save(feature_dir / "y.npy", yz)
        self._log(f"fit: {X.shape} (cases, channels, length), run dir {run_dir}")

        try:
            # 1. feature blocks
            for block in BLOCKS:
                start = perf_counter()
                _run_isolated(
                    _fit_block,
                    block,
                    block_seeds[block],
                    int(self.n_jobs),
                    X_path,
                    model_dir,
                    feature_dir,
                )
                width = np.load(feature_dir / f"Xt_{block}.npy", mmap_mode="r").shape[1]
                self._log(f"block {block}: {width} features in {perf_counter() - start:.1f}s")

            # 2. base models, one shared K-fold split, fold-major task order
            folds = list(
                KFold(
                    n_splits=min(int(self.k_folds), n), shuffle=True, random_state=split_seed
                ).split(np.zeros(n))
            )
            self.n_folds_ = len(folds)
            tasks = [
                (name, fold, train_idx, val_idx, model_seed + 1000 * i + fold)
                for fold, (train_idx, val_idx) in enumerate(folds)
                for i, name in enumerate(BASE_MODELS)
            ]
            oof = {name: np.full(n, np.nan) for name in BASE_MODELS}
            with self._pool() as pool:
                futures = [
                    pool.submit(_train_base_fold, *task, feature_dir, model_dir) for task in tasks
                ]
                for future in as_completed(futures):
                    name, fold, val_idx, pred, seconds = future.result()
                    oof[name][val_idx] = pred
                    self._log(f"base {name} fold {fold}: {seconds:.1f}s", level=2)

            self.oof_scores_ = {name: _scores(oof[name], yz) for name in BASE_MODELS}
            for name in BASE_MODELS:
                s = self.oof_scores_[name]
                self._log(f"base {name}: OOF RMSE {s['rmse']:.4f}, R^2 {s['r2']:.4f}")

            # 3. keep base models that beat predicting the mean (at least the best one)
            keep = [name for name in BASE_MODELS if self.oof_scores_[name]["r2"] > 0]
            if not keep:
                keep = [min(BASE_MODELS, key=lambda m: self.oof_scores_[m]["rmse"])]
            self.stack_inputs_ = keep
            self._log(f"stacking on {len(keep)} of {len(BASE_MODELS)} base models")

            # 4. stackers on the kept base models' out-of-fold predictions
            P = np.column_stack([oof[name] for name in keep])
            stack_folds = list(
                KFold(n_splits=len(folds), shuffle=True, random_state=stack_seed).split(np.zeros(n))
            )
            stack_oof = {}
            for name in STACKERS:
                stack_oof[name] = np.full(n, np.nan)
                for fold, (train_idx, val_idx) in enumerate(stack_folds):
                    model = _make_stacker(name, stack_seed + fold, int(self.n_jobs))
                    model.fit(P[train_idx], yz[train_idx])
                    stack_oof[name][val_idx] = model.predict(P[val_idx])
                    _save(model, model_dir / f"{name}_f{fold}.pkl")
                self.oof_scores_[name] = _scores(stack_oof[name], yz)
                s = self.oof_scores_[name]
                self._log(f"{name}: OOF RMSE {s['rmse']:.4f}, R^2 {s['r2']:.4f}")

            # 5. blend
            candidates = keep + list(STACKERS)
            C = np.column_stack([oof[c] if c in oof else stack_oof[c] for c in candidates])
            weights = _caruana(C, yz)
            self.blend_weights_ = {c: float(w) for c, w in zip(candidates, weights, strict=True)}
            blend = _scores(C @ weights, yz)
            self._log(
                f"blend: OOF RMSE {blend['rmse']:.4f}, R^2 {blend['r2']:.4f}; weights "
                + ", ".join(f"{c}={w:.2f}" for c, w in self.blend_weights_.items() if w > 0)
            )
        finally:
            shutil.rmtree(feature_dir, ignore_errors=True)
        return self

    # ----------------------------------------------------------------------------- predict

    def _predict(self, X):
        self._t0 = perf_counter()
        model_dir = self.run_dir_ / "models"
        feature_dir = self.run_dir_ / f"features_test_{uuid.uuid4().hex[:8]}"
        feature_dir.mkdir(parents=True, exist_ok=True)
        try:
            X_path = feature_dir / "X.npy"
            np.save(X_path, np.asarray(X, dtype=np.float64))
            needed = sorted({b for m in self.stack_inputs_ for b in BASE_MODELS[m][0]})
            for block in needed:
                start = perf_counter()
                _run_isolated(_transform_block, block, X_path, model_dir, feature_dir)
                self._log(f"block {block}: transformed in {perf_counter() - start:.1f}s")

            base = {name: np.zeros(len(X)) for name in self.stack_inputs_}
            with self._pool() as pool:
                futures = [
                    pool.submit(_predict_base_fold, name, fold, feature_dir, model_dir)
                    for fold in range(self.n_folds_)
                    for name in self.stack_inputs_
                ]
                for future in as_completed(futures):
                    name, _, pred = future.result()
                    base[name] += pred / self.n_folds_

            P = np.column_stack([base[name] for name in self.stack_inputs_])
            preds = dict(base)
            for name in STACKERS:
                preds[name] = np.mean(
                    [
                        _load(model_dir / f"{name}_f{fold}.pkl").predict(P)
                        for fold in range(self.n_folds_)
                    ],
                    axis=0,
                )
            yz = sum(w * preds[c] for c, w in self.blend_weights_.items())
            self._log("predict done")
            return yz * self.y_scale_ + self.y_mean_
        finally:
            shutil.rmtree(feature_dir, ignore_errors=True)
