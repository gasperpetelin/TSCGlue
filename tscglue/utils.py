"""Utility functions for AutoTSC."""

import multiprocessing
import os
import pickle
import subprocess
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from aeon.datasets import load_classification
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

#: Metrics :func:`score_predictions` accepts. All but ``log_loss`` are higher-is-better.
EVAL_METRICS = ("accuracy", "f1", "log_loss", "roc_auc", "average_precision")


def log(message: str, level: int, verbose: int, start_time=None, current_time=None):
    if verbose >= level:
        if start_time is not None:
            if current_time is None:
                current_time = perf_counter()
            print(f"[{current_time - start_time:.2f}s] {message}")
        else:
            print(message)


def score_predictions(y_true, proba, classes, metric: str) -> float:
    """Score probability predictions against ``y_true``.

    ``proba`` has one column per entry of ``classes``, in that order. Label-based
    metrics take the argmax and compare as strings so mixed label dtypes still match.
    Multiclass ``roc_auc`` and ``average_precision`` are macro-averaged one-vs-rest.
    """
    if metric == "accuracy":
        preds = np.asarray(classes)[np.argmax(proba, axis=1)]
        return float(accuracy_score(np.asarray(y_true, dtype=str), np.asarray(preds, dtype=str)))
    if metric == "f1":
        preds = np.asarray(classes)[np.argmax(proba, axis=1)]
        return float(
            f1_score(
                np.asarray(y_true, dtype=str),
                np.asarray(preds, dtype=str),
                average="macro",
            )
        )
    if metric == "log_loss":
        return float(log_loss(y_true, proba, labels=classes))
    if metric == "roc_auc":
        if len(classes) == 2:
            return float(roc_auc_score(y_true, proba[:, 1]))
        return float(roc_auc_score(y_true, proba, multi_class="ovr", labels=classes))
    if metric == "average_precision":
        if len(classes) == 2:
            return float(average_precision_score(y_true, proba[:, 1]))
        return float(
            average_precision_score(label_binarize(y_true, classes=classes), proba, average="macro")
        )
    raise ValueError(f"Unknown eval_metric: {metric!r}")


def save_array(X, name, directory, dtype=None, repetition=None):
    if dtype is not None:
        X = np.asarray(X, dtype=dtype)
    suffix = f"_r_{repetition}" if repetition is not None else ""
    path = f"{directory}/{name}{suffix}.npy"
    np.save(path, X)
    size = os.path.getsize(path) / (1024 * 1024)
    return path, X.shape, size


def read_array(name, directory, repetition=None, mmap_mode="r", allow_pickle=False):
    suffix = f"_r_{repetition}" if repetition is not None else ""
    path = f"{directory}/{name}{suffix}.npy"
    # TODO remove allow_pickle=True once all features/models are numpy arrays
    return np.load(path, mmap_mode=mmap_mode, allow_pickle=allow_pickle)


def save_model(model, name, directory, repetition=None, fold=None):
    rep_suffix = f"_r_{repetition}" if repetition is not None else ""
    fold_suffix = f"_f_{fold}" if fold is not None else ""
    path = f"{directory}/{name}{rep_suffix}{fold_suffix}.pkl"
    os.makedirs(directory, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    size = os.path.getsize(path)
    return path, size


def read_model(name, directory, repetition=None, fold=None):
    directory = str(directory)
    rep_suffix = f"_r_{repetition}" if repetition is not None else ""
    fold_suffix = f"_f_{fold}" if fold is not None else ""
    path = f"{directory}/{name}{rep_suffix}{fold_suffix}.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def _noop():
    return None


def _run_in_subprocess(target, args):
    """Run target(*args) in a fresh spawned subprocess.

    Uses 'spawn' context to avoid inheriting state (e.g. GPU memory, open file
    descriptors, TensorFlow/PyTorch globals) from the parent process, which can
    cause hangs or incorrect behaviour with foundation-model transformers.
    """
    mp_ctx = multiprocessing.get_context("forkserver")
    p = mp_ctx.Process(target=target, args=args)
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"Subprocess failed with exit code {p.exitcode}")


def require_torch():
    try:
        import torch

        return torch
    except ImportError as exc:
        raise ImportError(
            "This feature requires PyTorch. Install with:\n"
            "  pip install 'tscglue[torch]'\n"
            "  uv pip install 'tscglue[cpu]'\n"
            "  uv pip install 'tscglue[cu124]'\n"
            "  uv pip install 'tscglue[cu132]'"
        ) from exc


def count_gpus() -> tuple[int, int]:
    """GPUs visible to (torch, nvidia-smi); 0 for whichever is unavailable."""
    try:
        import torch

        n_torch = torch.cuda.device_count()
    except Exception:
        n_torch = 0
    try:
        n_smi = len(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
            .splitlines()
        )
    except Exception:
        n_smi = 0
    return n_torch, n_smi


@dataclass(frozen=True)
class FeatureSpec:
    feature_name: str
    feature_seed: int | None = None
    use_subprocess: bool = True
    support_gpu: bool = False

    def get_feature_id(self):
        return (
            f"{self.feature_name}_s_{self.feature_seed}"
            if self.feature_seed is not None
            else self.feature_name
        )

    @staticmethod
    def split_lanes(features) -> tuple[list["FeatureSpec"], list["FeatureSpec"]]:
        """Split specs into (device lane, cpu lane) on ``support_gpu``, keeping order.

        Only meaningful when a device is available; callers without one run every
        spec on the main thread rather than splitting.
        """
        gpu: list[FeatureSpec] = []
        cpu: list[FeatureSpec] = []
        for ft in features:
            (gpu if ft.support_gpu else cpu).append(ft)
        return gpu, cpu


@dataclass(frozen=True)
class ModelSpec:
    model_name: str
    model_seed: int
    level: int
    features: tuple[FeatureSpec, ...]
    fold_seeds: tuple[int, ...]

    def get_model_id(self):
        return f"{self.model_name}_s_{self.model_seed}"

    @property
    def n_repetitions(self) -> int:
        return len(self.fold_seeds)


def load_dataset(dataset_name):
    """Load and normalize a dataset."""
    X_train, y_train = load_classification(dataset_name, split="train")
    X_test, y_test = load_classification(dataset_name, split="test")
    return X_train, y_train, X_test, y_test


def make_X(n_samples=20, n_channels=1, n_timepoints=64, seed=0):
    """Random float32 series, shape (n_samples, n_channels, n_timepoints)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_samples, n_channels, n_timepoints)).astype(np.float32)




def get_folds(y, n_splits=10, random_state=None):
    """Train/validation index splits: stratified round-robin folds for any class size.

    The classes and the cases within each class are shuffled, then the cases are dealt to
    the folds in turn, continuing across classes, so fold sizes differ by at most one. A
    class with c cases lands in min(c, n_splits) folds, so with c >= 2 every training part
    keeps it. For a regression target every distinct value counts as a class.
    """
    y = np.asarray(y)
    if n_splits > len(y):
        raise ValueError(
            f"n_splits={n_splits} cannot be greater than the number of samples {len(y)}"
        )
    rng = np.random.default_rng(random_state)
    fold_of = np.empty(len(y), dtype=int)
    offset = 0
    for cls in rng.permutation(np.unique(y)):
        idx = rng.permutation(np.flatnonzero(y == cls))
        fold_of[idx] = (offset + np.arange(len(idx))) % n_splits
        offset += len(idx)
    return [
        (np.flatnonzero(fold_of != k).tolist(), np.flatnonzero(fold_of == k).tolist())
        for k in range(n_splits)
    ]
