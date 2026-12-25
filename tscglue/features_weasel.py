"""WEASEL v2 dictionary features."""

from contextlib import contextmanager

import numpy as np
from aeon.transformations.collection import BaseCollectionTransformer
from joblib import parallel_config
from joblib.externals.loky import get_reusable_executor
from scipy.sparse import csr_matrix
from aeon.classification.dictionary_based._weasel_v2 import WEASELTransformerV2

from tscglue.features_tsfm import select_channels


class WEASELTransformerV2Unsupervised(BaseCollectionTransformer):
    """WEASELTransformerV2 usable in this project's unsupervised feature pipeline.

    Upstream always does ``y.copy()`` in fit_transform, but feature_selection="none"
    means y is otherwise unused, so a placeholder y stands in for the real labels
    that the shared feature-fitting call sites don't have access to.

    aeon asks joblib for threads (``prefer="threads"``) and its SFA code holds the GIL,
    so n_jobs gives no speedup. ``backend="loky"`` overrides that with processes.
    ``backend=None`` keeps aeon's behavior.

    With 2 or more channels, ``multivariate_width`` bounds the output: channels are kept by the
    Chronos rule (``select_channels``), and each kept channel's features are added into
    ``multivariate_width`` columns with a seeded hash (4 slots per column, counts stay
    non-negative for chi2) that depends only on the seed, channel and column index, so series
    are transformed independently of each other.
    One channel's matrix exists at a time. ``None`` keeps every channel, stacked side by side.
    One channel is never changed.
    """

    _tags = {
        "capability:multivariate": True,
        "output_data_type": "Tabular",
        "algorithm_type": "dictionary",
    }

    def __init__(
        self,
        min_window=4,
        norm_options=(False,),
        word_lengths=(7, 8),
        use_first_differences=(True, False),
        max_feature_count=30_000,
        random_state=None,
        n_jobs=4,
        backend=None,
        multivariate_width=32768,
    ):
        self.min_window = min_window
        self.norm_options = norm_options
        self.word_lengths = word_lengths
        self.use_first_differences = use_first_differences
        self.max_feature_count = max_feature_count
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.backend = backend
        self.multivariate_width = multivariate_width

        super().__init__()

    @contextmanager
    def _context(self):
        if self.backend is None:
            yield
            return
        try:
            with parallel_config(backend=self.backend):
                yield
        finally:
            # loky keeps idle workers for 300 s, which stalls exit of multiprocessing children.
            if self.backend == "loky":
                get_reusable_executor().shutdown(wait=True)

    def _fit(self, X, y=None):
        with self._context():
            self._fit_channels(X, y)
        return self

    def _fit_transform(self, X, y=None):
        with self._context():
            return self._fit_channels(X, y)

    def _transform(self, X, y=None):
        with self._context():
            return self._transform_channels(X)

    def _fold(self, out, features, channel):
        """Add ``features`` into ``out`` through the hash of this channel."""
        width = features.shape[1]
        rng = np.random.default_rng([self._seed(), channel, width])
        slots = 4
        cols = rng.integers(0, self.multivariate_width, size=width * slots)
        hash_matrix = csr_matrix(
            (np.ones(width * slots), (np.repeat(np.arange(width), slots), cols)),
            shape=(width, self.multivariate_width),
        )
        out += np.asarray(features @ hash_matrix)

    def _seed(self):
        return 0 if self.random_state is None else int(self.random_state)

    def _fit_channels(self, X, y=None):
        if y is None:
            y = np.zeros(X.shape[0], dtype=int)

        n_channels = self.n_channels_ = X.shape[1]
        folded = n_channels > 1 and self.multivariate_width is not None
        self.channels_ = (
            select_channels(n_channels, seed=self._seed()) if folded else np.arange(n_channels)
        )
        self.transformers_ = []
        Xt = []
        out = np.zeros((X.shape[0], self.multivariate_width)) if folded else None
        for channel in self.channels_:
            transformer = WEASELTransformerV2(
                min_window=self.min_window,
                norm_options=self.norm_options,
                word_lengths=self.word_lengths,
                use_first_differences=self.use_first_differences,
                feature_selection="none",
                max_feature_count=self.max_feature_count,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )
            features = transformer.fit_transform(X[:, channel : channel + 1], y)
            self.transformers_.append(transformer)
            if folded:
                self._fold(out, features, channel)
            else:
                Xt.append(features)
        return out if folded else np.hstack(Xt)

    def _transform_channels(self, X):
        if X.shape[1] != self.n_channels_:
            raise ValueError("X must have the same number of channels as the training data")
        if not (X.shape[1] > 1 and self.multivariate_width is not None):
            return np.hstack(
                [t.transform(X[:, c : c + 1]) for c, t in zip(self.channels_, self.transformers_)]
            )
        out = np.zeros((X.shape[0], self.multivariate_width))
        for channel, transformer in zip(self.channels_, self.transformers_):
            self._fold(out, transformer.transform(X[:, channel : channel + 1]), channel)
        return out
