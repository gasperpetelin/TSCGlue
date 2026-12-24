"""WEASEL v2 dictionary features."""

from contextlib import contextmanager

import numpy as np
from joblib import parallel_config
from joblib.externals.loky import get_reusable_executor
from aeon.classification.dictionary_based._weasel_v2 import WEASELTransformerV2


class WEASELTransformerV2Unsupervised(WEASELTransformerV2):
    """WEASELTransformerV2 usable in this project's unsupervised feature pipeline.

    Upstream always does ``y.copy()`` in fit_transform, but feature_selection="none"
    means y is otherwise unused, so a placeholder y stands in for the real labels
    that the shared feature-fitting call sites don't have access to.

    aeon asks joblib for threads (``prefer="threads"``) and its SFA code holds the GIL,
    so n_jobs gives no speedup. ``backend="loky"`` overrides that with processes.
    ``backend=None`` keeps aeon's behavior.
    """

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
    ):
        super().__init__(
            min_window=min_window,
            norm_options=norm_options,
            word_lengths=word_lengths,
            use_first_differences=use_first_differences,
            feature_selection="none",
            max_feature_count=max_feature_count,
            random_state=random_state,
            n_jobs=n_jobs,
        )
        self.backend = backend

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

    def fit_transform(self, X, y=None):
        with self._context():
            return self._fit_transform(X, y)

    def _fit_transform(self, X, y=None):
        if y is None:
            y = np.zeros(X.shape[0], dtype=int)

        self.transformers_ = []
        Xt = []
        for channel in range(X.shape[1]):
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
            Xt.append(transformer.fit_transform(X[:, channel : channel + 1], y))
            self.transformers_.append(transformer)
        return np.hstack(Xt)

    def transform(self, X, y=None):
        with self._context():
            return self._transform_channels(X)

    def _transform_channels(self, X):
        if X.shape[1] != len(self.transformers_):
            raise ValueError("X must have the same number of channels as the training data")
        return np.hstack(
            [
                transformer.transform(X[:, channel : channel + 1])
                for channel, transformer in enumerate(self.transformers_)
            ]
        )

    def _transform(self, X, y=None):
        return super()._transform(np.asarray(X, dtype=np.float64), y)
