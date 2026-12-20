"""Turn series of different lengths into equal-length series."""

import numpy as np
from aeon.transformations.collection import BaseCollectionTransformer


def _resample(x, length):
    """x: (C, L) -> (C, length) by linear interpolation per channel, end points kept."""
    n = x.shape[1]
    if n == 1:
        return np.repeat(x, length, axis=1)
    pos = np.linspace(0, n - 1, length)
    return np.stack([np.interp(pos, np.arange(n), c) for c in x])


class FrontPadResample(BaseCollectionTransformer):
    """Unequal-length series -> equal length ``max_len_ + res_len_`` (strategy "S9c").

    Each series x becomes ``[front pad | x | resampled x]``:

    * ``max_len_`` is the longest TRAIN series. A shorter x is padded in front with its
      first value. A longer x keeps its last ``max_len_`` values.
    * ``res_len_`` is the ``resample_percentile`` (default median) of the TRAIN lengths.
      x is resampled to it and shifted by ``x[-1] - x[0]``, so it starts at ``x[-1]``
      and the join has no jump.

    Series are independent: nothing but the two train lengths is fitted.
    """

    _tags = {
        "capability:unequal_length": True,
        "removes_unequal_length": True,
        "X_inner_type": ["np-list", "numpy3D"],
        "fit_is_empty": False,
    }

    def __init__(self, resample_percentile=50):
        self.resample_percentile = resample_percentile
        super().__init__()

    def _fit(self, X, y=None):
        lengths = np.array([x.shape[1] for x in X])
        self.max_len_ = int(lengths.max())
        self.res_len_ = max(int(np.percentile(lengths, self.resample_percentile)), 1)
        return self

    def _transform(self, X, y=None):
        out = np.empty((len(X), X[0].shape[0], self.max_len_ + self.res_len_), np.float32)
        for i, x in enumerate(X):
            x = np.asarray(x)
            front = x[:, -self.max_len_ :]
            n = front.shape[1]
            out[i, :, : self.max_len_ - n] = front[:, :1]
            out[i, :, self.max_len_ - n : self.max_len_] = front
            out[i, :, self.max_len_ :] = _resample(x, self.res_len_) + (x[:, -1:] - x[:, :1])
        return out
