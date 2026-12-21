"""Turn series of different lengths into equal-length series."""

import numpy as np
from aeon.transformations.collection import BaseCollectionTransformer
from aeon.transformations.collection.unequal_length import Resizer


class FrontPadResample(BaseCollectionTransformer):
    """Unequal-length series -> equal length ``max_len_ + res_len_`` (strategy "S9c").

    Each series x becomes ``[front pad | x | resampled x]``:

    * ``max_len_`` is the longest TRAIN series. A shorter x is padded in front with its
      first value. A longer x keeps its last ``max_len_`` values.
    * ``res_len_`` is the median of the TRAIN lengths.
      x is resampled to it and shifted by ``x[-1] - x[0]``, so it starts at ``x[-1]``
      and the join has no jump.

    Series are independent: nothing but the two train lengths is fitted.
    """

    _tags = {
        "capability:unequal_length": True,
        "removes_unequal_length": True,
        "X_inner_type": ["np-list", "numpy3D"],
    }

    def __init__(self):
        super().__init__()

    def _fit(self, X, y=None):
        lengths = np.array([x.shape[1] for x in X])
        self.max_len_ = int(lengths.max())
        self.res_len_ = max(int(np.median(lengths)), 2)
        self._resizer = Resizer(resized_length=self.res_len_)
        return self

    def _transform(self, X, y=None):
        out = np.empty((len(X), X[0].shape[0], self.max_len_ + self.res_len_), np.float32)
        resized = self._resizer.transform(list(X))
        for i, x in enumerate(X):
            front = x[:, -self.max_len_ :]
            n = front.shape[1]
            out[i, :, : self.max_len_ - n] = front[:, :1]
            out[i, :, self.max_len_ - n : self.max_len_] = front
            out[i, :, self.max_len_ :] = resized[i] + (x[:, -1:] - x[:, :1])
        return out
