import numpy as np

from . import _native
from ._base import Model, TransformerMixin
from .backend import dispatch


class StandardScaler(TransformerMixin, Model):
    def fit(self, X, y=None):
        x = self._input(X, fit=True, check=False)
        stats = dispatch(self, True, "stats", x.size, _native.stats, x, False)
        self.mean_, self.scale_, self.var_ = np.split(stats, 3)
        self.n_samples_seen_ = len(x)
        return self

    def transform(self, X):
        if getattr(type(X), "_pyrust_array", False):
            return X._stage(self, "transform")
        x = self._input(X, check=False)
        return dispatch(
            self,
            False,
            "transform",
            x.size,
            _native.transform,
            x,
            self.mean_,
            self.scale_,
            None,
        )

    def inverse_transform(self, X):
        return self._input(X) * self.scale_ + self.mean_
