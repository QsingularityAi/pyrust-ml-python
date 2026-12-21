import numpy as np
from . import _native
from ._base import Model, TransformerMixin


class StandardScaler(TransformerMixin, Model):
    def fit(self, X, y=None):
        x = self._input(X, fit=True, check=False)
        stats = _native.stats(x, False)
        self.mean_, self.scale_, self.var_ = np.split(stats, 3)
        self.n_samples_seen_ = len(x)
        return self

    def transform(self, X):
        return _native.transform(self._input(X, check=False), self.mean_, self.scale_)

    def inverse_transform(self, X):
        return self._input(X) * self.scale_ + self.mean_
