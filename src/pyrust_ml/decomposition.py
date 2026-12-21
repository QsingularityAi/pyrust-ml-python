import numpy as np

from . import _native
from ._base import Model, TransformerMixin, positive
from .backend import dispatch


class PCA(TransformerMixin, Model):
    def __init__(self, n_components=None, *, backend="auto"):
        self.backend = backend
        self.n_components = n_components

    def fit(self, X, y=None):
        x = self._input(X, fit=True, check=False)
        n, d = x.shape
        k = min(n, d) if self.n_components is None else positive(self.n_components)
        if n < 2 or k > min(n, d):
            raise ValueError("Invalid PCA dimensions")
        stats = dispatch(self, True, "stats", x.size * d, _native.stats, x, True)
        self.mean_ = stats[:d].copy()
        values, vectors = np.linalg.eigh(stats[d:].reshape(d, d), UPLO="L")
        basis = vectors.T[::-1][:k].copy()
        basis *= np.sign(basis[np.arange(k), np.abs(basis).argmax(axis=1)])[:, None]
        self.components_ = basis.astype(np.float32)
        variance = values[::-1].clip(min=0) / (n - 1)
        self.explained_variance_ = variance[:k]
        self.explained_variance_ratio_ = variance[:k] / (variance.sum() or 1)
        self.singular_values_ = np.sqrt(variance[:k] * (n - 1))
        self.n_components_ = k
        return self

    def transform(self, X):
        if getattr(type(X), "_pyrust_array", False):
            return X._stage(self, "transform")
        x = self._input(X, check=False)
        return dispatch(
            self,
            False,
            "transform",
            x.size * self.n_components_,
            _native.transform,
            x,
            self.mean_,
            None,
            self.components_,
        )

    def inverse_transform(self, X):
        return np.asarray(X) @ self.components_ + self.mean_
