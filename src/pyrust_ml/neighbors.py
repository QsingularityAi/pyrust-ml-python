import numpy as np
from . import _native
from ._base import Model, ClassifierMixin, RegressorMixin, positive, target


class NearestCentroid(ClassifierMixin, Model):
    def fit(self, X, y):
        x = self._input(X, fit=True)
        ids = self._encode(y, len(x))
        self.centroids_, _ = _native.centers(x, ids, len(self.classes_))
        return self

    def predict(self, X):
        ids, _ = _native.assign(self._input(X), self.centroids_)
        return self.classes_[ids]


class _Neighbors(Model):
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        x = self._input(X, fit=True)
        if positive(self.n_neighbors) > len(x):
            raise ValueError("More neighbors than training samples")
        self._x = x.copy()
        self._y = (
            self._encode(y, len(x))
            if isinstance(self, ClassifierMixin)
            else target(y, len(x), True).copy()
        )
        return self

    def _labels(self, X):
        return self._y[
            _native.topk(self._input(X), self._x, positive(self.n_neighbors))
        ]


class KNeighborsClassifier(ClassifierMixin, _Neighbors):
    def predict_proba(self, X):
        ids = self._labels(X)
        counts = np.zeros((len(ids), len(self.classes_)))
        np.add.at(counts, (np.arange(len(ids))[:, None], ids), 1)
        return counts / ids.shape[1]

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class KNeighborsRegressor(RegressorMixin, _Neighbors):
    def predict(self, X):
        return self._labels(X).mean(axis=1)
