import numpy as np

from . import _native
from ._base import ClassifierMixin, Model, RegressorMixin, positive, target
from .backend import dispatch


def _checked_centers(x, ids, k):
    _native.check(x)
    return _native.centers(x, ids, k)


class NearestCentroid(ClassifierMixin, Model):
    def fit(self, X, y):
        x = self._input(X, fit=True, check=False)
        ids = self._encode(y, len(x))
        self.centroids_, _ = dispatch(
            self, True, "centers", x.size, _checked_centers, x, ids, len(self.classes_)
        )
        return self

    def predict(self, X):
        x = self._input(X, check=False)
        ids = dispatch(
            self,
            False,
            "nearest_labels",
            x.size * len(self.centroids_),
            _native.nearest_labels,
            x,
            self.centroids_,
        )
        return self.classes_[ids]


def _store_cpu(x):
    _native.check(x)
    return x.copy()


class _Neighbors(Model):
    def __init__(self, n_neighbors=5, *, backend="auto"):
        self.backend = backend
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        x = self._input(X, fit=True, check=False)
        if positive(self.n_neighbors) > len(x):
            raise ValueError("More neighbors than training samples")
        self._x = dispatch(self, True, "store", x.size, _store_cpu, x)
        self._y = (
            self._encode(y, len(x))
            if isinstance(self, ClassifierMixin)
            else target(y, len(x), True).copy()
        )
        return self

    def _labels(self, X):
        x = self._input(X)

        def cpu(x, train, k):
            return _native.topk(x, np.ascontiguousarray(train), k)

        return self._y[
            dispatch(
                self,
                False,
                "topk",
                x.size * len(self._x),
                cpu,
                x,
                self._x,
                positive(self.n_neighbors),
            )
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
