import numpy as np

from . import _native
from ._base import ClassifierMixin, Model, RegressorMixin, positive, target
from .tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    _depth,
    _grid,
    _grow,
    _walks,
)


class RandomForestClassifier(DecisionTreeClassifier):
    def __init__(
        self, n_estimators=100, *, max_depth=8, random_state=None, backend="auto"
    ):
        super().__init__(
            max_depth=max_depth, random_state=random_state, backend=backend
        )
        self.n_estimators = n_estimators


class RandomForestRegressor(DecisionTreeRegressor):
    def __init__(
        self, n_estimators=100, *, max_depth=8, random_state=None, backend="auto"
    ):
        super().__init__(
            max_depth=max_depth, random_state=random_state, backend=backend
        )
        self.n_estimators = n_estimators


def _sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -700, 700)))


class _Boost(Model):
    def __init__(
        self,
        *,
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        random_state=None,
        backend="auto",
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.backend = backend
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        x = self._input(X, fit=True)
        if not 0 < self.learning_rate < np.inf:
            raise ValueError("Expected a positive finite learning rate")
        n, d = x.shape
        binary = isinstance(self, ClassifierMixin)
        if binary:
            y = self._encode(y, n).astype(float)
            if len(self.classes_) != 2:
                raise ValueError("Gradient boosting supports binary classification")
            p = y.mean()
            self.base_ = np.log(p / (1 - p))
        else:
            y = target(y, n, True)
            self.base_ = y.mean()
        scores = np.full(n, self.base_)
        self.estimators_ = []
        grid = _grid(self, x)
        ids = np.arange(n, dtype=np.int64)
        for _ in range(positive(self.n_estimators)):
            predictions = _sigmoid(scores) if binary else scores
            curvature = predictions * (1 - predictions) if binary else None
            nodes, _ = _grow(
                grid,
                y - predictions,
                ids,
                _depth(self.max_depth),
                0,
                None,
                d,
                curvature,
            )
            self.estimators_.append(nodes)
            scores += self.learning_rate * _native.walk(x, nodes)
        return self

    def _scores(self, X):
        x = self._input(X, check=False)
        return self.base_ + self.learning_rate * _walks(
            self, x, self.estimators_, aggregate=True
        )


class GradientBoostingRegressor(RegressorMixin, _Boost):
    def predict(self, X):
        return self._scores(X)


class GradientBoostingClassifier(ClassifierMixin, _Boost):
    def decision_function(self, X):
        return self._scores(X)

    def predict_proba(self, X):
        p = _sigmoid(self._scores(X))
        return np.column_stack((1 - p, p))

    def predict(self, X):
        return self.classes_[(self._scores(X) > 0).astype(int)]
