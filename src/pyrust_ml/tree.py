"""Numeric histogram trees. All nodes share the same training cut points."""

import numpy as np

from . import _native
from ._base import ClassifierMixin, Model, RegressorMixin, positive, target
from .backend import dispatch


def _walks(model, x, trees, aggregate=False):
    def cpu(x, trees, aggregate):
        _native.check(x)
        values = (_native.walk(x, t) for t in trees)
        if isinstance(aggregate, tuple):
            leaves, k = aggregate
            totals = np.zeros((len(x), k))
            for table, ids in zip(leaves, values):
                totals += table[ids.astype(int)]
            return totals
        return sum(values) if aggregate else values

    return dispatch(
        model,
        False,
        "walks",
        len(x) * len(trees) * model.max_depth,
        cpu,
        x,
        trees,
        aggregate,
    )


def _grid(model, x):
    lo = x.min(axis=0).astype(float)
    hi = x.max(axis=0).astype(float)
    cuts = np.linspace(lo, hi, 129)[1:-1].T.astype("f", order="C")
    return dispatch(
        model, True, "bin_features", x.size, _native.bin_features, x, cuts
    ), cuts


def _grow(grid, y, ids, depth, k, rng, subset, curvature=None):
    bins, cuts = grid
    d = cuts.shape[0]
    features = np.arange(d, dtype=np.int64)
    nodes = []
    leaves = []

    def visit(indices, level):
        h = len(nodes)
        nodes.append(None)
        if level < depth and len(indices) > 1:
            candidates = features if subset == d else rng.permutation(features)[:subset]
            j, b = _native.split(bins, y, indices, candidates, k)
            if j >= 0:
                mask = bins[indices, j] <= b
                left = visit(indices[mask], level + 1)
                right = visit(indices[~mask], level + 1)
                nodes[h] = (j, cuts[j, b], left, right)
                return h
        if k:
            value = len(leaves)
            counts = np.bincount(y[indices].astype(int), minlength=k)
            leaves.append(counts / len(indices))
        elif curvature is not None:
            weight = curvature[indices].sum()
            value = y[indices].sum() / weight if weight > 1e-12 else 0.0
        else:
            value = y[indices].mean()
        nodes[h] = (-1, value, 0, 0)
        return h

    visit(ids, 0)
    return np.array(nodes, dtype=float), np.array(leaves)


def _depth(depth):
    if positive(depth) > 32:
        raise ValueError("Maximum supported tree depth is 32")
    return depth


class _Trees(Model):
    def __init__(self, *, max_depth=8, random_state=None, backend="auto"):
        self.backend = backend
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X, y):
        x = self._input(X, fit=True)
        n, d = x.shape
        rng = np.random.default_rng(self.random_state)
        forest = hasattr(self, "n_estimators")
        count = positive(self.n_estimators) if forest else 1
        if isinstance(self, ClassifierMixin):
            labels = self._encode(y, n).astype(float)
            k = len(self.classes_)
        else:
            labels = np.ascontiguousarray(target(y, n, True))
            k = 0
        subset = max(1, int(np.sqrt(d))) if k and forest else d
        grid = _grid(self, x)
        self.estimators_ = [
            _grow(
                grid,
                labels,
                rng.integers(n, size=n, dtype=np.int64)
                if forest
                else np.arange(n, dtype=np.int64),
                _depth(self.max_depth),
                k,
                rng,
                subset,
            )
            for _ in range(count)
        ]
        return self


class DecisionTreeClassifier(ClassifierMixin, _Trees):
    def predict_proba(self, X):
        x = self._input(X, check=False)
        p = _walks(
            self,
            x,
            [t for t, _ in self.estimators_],
            ([leaves for _, leaves in self.estimators_], len(self.classes_)),
        )
        return p / len(self.estimators_)

    def predict(self, X):
        if len(self.estimators_) == 1:
            nodes, leaves = self.estimators_[0]
            ids = next(iter(_walks(self, self._input(X, check=False), [nodes]))).astype(
                int
            )
            return self.classes_[leaves.argmax(axis=1)[ids]]
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class DecisionTreeRegressor(RegressorMixin, _Trees):
    def predict(self, X):
        x = self._input(X, check=False)
        return _walks(self, x, [t for t, _ in self.estimators_], aggregate=True) / len(
            self.estimators_
        )
