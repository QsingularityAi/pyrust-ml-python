"""A small estimator contract, with optional scikit-learn interoperability."""

import inspect

import numpy as np

from . import _native

try:
    from sklearn.base import (
        BaseEstimator,
        ClassifierMixin,
        ClusterMixin,
        RegressorMixin,
        TransformerMixin,
    )
except ImportError:

    class BaseEstimator:
        def get_params(self, deep=True):
            params = inspect.signature(type(self).__init__).parameters
            return {
                p: getattr(self, p)
                for p in params
                if p not in ("self", "args", "kwargs")
            }

        def set_params(self, **kwargs):
            for key, value in kwargs.items():
                if key not in self.get_params():
                    raise ValueError(f"Unknown parameter {key}")
                setattr(self, key, value)
            return self

    class ClassifierMixin:
        def score(self, X, y):
            return float(np.mean(self.predict(X) == np.asarray(y)))

    class RegressorMixin:
        def score(self, X, y):
            y = np.asarray(y, dtype=float)
            err = np.sum((y - self.predict(X)) ** 2)
            den = np.sum((y - y.mean()) ** 2)
            return float(1 - err / den if den else err == 0)

    class TransformerMixin:
        def fit_transform(self, X, y=None, **params):
            return self.fit(X, y, **params).transform(X)

    class ClusterMixin:
        def fit_predict(self, X, y=None):
            return self.fit(X, y).labels_


def positive(x):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or not 0 < x < 2**31:
        raise ValueError("Expected a positive integer")
    return int(x)


def target(y, n, regression=False):
    a = np.asarray(y, dtype=np.float64 if regression else None)
    if a.shape != (n,) or a.dtype.kind == "c":
        raise ValueError("Expected one scalar target per sample")
    if a.dtype.kind in "fiub" and not np.isfinite(a).all():
        raise ValueError("Expected finite targets")
    if a.dtype.kind == "O" and not all(isinstance(v, str) for v in a):
        raise ValueError("Object labels must be strings")
    return a


class Model(BaseEstimator):
    def __init__(self, *, backend="auto"):
        self.backend = backend

    def _input(self, X, fit=False, check=True):
        if self.backend not in ("auto", "cpu", "metal"):
            raise ValueError("backend must be 'auto', 'cpu' or 'metal'")
        cols = getattr(X, "columns", None)
        raw = np.asarray(X)
        if raw.ndim != 2 or not raw.size or raw.dtype.kind not in "fiub":
            raise ValueError(
                "Expected nonempty numeric features with shape (samples, features)"
            )
        if raw.dtype == np.float32 and raw.flags.c_contiguous and raw.flags.aligned:
            x = raw
        else:
            x = np.require(raw, dtype=np.float32, requirements=["C", "A"])
        if check:
            _native.check(x)
        if fit:
            self.n_features_in_ = x.shape[1]
            self.__dict__.pop("feature_names_in_", None)
            if cols is not None:
                self.feature_names_in_ = np.array(cols, copy=True)
        elif not hasattr(self, "n_features_in_"):
            raise ValueError("Call fit before inference")
        elif x.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected number of features")
        elif (
            cols is not None
            and hasattr(self, "feature_names_in_")
            and not np.array_equal(cols, self.feature_names_in_)
        ):
            raise ValueError("Feature names and order must match training")
        return x

    def _encode(self, y, n):
        labels = target(y, n)
        if labels.dtype.kind in "ibu" and labels.min() == 0 and labels.max() == 1:
            self.classes_ = np.array([0, 1], dtype=labels.dtype)
            return np.ascontiguousarray(labels, dtype=np.uint32)
        self.classes_, ids = np.unique(labels, return_inverse=True)
        return ids.astype(np.uint32)


def decode_labels(classes, ids):
    """Avoid a gather and platform-sized indices for binary indicator labels."""
    if (
        len(classes) == 2
        and classes.dtype.kind in "biu"
        and classes[0] == 0
        and classes[1] == 1
    ):
        return ids.astype(classes.dtype, copy=False)
    return classes[ids]


def probabilities(scores):
    z = np.exp(scores - scores.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)
