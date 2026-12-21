import numpy as np

from . import _native
from ._base import ClassifierMixin, Model, probabilities
from .backend import dispatch


class GaussianNB(ClassifierMixin, Model):
    def __init__(self, *, var_smoothing=1e-9, backend="auto"):
        self.backend = backend
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        x = self._input(X, fit=True)
        if not np.isfinite(self.var_smoothing) or self.var_smoothing <= 0:
            raise ValueError("var_smoothing must be positive")
        ids = self._encode(y, len(x))
        mean, ss, count = dispatch(
            self, True, "grouped", x.size, _native.grouped, x, ids, len(self.classes_)
        )
        self.class_count_, self.class_prior_, self.theta_ = count, count / len(x), mean
        center = self.class_prior_ @ mean
        variance = (ss + count[:, None] * (mean - center) ** 2).sum(axis=0) / len(x)
        self.epsilon_ = self.var_smoothing * (variance.max() or 1)
        self.var_ = ss / count[:, None] + self.epsilon_
        self._log = np.log(self.class_prior_) - 0.5 * np.log(self.var_).sum(axis=1)
        self._p = np.concatenate(
            [self._log, mean.ravel(), 0.5 / self.var_.ravel()]
        ).astype(np.float32)
        return self

    def predict(self, X):
        x = self._input(X)
        return self.classes_[
            dispatch(
                self,
                False,
                "bayes",
                x.size * len(self.classes_),
                _native.bayes,
                x,
                self._p,
                len(self.classes_),
            )
        ]

    def predict_proba(self, X):
        x = self._input(X)

        def cpu(x, mean, precision, prior):
            return np.column_stack(
                [
                    a - ((x - u) ** 2 * v).sum(axis=1)
                    for a, u, v in zip(prior, mean, precision)
                ]
            )

        return probabilities(
            dispatch(
                self,
                False,
                "gaussian",
                x.size * len(self.classes_),
                cpu,
                x,
                self.theta_,
                0.5 / self.var_,
                self._log,
            )
        )
