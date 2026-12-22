import numpy as np

from . import _native
from ._base import (
    ClassifierMixin,
    decode_labels,
    Model,
    RegressorMixin,
    positive,
    probabilities,
    target,
)
from .backend import dispatch


class LinearRegression(RegressorMixin, Model):
    def fit(self, X, y):
        x = self._input(X, fit=True, check=False)
        n, d = x.shape
        y = np.ascontiguousarray(target(y, n, True))
        base = y.mean()
        if n > d and d <= 1024:
            stats = dispatch(self, True, "stats", x.size * d, _native.stats, x, True)
            mean = stats[:d]
            gram = _native.symmetric_lower(stats[d:].reshape(d, d))
            try:
                factor = np.linalg.cholesky(gram)
                if np.any(factor.diagonal() ** 2 <= 1e-6 * gram.diagonal()):
                    raise np.linalg.LinAlgError()
                rhs = _native.response(x, y, mean, base)
                self.coef_ = np.linalg.solve(factor.T, np.linalg.solve(factor, rhs))
                self.intercept_ = base - mean @ self.coef_
                return self
            except np.linalg.LinAlgError:
                pass
        _native.check(x)
        x = dispatch(self, True, "store", x.size, lambda a: a, x)
        mean = x.mean(axis=0, dtype=float)
        self.coef_ = np.linalg.lstsq(x - mean, y - base, rcond=None)[0]
        self.intercept_ = base - mean @ self.coef_
        return self

    def predict(self, X):
        if getattr(type(X), "_pyrust_array", False):
            return X._stage(self, "predict")
        x = self._input(X, check=False)
        return dispatch(
            self,
            False,
            "linear",
            x.size,
            _native.linear,
            x,
            self.coef_,
            self.intercept_,
        )


class _LinearClassifier(ClassifierMixin, Model):
    _hinge = False

    def __init__(self, C=1.0, *, max_iter=100, tol=1e-4, backend="auto"):
        self.backend = backend
        self.C = C
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y):
        x = self._input(X, fit=True)
        ids = self._encode(y, len(x))
        if len(self.classes_) < 2 or x.shape[1] > 1024:
            raise ValueError("Expected two or more classes and at most 1024 features")
        if not (0 < self.C < np.inf and 0 < self.tol < np.inf):
            raise ValueError("C and tol must be positive and finite")
        q = x.shape[1] + 1
        buf = np.empty((12, q * q + q + 1))
        penalty = np.full(q, 1.0 / self.C)
        if not self._hinge:
            penalty[-1] = 0

        def solve(c):
            w = np.zeros(q)
            signs = np.where(ids == c, 1.0, -1.0)

            trial = []

            def cpu_loss(x, y, w, buf, hinge, derivatives, trial):
                return _native.loss(x, y, w, buf, hinge, derivatives)

            def evaluate(w, derivatives):
                obj = dispatch(
                    self,
                    True,
                    "loss",
                    x.size,
                    cpu_loss,
                    x,
                    signs,
                    w,
                    buf,
                    self._hinge,
                    derivatives,
                    trial,
                )
                return obj + 0.5 * np.dot(w * penalty, w)

            for iteration in range(positive(self.max_iter)):
                loss = evaluate(w, True)
                grad = buf[0, :q] + penalty * w
                if _native.within_tolerance(grad, self.tol):
                    break
                h = _native.newton_matrix(buf[0, q:-1], penalty)
                step = np.linalg.solve(h, grad)
                rate = 1.0
                slope = np.dot(grad, step)
                delta = step
                candidate = w - delta
                while rate > 1e-9 and evaluate(
                    candidate, False
                ) > loss - 1e-4 * rate * slope:
                    rate *= 0.5
                    delta = rate * step
                    candidate = w - delta
                w = candidate
                if _native.within_tolerance(delta, self.tol):
                    break
            return w, iteration + 1

        models = [
            solve(c)
            for c in ([1] if len(self.classes_) == 2 else range(len(self.classes_)))
        ]
        w = np.stack([r[0] for r in models])
        self.coef_, self.intercept_ = w[:, :-1], w[:, -1]
        self.n_iter_ = np.array([r[1] for r in models])
        return self

    def decision_function(self, X):
        if getattr(type(X), "_pyrust_array", False):
            return X._stage(self, "decision_function")
        x = self._input(X, check=len(self.classes_) != 2)
        if len(self.classes_) == 2:
            return dispatch(
                self,
                False,
                "linear",
                x.size,
                _native.linear,
                x,
                self.coef_[0],
                self.intercept_[0],
            )
        return dispatch(
            self,
            False,
            "linear",
            x.size * len(self.classes_),
            lambda x, w, b: x @ w.T + b,
            x,
            self.coef_,
            self.intercept_,
        )

    def predict(self, X):
        if getattr(type(X), "_pyrust_array", False):
            return X._stage(self, "predict")
        if len(self.classes_) == 2 and self.backend == "metal":
            x = self._input(X, check=False)
            ids = dispatch(
                self,
                False,
                "binary_label",
                x.size,
                lambda a, w, b: (_native.linear(a, w, b) > 0).astype(int),
                x,
                self.coef_[0],
                self.intercept_[0],
            )
            return decode_labels(self.classes_, ids)
        z = self.decision_function(X)
        return self.classes_[(z > 0).astype(int) if z.ndim == 1 else z.argmax(axis=1)]


class LogisticRegression(_LinearClassifier):
    def predict_proba(self, X):
        if getattr(type(X), "_pyrust_array", False):
            return X._stage(self, "predict_proba")
        z = self.decision_function(X)
        if z.ndim == 1:
            return probabilities(np.column_stack((np.zeros_like(z), z)))
        p = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
        return p / p.sum(axis=1, keepdims=True)
