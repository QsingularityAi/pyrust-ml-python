import numpy as np

from . import _native
from ._base import ClusterMixin, Model, positive
from .backend import dispatch


class KMeans(ClusterMixin, Model):
    def __init__(
        self,
        n_clusters=8,
        *,
        init="k-means++",
        max_iter=300,
        tol=1e-4,
        random_state=None,
        backend="auto",
    ):
        self.n_clusters = n_clusters
        self.backend = backend
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y=None):
        x = self._input(X, fit=True)
        k = positive(self.n_clusters)
        if k > len(x) or not np.isfinite(self.tol) or self.tol < 0:
            raise ValueError("Invalid cluster count or tolerance")
        workspace = (
            _native.FitBuffer()
            if self.backend != "cpu" and x.nbytes >= 262144
            else None
        )
        if isinstance(self.init, str):
            if self.init != "k-means++":
                raise ValueError("Use k-means++ or provide initial centers")
            rng = np.random.default_rng(self.random_state)
            c = np.empty((k, x.shape[1]), np.float32)
            c[0] = x[rng.integers(len(x))]
            best = np.full(len(x), np.inf)
            for j in range(1, k):
                _, dist = dispatch(
                    self,
                    True,
                    "assign",
                    x.size,
                    _native.assign,
                    x,
                    c[j - 1 : j],
                    workspace,
                )
                np.minimum(best, dist, out=best)
                total = best.sum()
                c[j] = x[rng.choice(len(x), p=best / total) if total else j]
        else:
            c = self._input(self.init).copy()
            if len(c) != k:
                raise ValueError("Expected n_clusters initial centers")
        iterations = positive(self.max_iter)
        for i in range(iterations):
            ids, dist = dispatch(
                self, True, "assign", x.size * k, _native.assign, x, c, workspace
            )
            new, count = _native.centers(x, ids, k)
            empty = np.flatnonzero(count == 0)
            if len(empty):
                new[empty] = x[np.argsort(-dist)[: len(empty)]]
            change = np.linalg.norm(new.astype(float) - c)
            c = new
            if change and not len(empty) and self.fit_backend_ == "metal":
                # The GPU assigned every point. If those assignments are
                # provably stable, recomputing means yields the same centers.
                verified = _native.stable_distances(x, c, ids)
                if verified is not None:
                    dist = verified
                    if change > self.tol and i + 1 < iterations:
                        i += 1
                    change = 0
                    break
            if change <= self.tol:
                break
        self.cluster_centers_ = c
        if change == 0:
            # Distances and labels already correspond to the final centers.
            self.labels_ = ids
        else:
            self.labels_, dist = dispatch(
                self, True, "assign", x.size * k, _native.assign, x, c, workspace
            )
        self.inertia_ = float(dist.sum(dtype=float))
        self.n_iter_ = i + 1
        return self

    def predict(self, X):
        x = self._input(X, check=False)
        return dispatch(
            self,
            False,
            "nearest_labels",
            x.size * len(self.cluster_centers_),
            _native.nearest_labels,
            x,
            self.cluster_centers_,
        )


class DBSCAN(ClusterMixin, Model):
    def __init__(self, eps=0.5, *, min_samples=5, backend="auto"):
        self.backend = backend
        self.eps = eps
        self.min_samples = min_samples

    def fit(self, X, y=None):
        x = self._input(X, fit=True)
        if not np.isfinite(self.eps) or not 0 < self.eps <= 1e19:
            raise ValueError("Expected a finite positive radius <= 1e19")
        self.labels_, self.core_sample_indices_ = dispatch(
            self,
            True,
            "density",
            x.size * len(x),
            _native.density,
            x,
            self.eps,
            positive(self.min_samples),
        )
        self.components_ = x[self.core_sample_indices_]
        return self


class AgglomerativeClustering(ClusterMixin, Model):
    def __init__(self, n_clusters=2, *, linkage="single", backend="auto"):
        self.backend = backend
        self.n_clusters = n_clusters
        self.linkage = linkage

    def fit(self, X, y=None):
        x = self._input(X, fit=True)
        n = len(x)
        if positive(self.n_clusters) > n or self.linkage != "single":
            raise ValueError("Use single linkage and at most one cluster per sample")
        edges, dist = dispatch(self, True, "spanning", x.size * n, _native.spanning, x)
        ordered = edges[np.argsort(dist, kind="stable")]
        self.children_, self.labels_ = _native.merge(ordered, self.n_clusters)
        return self
