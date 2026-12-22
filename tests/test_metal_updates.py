import unittest
from unittest.mock import patch

import numpy as np
import pyrust_ml as pm
from pyrust_ml import _native, _metal


class TestCertificate(unittest.TestCase):
    def test_invalid_or_uncertain(self):
        centers = np.array([[0], [1]], np.float32)
        labels = np.array([0, 1], np.uint32)
        for x, c in [
            (np.array([[0.5], [0.5]], np.float32), centers),
            (centers, centers * 0),
            (centers * 1e-23, centers * 1e-23),
        ]:
            self.assertIsNone(_native.stable_distances(x, c, labels))
        self.assertIsNone(_native.stable_distances(centers, centers, labels + 1))
        with self.assertRaises(ValueError):
            _native.stable_distances(centers, centers, labels[:1])


@unittest.skipUnless(pm.metal_available(), "Metal device required")
class TestMetalUpdates(unittest.TestCase):
    def test_kmeans(self):
        rng = np.random.default_rng(8)
        for d in [7, 8, 16, 33, 256]:
            init = np.zeros((4, d), np.float32)
            init[:, 0] = np.arange(4) * 50
            x = (
                init[np.arange(1025) % 4]
                + rng.standard_normal((1025, d), dtype=np.float32) * 0.01
            )
            for limit, tol in [(10, 0), (1, 0), (4, 100)]:
                self.compare(x, init, limit, tol, True)
            self.compare(x, np.zeros_like(init), 6, 0)
            data = rng.standard_normal((400, d), dtype=np.float32)
            self.compare(data, data[:4], 6, 0)

    def compare(self, x, init, limit, tol, once=False):
        def train():
            return pm.KMeans(
                len(init), init=init, max_iter=limit, tol=tol, backend="metal"
            ).fit(x)

        with patch.object(_native, "stable_distances", return_value=None):
            expected = train()
        with patch.object(_metal, "assign", wraps=_metal.assign) as calls:
            model = train()
            if once:
                self.assertEqual(calls.call_count, 1)
        self.assertEqual(model.fit_backend_, "metal")
        self.assertEqual(model.n_iter_, expected.n_iter_)
        self.assertEqual(model.inertia_, expected.inertia_)
        np.testing.assert_array_equal(model.cluster_centers_, expected.cluster_centers_)
        np.testing.assert_array_equal(model.labels_, expected.labels_)

    def test_centers(self):
        rng = np.random.default_rng(314)
        for n, d, k in [
            (2, 3, 2),
            (33, 7, 2),
            (1024, 8, 2),
            (8193, 16, 2),
            (103, 5, 3),
        ]:
            x = rng.standard_normal((n, d), dtype=np.float32)
            y = np.arange(n) % k
            if k == 2:
                y[2:] = 1
            a = pm.NearestCentroid(backend="cpu").fit(x, y)
            b = pm.NearestCentroid(backend="metal").fit(x, y)
            np.testing.assert_allclose(b.centroids_, a.centroids_, rtol=1e-6, atol=1e-7)
            np.testing.assert_array_equal(b.predict(x), a.predict(x))
            x[-1, -1] = np.inf
            with self.assertRaises(ValueError):
                b.fit(x, y)

    def test_labels_and_projection(self):
        for d in (8, 12, 16):
            x = np.random.default_rng(d).standard_normal((263, d), dtype=np.float32)
            a = pm.PCA(2, backend="metal").fit(x)
            actual = a.transform(x)
            np.testing.assert_allclose(
                actual, a.set_params(backend="cpu").transform(x), atol=2e-6
            )
            for cls in (pm.LogisticRegression, pm.LinearSVC, pm.GaussianNB):
                for y in [
                    (x[:, 0] > 0).astype(t)
                    for t in (bool, np.uint8, np.int32, np.uint32, np.int64)
                ] + [np.where(x[:, 0] > 0, "a", "b"), np.where(x[:, 0] > 0, -1, 2)]:
                    model = cls(backend="metal").fit(x, y)
                    pred = model.predict(x)
                    self.assertEqual(pred.dtype, y.dtype)
                    np.testing.assert_array_equal(
                        pred, model.set_params(backend="cpu").predict(x)
                    )

    def test_transform_validation(self):
        data = np.ones((4096, 8), dtype=np.float32)
        scaler = pm.StandardScaler(backend="metal").fit(data)
        with patch.object(
            _native, "finite_result", wraps=_native.finite_result
        ) as scan:
            np.testing.assert_array_equal(scaler.transform(data), 0.0)
            self.assertFalse(scan.called)
            scaler.scale_.fill(1e-25)
            with self.assertRaises(_metal.MetalError):
                scaler.transform(data * 1e16)
            self.assertTrue(scan.called)
        data[-1, 0] = np.nan
        with self.assertRaises(ValueError):
            scaler.transform(data)

    def test_newton(self):
        for d in (8, 16):
            x = np.random.default_rng(d).standard_normal((5000, d), dtype=np.float32)
            y = x[:, 0] > x[:, 1]
            for cls in (pm.LinearSVC, pm.LogisticRegression):
                cpu = cls(backend="cpu").fit(x, y)
                gpu = cls(backend="metal").fit(x, y)
                np.testing.assert_array_equal(cpu.predict(x), gpu.predict(x))
                np.testing.assert_allclose(cpu.coef_, gpu.coef_, atol=1e-6, rtol=1e-6)

    def test_paired_covariance_rows(self):
        rng = np.random.default_rng(240)
        for d in (8, 12, 16, 28, 64):
            x = rng.standard_normal((8213, d), dtype=np.float32)
            stats = _metal.stats(x, True)
            ref = x.astype(np.float64)
            ref -= ref.mean(axis=0)
            actual = _native.symmetric_lower(stats[d:].reshape(d, d))
            np.testing.assert_allclose(actual, ref.T @ ref, atol=1e-8, rtol=1e-10)
            x[-1, -1] = np.nan
            with self.assertRaises(ValueError):
                _metal.stats(x, True)

    def test_uniform_center_panel(self):
        rng = np.random.default_rng(241)
        for d in (8, 16):
            x = rng.standard_normal((513, d), dtype=np.float32)
            centers = x[:8].copy()
            centers[6] = centers[1]
            for k in (8, 7):
                labels = _metal.nearest_labels(x, centers[:k])
                np.testing.assert_array_equal(labels, _metal.assign(x, centers[:k])[0])
                self.assertEqual(labels[1], 1)


class TestSolverHelpers(unittest.TestCase):
    def test_lower(self):
        a = np.array([[2, np.nan], [4, 6]], dtype=float)
        np.testing.assert_array_equal(_native.symmetric_lower(a), [[2, 4], [4, 6]])
        with self.assertRaises(ValueError):
            _native.symmetric_lower(np.ones((2, 3)))

    def test_stopping(self):
        self.assertTrue(_native.within_tolerance(np.array([-0.5, 0.5]), 0.5))
        for value in [0.501, -0.501, np.inf, np.nan]:
            self.assertFalse(_native.within_tolerance(np.array([0.0, value]), 0.5))

    def test_split_products(self):
        rng = np.random.default_rng(242)
        for cols in (1, 3, 4, 5, 16, 255, 256):
            for n in (0, 1, 129):
                a = rng.standard_normal((n, cols, 2), dtype=np.float32)
                a[:, :, 1] *= 1e-7
                expected = np.zeros(cols)
                for block in a.astype(float):
                    expected += block[:, 0] + block[:, 1]
                np.testing.assert_array_equal(_native.reduce_pairs(a), expected)
