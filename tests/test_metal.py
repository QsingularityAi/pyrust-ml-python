import unittest
from unittest.mock import patch

import numpy as np

import pyrust_ml as pm
from pyrust_ml import _metal


class TestPolicy(unittest.TestCase):
    def test_fallback(self):
        x = np.arange(1024, dtype=np.float32).reshape(512, 2)
        m = pm.DBSCAN()
        with (
            patch.object(
                _metal, "density", side_effect=_metal.MetalError("unavailable")
            ),
            patch.dict("pyrust_ml.backend._THRESHOLDS", density=1),
        ):
            self.assertEqual(m.fit(x).fit_backend_, "cpu")
            with self.assertRaises(_metal.MetalError):
                m.set_params(backend="metal").fit(x)
        with self.assertRaises(ValueError):
            pm.PCA(backend="invalid").fit(x)


@unittest.skipUnless(pm.metal_available(), "Metal device required")
class TestMetal(unittest.TestCase):
    def test_parity(self):
        rng = np.random.default_rng(313)
        x = rng.standard_normal((517, 7), dtype=np.float32)
        q = rng.standard_normal((193, 7), dtype=np.float32)
        for name in pm.__all__:
            with self.subTest(name=name):
                cls = getattr(pm, name)
                args = cls().get_params()
                if "random_state" in args:
                    args["random_state"] = 19
                if "n_estimators" in args:
                    args["n_estimators"] = 4
                y = x[:, 0] - 0.25 * x[:, 1]
                if not name.endswith("Regressor") and name != "LinearRegression":
                    y = y > 0
                a, b = [
                    cls(**dict(args, backend=backend)).fit(x, y)
                    for backend in ("cpu", "metal")
                ]
                self.assertEqual(b.fit_backend_, "metal")
                for key in (
                    "labels_",
                    "children_",
                    "core_sample_indices_",
                    "cluster_centers_",
                ):
                    if hasattr(a, key):
                        np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
                for op in (
                    "predict",
                    "predict_proba",
                    "transform",
                    "decision_function",
                ):
                    if not hasattr(a, op):
                        continue
                    expected = getattr(a, op)(q)
                    actual = getattr(b, op)(q)
                    self.assertEqual(b.predict_backend_, "metal")
                    if expected.dtype.kind == "f":
                        np.testing.assert_allclose(
                            actual, expected, rtol=1e-6, atol=2e-6
                        )
                    else:
                        np.testing.assert_array_equal(actual, expected)

    def test_selector_and_multiclass(self):
        rng = np.random.default_rng(193)
        x = rng.standard_normal((2048, 16), dtype=np.float32)
        y = np.arange(len(x)) % 3
        q = x[:640].copy()
        for cls in (
            pm.KNeighborsClassifier,
            pm.LogisticRegression,
            pm.GaussianNB,
            pm.LinearSVC,
        ):
            a = cls(backend="cpu").fit(x, y)
            b = cls(backend="metal").fit(x, y)
            np.testing.assert_array_equal(a.predict(q), b.predict(q))
        model = pm.KNeighborsClassifier().fit(x, y)
        self.assertEqual(model.fit_backend_, "cpu")
        model.predict(q)
        self.assertEqual(model.predict_backend_, "metal")
        model.predict(q[:1])
        self.assertEqual(model.predict_backend_, "cpu")
        for k in (1, 16, 17, 129):
            a = pm.KNeighborsRegressor(k, backend="cpu").fit(x, y)
            b = pm.KNeighborsRegressor(k, backend="metal").fit(x, y)
            np.testing.assert_array_equal(a.predict(q[:11]), b.predict(q[:11]))
        for cls in (pm.StandardScaler, pm.PCA, pm.LinearRegression):
            m = cls(backend="metal").fit(x, y)
            bad = x.copy()
            bad[-1, -1] = np.nan
            with self.assertRaises(ValueError):
                (m.transform if hasattr(m, "transform") else m.predict)(bad)

    def test_ties(self):
        x = np.array([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]] * 11, dtype=np.float32)
        for backend in ("cpu", "metal"):
            m = pm.KNeighborsRegressor(3, backend=backend).fit(x, np.arange(len(x)))
            self.assertEqual(m.predict([[0, 0]])[0], 5.0)
            m = pm.DBSCAN(eps=1.0, backend=backend).fit(x)
            np.testing.assert_array_equal(m.labels_, 0)
            m = pm.StandardScaler(backend=backend).fit(x + 1000000)
            self.assertTrue(np.isfinite(m.transform(x + 1000000)).all())

    def test_parallel_dispatch_and_mutation(self):
        from concurrent.futures import ThreadPoolExecutor

        def exercise(seed):
            rng = np.random.default_rng(seed)
            d = (7, 8, 16, 19)[seed % 4]
            x = rng.standard_normal((513 + seed, d), dtype=np.float32)
            a = pm.StandardScaler(backend="cpu").fit(x)
            b = pm.StandardScaler(backend="metal").fit(x)
            prior = b.transform(x)
            expected = a.transform(x)
            for _ in range(5):
                x += np.float32(0.125)
                result = b.transform(x)
                np.testing.assert_allclose(result, a.transform(x), rtol=1e-6, atol=2e-6)
                self.assertFalse(np.shares_memory(result, prior))
            np.testing.assert_allclose(prior, expected, rtol=1e-6, atol=2e-6)

        with ThreadPoolExecutor(max_workers=6) as workers:
            list(workers.map(exercise, range(12)))

    def test_gaussian_blocks_and_ties(self):
        rng = np.random.default_rng(149)
        x = rng.normal(10000, 0.1, (4099, 8)).astype(np.float32)
        y = np.arange(len(x)) % 3
        y[:512] = 0
        cpu = pm.GaussianNB(backend="cpu").fit(x, y)
        gpu = pm.GaussianNB(backend="metal").fit(x, y)
        np.testing.assert_allclose(cpu.theta_, gpu.theta_, rtol=1e-12)
        np.testing.assert_allclose(cpu.var_, gpu.var_, rtol=1e-8)
        np.testing.assert_array_equal(cpu.predict(x), gpu.predict(x))
        tied = np.array([[-1.0], [1.0], [-1.0], [1.0]], dtype=np.float32)
        gpu.fit(tied, [0, 0, 1, 1])
        np.testing.assert_array_equal(gpu.predict(tied), np.zeros(4))

    def test_newton_paths_and_layout(self):
        rng = np.random.default_rng(19)
        for n, d in ((1025, 8), (5000, 16)):
            x = rng.standard_normal((n, d), dtype=np.float32)
            y = (x[:, 0] + 0.1 * rng.standard_normal(n) > 0).astype(int)
            q = x[::3].copy()
            q.setflags(write=False)
            np.testing.assert_array_equal(_metal.store(q), q)
            for cls in (pm.LinearSVC, pm.LogisticRegression):
                a = cls(backend="cpu").fit(x, y)
                b = cls(backend="metal").fit(x, y)
                np.testing.assert_allclose(a.coef_, b.coef_, rtol=1e-6, atol=1e-8)
                np.testing.assert_array_equal(a.predict(q), b.predict(q))
            a = pm.PCA(4, backend="cpu").fit(x)
            b = pm.PCA(4, backend="metal").fit(x)
            np.testing.assert_allclose(
                a.explained_variance_, b.explained_variance_, rtol=1e-7
            )
            np.testing.assert_allclose(
                a.transform(q), b.transform(q), atol=2e-6, rtol=1e-6
            )

    def test_refit_refreshes_resident_matrix(self):
        rng = np.random.default_rng(511)
        x = rng.standard_normal((8192, 8), dtype=np.float32)
        y = (x[:, 0] > 0).astype(int)
        for cls, options in (
            (pm.KMeans, {"n_clusters": 3, "max_iter": 4, "random_state": 4}),
            (pm.LogisticRegression, {"max_iter": 4}),
        ):
            model = cls(**options, backend="metal").fit(x, y)
            x[:, 0] *= -1
            model.fit(x, y)
            fresh = cls(**options, backend="cpu").fit(x, y)
            np.testing.assert_array_equal(model.predict(x), fresh.predict(x))
            if cls is pm.KMeans:
                np.testing.assert_array_equal(
                    model.cluster_centers_, fresh.cluster_centers_
                )
            else:
                np.testing.assert_allclose(
                    model.coef_, fresh.coef_, rtol=1e-6, atol=1e-8
                )

    def test_shared_output_views_and_refit(self):
        # Keep only a writable slice alive while recycling equal-size buffers.
        rng = np.random.default_rng(317)
        x = rng.standard_normal((2048, 16), dtype="f")
        scaler = pm.StandardScaler(backend="metal").fit(x)
        kept = scaler.transform(x)[::2, 1::2]
        kept[0, 0] = 17
        saved = kept.copy()
        for i in range(10):
            other = scaler.transform(x + i)
            self.assertFalse(np.shares_memory(other, kept))
            other[:] = -1
        np.testing.assert_array_equal(kept, saved)
        model = pm.KNeighborsRegressor(1, backend="metal").fit(x, np.arange(len(x)))
        import pickle

        restored = pickle.loads(pickle.dumps(model))
        q = x[:8].copy()
        x.fill(0)
        for fitted in (model, restored):
            np.testing.assert_array_equal(fitted.predict(q), np.arange(8))

    def test_parallel_shared_outputs(self):
        from concurrent.futures import ThreadPoolExecutor

        rng = np.random.default_rng(513)
        x = rng.standard_normal((4097, 16), dtype="f")
        cpu = pm.StandardScaler(backend="cpu").fit(x)
        gpu = pm.StandardScaler(backend="metal").fit(x)
        with ThreadPoolExecutor(max_workers=6) as workers:
            results = list(workers.map(lambda i: gpu.transform(x + i), range(12)))
        for i, result in enumerate(results):
            np.testing.assert_allclose(
                result, cpu.transform(x + i), atol=2e-6, rtol=1e-6
            )

    def test_covariance_and_validation_overlap(self):
        rng = np.random.default_rng(319)
        for n, d, offset in (
            (256, 4, 0.0),
            (1025, 8, 1e6),
            (4099, 16, 0.0),
            (2049, 12, 1e4),
        ):
            x = rng.standard_normal((n, d), dtype="f")
            x[:, 0] *= 4
            x[:, 1] *= 2
            x += np.float32(offset)
            a = pm.PCA(2, backend="cpu").fit(x)
            b = pm.PCA(2, backend="metal").fit(x)
            np.testing.assert_allclose(
                b.explained_variance_, a.explained_variance_, rtol=1e-8
            )
            np.testing.assert_allclose(
                b.transform(x), a.transform(x), rtol=1e-6, atol=2e-6
            )
            x[-1, -1] = np.inf
            with self.assertRaises(ValueError):
                b.fit(x)
            with self.assertRaises(ValueError):
                pm.KNeighborsRegressor(backend="metal").fit(x, np.arange(n))
        for backend in ("cpu", "metal", "auto"):
            model = pm.DecisionTreeClassifier(backend=backend).fit([[0], [1]], [0, 1])
            with self.assertRaises(ValueError):
                model.predict([[np.nan]])

    def test_label_only_and_scaler(self):
        rng = np.random.default_rng(721)
        for n, d, offset in ((1024, 8, 0.0), (8193, 16, 1e6)):
            x = rng.standard_normal((n, d), dtype="f") + np.float32(offset)
            x[:, 0] = offset
            a = pm.StandardScaler(backend="cpu").fit(x)
            b = pm.StandardScaler(backend="metal").fit(x)
            np.testing.assert_allclose(b.var_, a.var_, atol=1e-10, rtol=1e-9)
            model = pm.KMeans(4, init=x[:4], max_iter=2, backend="metal").fit(x)
            np.testing.assert_array_equal(model.predict(x), model.labels_)
            x[-1, -1] = np.nan
            with self.assertRaises(ValueError):
                model.predict(x)
            with self.assertRaises(ValueError):
                b.fit(x)
