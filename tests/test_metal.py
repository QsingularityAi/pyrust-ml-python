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
