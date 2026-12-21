import unittest

import numpy as np

import pyrust_array as pa
import pyrust_ml as pm
from pyrust_ml import _native


class StandalonePlans(unittest.TestCase):
    def test_snapshot(self):
        x = pa.randn((120, 5), seed=321).numpy()
        y = (x[:, 0] > 0).astype(int)
        for model in (
            pm.GaussianNB(),
            pm.DecisionTreeClassifier(),
            pm.DecisionTreeRegressor(),
            pm.RandomForestClassifier(n_estimators=3),
            pm.RandomForestRegressor(n_estimators=3),
            pm.GradientBoostingClassifier(n_estimators=3),
            pm.GradientBoostingRegressor(n_estimators=3),
            pm.KNeighborsClassifier(),
            pm.KNeighborsRegressor(),
            pm.KMeans(2),
            pm.NearestCentroid(),
            pm.StandardScaler(),
            pm.PCA(3),
        ):
            with self.subTest(model=type(model).__name__):
                model.fit(x, y)
                fn = model.transform if hasattr(model, "transform") else model.predict
                expected = fn(x)
                plan = pa.compile(model, device="cpu")
                model.fit(-x, 1 - y)
                np.testing.assert_allclose(plan.submit(x).result(), expected)
                np.testing.assert_allclose(
                    np.concatenate(plan.batch([x[:90], x[90:]])), expected
                )
                with self.assertRaises(ValueError):
                    plan(x[:, :-1]).numpy()

    def test_validation_tail(self):
        for d in (7, 8, 15, 16, 17, 19, 32, 35):
            for i in range(d):
                data = np.zeros((1, d), np.float32)
                data[0, i] = np.nan if i % 2 else np.inf
                with self.assertRaises(ValueError):
                    _native.check(data)


@unittest.skipUnless(pm.metal_available(), "Metal device required")
class Resident(unittest.TestCase):
    def test_binding(self):
        data = pa.randn((512, 8), seed=20).numpy()
        x = pa.asarray(data, device="metal")
        for model in (
            pm.StandardScaler(),
            pm.PCA(3),
            pm.GaussianNB(),
            pm.DecisionTreeClassifier(),
        ):
            model.fit(data, data[:, 0] > 0)
            plan = pa.compile(model, device="metal")
            for v, bound in [(x, x.nbytes), (data, 0), (x[1:], 0), (x[::-1], 0)]:
                _native.metal_profile(True)
                a = plan(v).numpy()
                self.assertEqual(_native.metal_profile(False, True)[-1], bound)
                self.assertEqual(plan.last_backend, "metal")
                np.testing.assert_allclose(
                    a, plan(np.asarray(v).copy()).numpy(), atol=1e-6
                )
        x[0, 0] = np.nan
        with self.assertRaises(ValueError):
            plan(x).numpy()

    def test_cross(self):
        for d in (8, 16, 20, 64):
            x = pa.randn(8205, d, seed=d).numpy()
            for offset in (0, 1000):
                a = pm.PCA(2, backend="cpu").fit(x + offset)
                b = pm.PCA(2, backend="metal").fit(
                    pa.asarray(x + offset, device="metal")
                )
                np.testing.assert_allclose(a.mean_, b.mean_, atol=1e-9)
                np.testing.assert_allclose(
                    a.explained_variance_, b.explained_variance_, rtol=1e-6
                )
                np.testing.assert_allclose(a.components_, b.components_, atol=2e-6)

    def test_binary(self):
        for d in (7, 8, 16):
            x = pa.randn(513, d, seed=d).numpy()
            for cls in (pm.LogisticRegression, pm.LinearSVC):
                m = cls(backend="metal").fit(x, np.where(x[:, 0] > 0, "a", "b"))
                for bias in (m.intercept_[0], 0):
                    m.intercept_[0] = bias
                    z = m.decision_function(x)
                    np.testing.assert_array_equal(
                        m.predict(x), m.classes_[(z > 0).astype(int)]
                    )
                m.coef_.fill(0)
                np.testing.assert_array_equal(
                    m.predict(x), np.full(len(x), m.classes_[0])
                )
                x[1, 0] = np.nan
                with self.assertRaises(ValueError):
                    m.predict(x)
                x[1, 0] = 0

    def test_knn_training_buffer(self):
        data = pa.randn(16387, 8, seed=123).numpy()
        y = np.arange(len(data), dtype=float)
        knn = pm.KNeighborsRegressor(backend="metal").fit(data, y)
        _native.metal_profile(True)
        result = knn.predict(data[:16])
        self.assertEqual(_native.metal_profile(False, True)[-1], data.nbytes)
        np.testing.assert_allclose(
            result,
            pm.KNeighborsRegressor(backend="cpu").fit(data, y).predict(data[:16]),
        )
