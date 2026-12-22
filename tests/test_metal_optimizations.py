import unittest

import numpy as np

import pyrust_ml as pm
from pyrust_ml import _native, _metal


class NativeReductions(unittest.TestCase):
    def test_join(self):
        rng = np.random.default_rng(4)
        for n in (1, 3, 4, 7, 8, 1025):
            data = rng.standard_normal((n, 2), dtype=np.float32)
            data[:, 1] *= 1e-8
            expected = data.astype(float).sum(axis=1)
            np.testing.assert_array_equal(_native.join_scores(data), expected)
            for i in {0, n - 1}:
                for v in [np.inf, np.nan]:
                    invalid = data.copy()
                    invalid[i, 1] = v
                    self.assertIsNone(_native.join_scores(invalid))

    def test_bad_leaf(self):
        ids = np.zeros((1, 1), np.uint32)
        nodes = np.array([[-1, 0, 0, 0]], dtype=float)
        leaves = [np.array([[1.0, 0.0]])]
        for v in (np.nan, np.inf, -1.0, 1.0, 0.5):
            nodes[0, 1] = v
            with self.assertRaises(ValueError):
                _native.forest_probabilities(ids, nodes, leaves, 2)
        ids[0, 0] = 2**32 - 1
        with self.assertRaises(ValueError):
            _native.forest_probabilities(ids, nodes, leaves, 2)


@unittest.skipUnless(pm.metal_available(), "Requires Apple GPU")
class MetalOptimizations(unittest.TestCase):
    def test_transpose(self):
        rng = np.random.default_rng(491)
        for n, d in ((4, 4), (128, 8), (131, 8), (128, 9), (16384, 16)):
            x = rng.standard_normal((n, d), dtype=np.float32)
            out = _metal.store(x)
            np.testing.assert_array_equal(out, x)
            self.assertFalse(np.shares_memory(x, out))

    def test_nearest(self):
        rng = np.random.default_rng(288)
        for k, d in [(8, 8), (8, 16), (7, 16), (8, 9)]:
            centers = rng.standard_normal((k, d), dtype=np.float32)
            centers[1] = centers[0]
            x = rng.standard_normal((1137, d), dtype=np.float32)
            x[0] = centers[0]
            actual = _metal.nearest_labels(x, centers)
            np.testing.assert_array_equal(actual, _native.nearest_labels(x, centers))
            self.assertEqual(actual[0], 0)

    def test_class_probabilities(self):
        x = np.random.default_rng(991).standard_normal((2000, 8), dtype=np.float32)
        y = x[:, :4].argmax(1)
        f = pm.RandomForestClassifier(n_estimators=9, max_depth=5, random_state=12).fit(
            x, y
        )
        expected = f.set_params(backend="cpu").predict_proba(x)
        f.set_params(backend="metal")
        np.testing.assert_array_equal(f.predict_proba(x), expected)
        np.testing.assert_array_equal(f.predict(x), expected.argmax(1))
        f.estimators_[0][1][:] = 0.25
        actual = f.predict_proba(x)
        np.testing.assert_array_equal(
            actual, f.set_params(backend="cpu").predict_proba(x)
        )

    def test_pool_lifetimes(self):
        arrays = []
        for n in (65536, 32768, 8192, 4096, 2048, 1024, 256):
            x = np.full((n, 8), n, np.float32)
            view = _metal.store(x)
            self.assertEqual(memoryview(view.base.base).nbytes, x.nbytes)
            arrays.append((view[::3], n))
            del view
        for view, n in arrays:
            np.testing.assert_array_equal(view, n)
