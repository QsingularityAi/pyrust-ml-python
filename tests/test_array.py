import gc
import unittest
from unittest.mock import patch
import numpy as np
import pyrust_array as pa
import pyrust_ml as pm
from pyrust_ml import _native
from pyrust_ml.pipeline import make_pipeline


class Arrays(unittest.TestCase):
    def test_storage(self):
        a = pa.ones((6, 8))
        self.assertEqual(a.numpy().ctypes.data % 64, 0)
        b = a[2:, 1::2].T
        self.assertEqual(b.offset, 68)
        self.assertEqual(b.strides, (8, 32))
        del a
        gc.collect()
        np.testing.assert_array_equal(np.from_dlpack(b), np.ones((4, 4)))
        data = np.arange(9).reshape(3, 3)
        self.assertTrue(np.shares_memory(data, pa.from_dlpack(data)))
        pa.asarray(data)[0, 0] = 99
        self.assertEqual(data[0, 0], 99)
        self.assertEqual(pa.empty((0, 4)).size, 0)
        with self.assertRaises(ValueError):
            pa.empty((-1, 4))

    def test_ops(self):
        a = pa.arange(1, 7, dtype=np.float32).reshape(2, 3)
        b = pa.ones(3)
        for f in (pa.add, pa.subtract, pa.multiply, pa.divide, pa.power):
            np.testing.assert_allclose(f(a, b), f(a.numpy().astype(float), b).numpy())
        np.testing.assert_allclose((2 * a + 1).mean(1), [5, 11])
        np.testing.assert_allclose(pa.softmax(a).sum(-1), 1, atol=1e-6)
        np.testing.assert_allclose(pa.sigmoid(pa.zeros(2)), 0.5)
        np.testing.assert_array_equal(pa.topk(a, 2)[0], [[3, 2], [6, 5]])
        np.testing.assert_allclose(pa.pairwise_distance(a)[0, 1], np.sqrt(27))
        np.testing.assert_allclose(pa.cosine(a, a), 1, atol=1e-6)
        np.testing.assert_allclose(pa.euclidean(a, a), 0)
        np.testing.assert_allclose(pa.solve(np.eye(2), [1, 2]), [1, 2])
        np.testing.assert_array_equal(pa.concatenate([a, a]), np.tile(a, (2, 1)))
        u, s, v = pa.svd(a, full_matrices=False)
        np.testing.assert_allclose((u * s) @ v, a, atol=1e-5)
        np.testing.assert_array_equal(pa.eigh(np.eye(2))[0], [1, 1])

    def test_fusion(self):
        x = pa.randn(100, 7, seed=55)
        mean = pa.ones(7)
        scale = pa.ones(7) * pa.ones(7)
        scale.numpy()
        expr = pa.compile(lambda a: (a - mean) / scale)
        with patch.object(_native, "elementwise", wraps=_native.elementwise) as fn:
            y = expr(x)
            self.assertFalse(fn.called)
            x[0, 0] = 40
            np.testing.assert_allclose(y.numpy(), x.numpy() - 1)
            self.assertIs(y.numpy(), y.numpy())
            self.assertEqual(fn.call_count, 1)
            self.assertEqual(fn.call_args.args[-1], 4)

    def pipeline(self, device):
        for d in (4, 7, 16, 32, 65):
            x = pa.randn(300, d, seed=d).numpy()
            y = np.where(x[:, 0] > 0, "yes", "no")
            model = make_pipeline(
                pm.StandardScaler(), pm.PCA(3), pm.LogisticRegression()
            ).fit(x, y)
            expected = model.predict(x)
            plan = model.compile(device=device)
            with pa.execution(device) as rt:
                a = rt.asarray(x)
                yhat = model.predict(a)
                np.testing.assert_array_equal(yhat.numpy(), expected)
                self.assertEqual(yhat.backend, device)
                np.testing.assert_allclose(
                    model.predict_proba(a).numpy(), model.predict_proba(x), atol=2e-6
                )
                if device == "metal":
                    b = (a - pa.ones(d)) / pa.ones(d)
                    np.testing.assert_allclose(b.numpy(), x - 1)
                    self.assertEqual(b.backend, "metal")
            np.testing.assert_array_equal(pa.synchronize(plan.submit(a)), expected)
            self.assertEqual(plan.last_backend, device)
            np.testing.assert_array_equal(
                np.concatenate(plan.batch([x[:9], x[9:]])), expected
            )
            np.testing.assert_array_equal(
                model.compile(strict=False, device=device)(a), expected
            )
            model.steps[-1][1].coef_.fill(0)
            np.testing.assert_array_equal(plan(a), expected)
            with self.assertRaises(ValueError):
                plan(x[:, :-1]).numpy()
            with self.assertRaises(ValueError):
                plan(np.full_like(x, np.nan)).numpy()

    def test_cpu(self):
        self.pipeline("cpu")

    def test_regression(self):
        x = pa.randn(100, 8, seed=9).numpy()
        for model in (pm.LinearRegression(), pm.LinearSVC(), pm.LogisticRegression()):
            pipe = make_pipeline(pm.StandardScaler(), model).fit(x, x[:, 0] > 0)
            plan = pa.compile(pipe)
            np.testing.assert_allclose(plan(x), pipe.predict(x))
            self.assertEqual(plan.last_backend, "cpu")

    @unittest.skipUnless(pm.metal_available(), "Requires Apple GPU")
    def test_metal(self):
        self.pipeline("metal")

    def test_plan_example(self):
        x = pa.randn((2048, 32), dtype=pa.float32, seed=10)
        z = x - x.mean(axis=0)
        result = pa.sigmoid(((z @ pa.ones((32, 2))) @ pa.ones(2)) + 0.25)
        self.assertEqual(result.shape, (2048,))
        self.assertTrue(np.isfinite(result.numpy()).all())
        self.assertEqual(pa.randn((3, 4)).shape, (3, 4))
        with self.assertRaises(ValueError):
            _native.transform(x.numpy(), np.zeros(32), np.ones(32), None, x.numpy())

    @unittest.skipUnless(pm.metal_available(), "Requires Apple GPU")
    def test_adaptive_and_lifetime(self):
        x = pa.randn(4096, 32, seed=4).numpy()
        model = make_pipeline(pm.PCA(8), pm.LinearRegression()).fit(x, x[:, 0])
        plan = pa.compile(model)
        resident = pa.asarray(x, device="metal")
        expected = model.predict(x)
        futures = [plan.submit(resident) for _ in range(3)]
        del resident
        gc.collect()
        for job in futures:
            np.testing.assert_allclose(job.result(), expected, atol=2e-6, rtol=1e-6)
        for _ in range(9):
            np.testing.assert_allclose(plan(x), expected, atol=2e-6, rtol=1e-6)
        self.assertEqual(
            [len(v) for v in plan.timings[(x.shape, False)].values()], [4, 4]
        )
