import unittest
import pickle
import numpy as np
import pyrust_ml as pm
from pyrust_ml.pipeline import make_pipeline


class TestModels(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(42).standard_normal((513, 7), dtype=np.float32)
        self.y = self.x[:, 0] - 0.2 * self.x[:, 1]

    def test_estimators(self):
        self.assertEqual(len(pm.__all__), 18)
        for name in pm.__all__:
            with self.subTest(model=name):
                m = getattr(pm, name)()
                params = m.get_params()
                if "n_estimators" in params:
                    m.set_params(n_estimators=4)
                y = (
                    self.y
                    if name.endswith("Regressor") or name == "LinearRegression"
                    else self.y > 0
                )
                self.assertIs(m.fit(self.x, y), m)
                if hasattr(m, "predict"):
                    result = m.predict(self.x[:19])
                    self.assertEqual(len(result), 19)
                    np.testing.assert_array_equal(
                        pickle.loads(pickle.dumps(m)).predict(self.x[:19]), result
                    )
                    with self.assertRaises(ValueError):
                        m.predict(self.x[:3, :5])
                elif hasattr(m, "transform"):
                    self.assertTrue(np.isfinite(m.transform(self.x)).all())
                else:
                    self.assertEqual(len(m.labels_), len(y))
                bad = self.x.copy()
                bad[-1, -1] = np.nan
                with self.assertRaises(ValueError):
                    m.fit(bad, y)

    def test_scaler_and_pca(self):
        for d in (1, 3, 8, 16, 19):
            x = np.random.default_rng(d).standard_normal((8193, d), dtype=np.float32)
            x.setflags(write=False)
            a = pm.StandardScaler().fit(x)
            np.testing.assert_allclose(a.var_, x.var(axis=0, dtype=float), rtol=1e-10)
            z = a.transform(x)
            np.testing.assert_allclose(a.inverse_transform(z), x, atol=1e-6)
            b = pm.PCA(min(2, d)).fit(x)
            np.testing.assert_allclose(
                b.transform(x), (x - b.mean_) @ b.components_.T, atol=2e-6
            )
            self.assertFalse(np.shares_memory(z, a.transform(x)))
        c = pm.StandardScaler().fit([[1], [1]])
        self.assertEqual(c.var_[0], 0)
        self.assertEqual(c.transform([[1]])[0, 0], 0)

    def test_labels_and_fit(self):
        for t in (
            pm.GaussianNB,
            pm.LinearSVC,
            pm.LogisticRegression,
            pm.NearestCentroid,
            pm.KNeighborsClassifier,
            pm.DecisionTreeClassifier,
            pm.RandomForestClassifier,
        ):
            m = t().fit(self.x, np.where(self.y > 0, "a", "b"))
            self.assertGreater(m.score(self.x, np.where(self.y > 0, "a", "b")), 0.7)
        for n in (1, 3, 4, 5, 17):
            g = pm.GaussianNB().fit(self.x, self.y > 0)
            p = g.predict_proba(self.x[:n])
            np.testing.assert_allclose(p.sum(axis=1), 1)
            np.testing.assert_array_equal(g.predict(self.x[:n]), p.argmax(axis=1))
        a = pm.LinearRegression().fit(self.x, self.y)
        self.assertGreater(a.score(self.x, self.y), 0.99999)
        x = np.column_stack([self.y, self.y])
        self.assertGreater(a.fit(x, self.y).score(x, self.y), 0.99999)

    def test_cluster(self):
        x = [[0, 0], [0.01, 0], [10, 10], [10, 10.01]]
        for model in (
            pm.KMeans(2, random_state=10),
            pm.DBSCAN(eps=0.1, min_samples=2),
            pm.AgglomerativeClustering(2),
        ):
            ids = model.fit_predict(x)
            self.assertEqual(ids[0], ids[1])
            self.assertEqual(ids[2], ids[3])
            self.assertNotEqual(ids[0], ids[2])
        with self.assertRaises(ValueError):
            pm.KMeans(6).fit(x)

    def test_pipeline(self):
        pipe = make_pipeline(pm.StandardScaler(), pm.LogisticRegression()).fit(
            self.x, self.y > 0
        )
        self.assertGreater(pipe.score(self.x, self.y > 0), 0.97)

    def test_optional_interop(self):
        try:
            import pandas as pd
            from sklearn.pipeline import make_pipeline as sk_pipeline
            from sklearn.model_selection import GridSearchCV
        except ImportError:
            self.skipTest("requires pandas and sklearn")
        x = pd.DataFrame(self.x, columns=list("abcdefg"))
        pipe = sk_pipeline(pm.StandardScaler(), pm.LogisticRegression())
        m = GridSearchCV(pipe, {"logisticregression__C": [0.1, 1]}, cv=3).fit(
            x, self.y > 0
        )
        self.assertGreater(m.score(x, self.y > 0), 0.97)
        with self.assertRaises(ValueError):
            m.predict(x.iloc[:, ::-1])

    def test_tree_shards_and_invalid_offsets(self):
        from pyrust_ml import _native

        m = pm.DecisionTreeClassifier().fit(self.x, self.y > 0)
        large = np.tile(self.x, (9, 1))
        np.testing.assert_array_equal(m.predict(large), np.tile(m.predict(self.x), 9))
        with self.assertRaises(ValueError):
            _native.walk(large, np.array([[0.0, 0.0, 0.0, 0.0]]))
