"""Paired end-to-end timings on seeded float32 inputs, including output creation."""

import json
import platform
import subprocess
from importlib import import_module
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import sklearn
from sklearn.metrics import adjusted_rand_score, r2_score

import pyrust_ml as pm


def cases():
    for group in (
        "linear_model",
        "svm",
        "naive_bayes",
        "neighbors",
        "tree",
        "ensemble",
        "decomposition",
        "preprocessing",
        "cluster",
    ):
        mod = import_module("pyrust_ml." + group)
        for name in pm.__all__:
            cls = getattr(pm, name)
            if cls.__module__ == mod.__name__:
                yield cls, getattr(import_module("sklearn." + group), name)


def workload(cls, large):
    name = cls.__name__
    reg = name.endswith(("Regression", "Regressor")) and name != "LogisticRegression"
    transform = name in ("PCA", "StandardScaler")
    cluster = name in ("KMeans", "DBSCAN", "AgglomerativeClustering")
    n, m, d = (65536, 16384, 16) if large else (1024, 512, 8)
    if large and name.startswith("KNeighbors"):
        n, m = 16384, 2048
    if cluster and name != "KMeans":
        n, m, d = (8192 if large else 512), 0, 6
    seed = np.random.default_rng(301)
    data = seed.standard_normal((n + m, d), dtype=np.float32)
    data[:, 4] *= 3
    data[:, 5] *= 2
    opts = {}
    if cluster:
        centers = seed.standard_normal((8, d), dtype=np.float32) * 5
        data = data * 0.1 + centers[np.arange(n + m) % 8]
        if name == "KMeans":
            opts = dict(n_clusters=8, init=data[:8].copy(), max_iter=100)
        elif name == "DBSCAN":
            opts = dict(eps=0.55)
        else:
            opts = dict(n_clusters=8, linkage="single")
    if name == "PCA":
        opts = dict(n_components=2)
    if name.startswith(("DecisionTree", "RandomForest")):
        opts = dict(max_depth=8, random_state=42)
    if name.startswith("RandomForest"):
        opts.update(n_estimators=15)
    if name.startswith("GradientBoosting"):
        opts = dict(n_estimators=20, max_depth=3, random_state=42)
    y = 2 * data[:, 0] - data[:, 1] + 0.5 * data[:, 2] + 0.1 * data[:, 3]
    if not reg:
        y = (y > 0).astype(np.int32)
    x, q = data[:n], data[n:]
    train = None if cluster or transform else y[:n]
    return x, q, train, opts, y, reg, transform, cluster


def compare(cls, ref, large, profile=None):
    name = cls.__name__
    x, q, train, opts, y, reg, transform, cluster = workload(cls, large)
    n, d = x.shape
    m = len(q)
    keys = ("pyrust", "sklearn", "cpu", "metal")
    times = {key: [] for key in keys}
    outputs = {}
    routes = {}
    for trial in range(4):
        for key in keys[trial:] + keys[:trial]:
            if key == "sklearn":
                estimator = ref(**opts)
            else:
                estimator = cls(**opts, backend="auto" if key == "pyrust" else key)
            start = perf_counter_ns()
            estimator.fit(x, train)
            mid = perf_counter_ns()
            result = (
                (estimator.transform(q) if transform else estimator.predict(q))
                if m
                else estimator.labels_
            )
            end = perf_counter_ns()
            outputs[key] = result
            if key != "sklearn":
                routes[key] = [
                    estimator.fit_backend_,
                    estimator.predict_backend_ if m else None,
                ]
                if key != "pyrust":
                    assert routes[key] == [key, key if m else None]
            if trial:
                times[key].append(((mid - start) / 1e6, (end - mid) / 1e6))
            if trial == 3 and profile is not None:
                profile(name, n, key, estimator, x, train, q, transform, times[key])
    row = dict(name=name, n=n, m=m, d=d)
    for key, a in outputs.items():
        b = outputs["sklearn"]
        assert a.shape == b.shape and np.isfinite(a).all()
        if transform:
            if name == "PCA":
                a = a * np.where(np.sum(a * b, axis=0) < 0, -1, 1)
            metric, score = "max abs error vs reference", np.abs(a - b).max()
        elif cluster:
            truth = np.arange(n, n + m) % 8 if m else np.arange(n) % 8
            metric, score = "adjusted Rand index", adjusted_rand_score(truth, a)
        elif reg:
            metric, score = "R2", r2_score(y[n:], a)
        else:
            metric, score = "accuracy", np.mean(y[n:] == a)
        row["metric"] = metric
        row[key] = dict(
            fit=median(v[0] for v in times[key]),
            predict=median(v[1] for v in times[key]) if m else None,
            quality=float(score),
        )
        if key != "sklearn":
            row[key]["routes"] = routes[key]
            diff = np.abs(outputs[key].astype(float) - outputs["cpu"])
            row[key]["max_cpu_delta"] = float(diff.max())
            if transform or reg:
                np.testing.assert_allclose(
                    outputs[key], outputs["cpu"], rtol=1e-6, atol=2e-6
                )
            else:
                np.testing.assert_array_equal(outputs[key], outputs["cpu"])
    return row


def main():
    dest = Path(__file__).resolve().parent
    assert pm.metal_available(), "All-backend benchmark requires a Metal device"
    rows = []
    meta = dict(
        platform=platform.platform(),
        cpu=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        python=platform.python_version(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        pyrust=pm.__version__,
    )
    for large in (False, True):
        for cls, ref in cases():
            r = compare(cls, ref, large)
            rows.append(r)
            print(r, flush=True)
            (dest / "results.json").write_text(
                json.dumps(dict(environment=meta, results=rows), indent=2) + "\n"
            )
    assert len(rows) == 36
    for op in ["fit", "predict"]:
        pairs = [
            (r["pyrust"][op], r["sklearn"][op])
            for r in rows
            if r["sklearn"][op] is not None
        ]
        print(op, sum(a < b for a, b in pairs), "of", len(pairs))


if __name__ == "__main__":
    main()
