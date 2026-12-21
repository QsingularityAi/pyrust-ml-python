"""Paired end-to-end timings on seeded float32 inputs, including output creation."""

from importlib import import_module
from pathlib import Path
import platform
import json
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


def compare(cls, ref, large):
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
    times = [[], []]
    outputs = [None, None]
    for trial in range(4):
        for i in (trial % 2, 1 - trial % 2):
            estimator = (cls, ref)[i](**opts)
            start = perf_counter_ns()
            estimator.fit(x, train)
            mid = perf_counter_ns()
            outputs[i] = (
                (estimator.transform(q) if transform else estimator.predict(q))
                if m
                else estimator.labels_
            )
            end = perf_counter_ns()
            if trial:
                times[i].append(((mid - start) / 1e6, (end - mid) / 1e6))
    a, b = outputs
    assert a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    if transform:
        if name == "PCA":
            a = a * np.where(np.sum(a * b, axis=0) < 0, -1, 1)
        metric, scores = "max abs error vs reference", [float(np.abs(a - b).max()), 0.0]
    elif cluster:
        truth = np.arange(n, n + m) % 8 if m else np.arange(n) % 8
        metric, scores = (
            "adjusted Rand index",
            [adjusted_rand_score(truth, z) for z in outputs],
        )
    elif reg:
        metric, scores = "R2", [r2_score(y[n:], z) for z in outputs]
    else:
        metric, scores = "accuracy", [float(np.mean(y[n:] == z)) for z in outputs]
    row = dict(name=name, n=n, m=m, d=d, metric=metric)
    for key, measurements, quality in zip(("pyrust", "sklearn"), times, scores):
        row[key] = dict(
            fit=median(v[0] for v in measurements),
            predict=median(v[1] for v in measurements) if m else None,
            quality=float(quality),
        )
    return row


def main():
    dest = Path(__file__).resolve().parent
    rows = []
    meta = dict(
        platform=platform.platform(),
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
