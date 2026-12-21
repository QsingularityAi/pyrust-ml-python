"""Measure synchronous end-to-end Metal call latency independently of the suite."""

from time import perf_counter_ns

import numpy as np

import pyrust_ml as pm
from pyrust_ml import _metal


def measure(operation, x, expected, repetitions=100):
    # Includes a fresh dispatch, synchronization and NumPy result creation.
    # Verify each output outside the timer and include no deferred evaluation.
    elapsed = []
    for trial in range(repetitions + 1):
        start = perf_counter_ns()
        result = operation(x)
        stop = perf_counter_ns()
        if trial:
            elapsed.append((stop - start) / 1_000)
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=2e-6)
    return np.percentile(elapsed, [10, 50, 90])


def main():
    if not pm.metal_available():
        raise RuntimeError("This probe requires a Metal device")
    rng = np.random.default_rng(301)
    print("Synchronous Metal latency in microseconds (100 warm calls)")
    print("rows features operation p10 median p90")
    for n, d in [(512, 8), (16384, 16)]:
        train = rng.standard_normal((2048, d), dtype=np.float32)
        x = rng.standard_normal((n, d), dtype=np.float32)
        for label, op, reference in [
            ("transpose", _metal.store, x),
            (
                "scale",
                pm.StandardScaler(backend="metal").fit(train).transform,
                pm.StandardScaler(backend="cpu").fit(train).transform(x),
            ),
            (
                "project",
                pm.PCA(2, backend="metal").fit(train).transform,
                pm.PCA(2, backend="cpu").fit(train).transform(x),
            ),
        ]:
            times = measure(op, x, reference)
            print(n, d, label, *(f"{v:.1f}" for v in times))


if __name__ == "__main__":
    main()
