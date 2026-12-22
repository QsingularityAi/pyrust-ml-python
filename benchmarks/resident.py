"""Measure previously slower Metal cases with explicit PyRust Array inputs."""

import json
import subprocess
import numpy as np
import pyrust_array as pa
import pyrust_ml as pm
from pyrust_ml import _native
from array_runtime import ROOT, measure
from compare import workload, cases


def check(a, b):
    if a.dtype.kind == "f":
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=1e-6)
    else:
        np.testing.assert_array_equal(a, b)


def operation(cls, ref, large, op):
    x, q, y, opts, _, _, transform, _ = workload(cls, large)
    train = op == "fit"
    data = x if train else q
    method = "transform" if transform else "predict"
    model = cls(**opts, backend="metal").fit(x, y)
    baseline = ref(**opts).fit(x, y)
    resident = pa.asarray(data, device="metal")
    info = dict(
        name=cls.__name__, operation=op if train else method, n=len(x), rows=len(data)
    )
    if train:

        def call(v):
            return model.fit(v, y)

        attrs = {
            "LinearRegression": ["coef_", "intercept_"],
            "LogisticRegression": ["coef_", "intercept_", "n_iter_"],
            "PCA": ["components_", "mean_", "explained_variance_"],
            "NearestCentroid": ["centroids_", "classes_"],
            "KMeans": ["cluster_centers_", "labels_"],
            "StandardScaler": ["mean_", "scale_", "var_"],
            "KNeighborsClassifier": ["_x", "_y", "classes_"],
            "KNeighborsRegressor": ["_x", "_y"],
        }[cls.__name__]
        gold = [getattr(model, a).copy() for a in attrs]

        def reference():
            return baseline.fit(x, y)
    else:
        call = getattr(model, method)
        gold = call(q)

        def reference():
            return getattr(baseline, method)(q)

    info["upload"] = measure(lambda: pa.asarray(data, device="metal"))
    info["sklearn"] = measure(reference)
    for key, v in (("host", data), ("resident", resident.numpy())):
        _native.metal_profile(True)
        result = call(v)
        trace = _native.metal_profile(False, True)
        assert trace[-1] == (data.nbytes if key == "resident" else 0)
        assert (model.fit_backend_ if train else model.predict_backend_) == "metal"
        info[key] = measure(lambda: call(v))
        if train:
            for name, b in zip(attrs, gold):
                check(getattr(result, name), b)
        else:
            check(result, gold)
    if not train:
        plan = pa.compile(model, device="metal")
        check(plan(resident).numpy(), gold)
        assert plan.last_backend == "metal"
        info["plan"] = measure(lambda: plan(resident).numpy())
        # Use distinct input rows for the other seven requests. Measure both
        # libraries with the same grouping and materialized output splits.
        rng = np.random.default_rng(302)
        groups = [q] + [
            rng.standard_normal(q.shape, dtype=np.float32) for _ in range(7)
        ]
        expected = [call(a) for a in groups]

        def batched():
            return [a.numpy() for a in plan.batch(groups)]

        def baseline_batch():
            return np.split(getattr(baseline, method)(np.concatenate(groups)), 8)

        for a, b in zip(batched(), expected, strict=True):
            check(a, b)
        info["batch8"] = measure(batched)
        info["sklearn_batch8"] = measure(baseline_batch)
    return info


def report(rows):
    lines = [
        """# PyRust Array on the 21 previous Metal misses

These are separate warm measurements on an Apple M4 Pro with the same
synthetic data and estimator settings as the [paired suite](RESULTS.md).
Each reported value is the median in microseconds over 40 calls after
three warmups. The [JSON file](resident.json) includes p95 and bootstrap
intervals. Resident calls reuse a preloaded float32 input and include
host validation, GPU synchronization and result creation. A diagnostic
dispatch checked the bound input byte count for every case. Upload cost
is shown separately. Plain NumPy inputs include staging in the timed call.

| Estimator | Operation | Input rows | sklearn | Metal host | Upload | Metal resident |
|---|---|---:|---:|---:|---:|---:|"""
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['operation']} | {r['rows']:,} | "
            + " | ".join(
                f"{r[k]['median_us']:.2f}"
                for k in ("sklearn", "host", "upload", "resident")
            )
            + " |"
        )
    lines.append("""
## Throughput with eight requests available together

These times divide one complete batch by eight. They describe throughput,
not the time to answer a single request. Both libraries concatenate inputs
and split predictions. Seven additional batches use distinct seeded data.
Fit calls cannot share an independent fitted model this way. The single
plan column measures a compiled plan with one resident input. Compilation
is excluded. The batch columns use host input. Outputs are checked against
unbatched Metal results. Label checks are exact and floating-point checks
use absolute tolerance 2e-6 and relative tolerance 1e-6.

| Estimator | Rows per request | Single plan | Metal batch / 8 | sklearn batch / 8 |
|---|---:|---:|---:|---:|""")
    for r in rows:
        if "batch8" in r:
            lines.append(
                f"| {r['name']} | {r['rows']:,} | {r['plan']['median_us']:.2f} | {r['batch8']['median_us'] / 8:.2f} | {r['sklearn_batch8']['median_us'] / 8:.2f} |"
            )
    lines.append("""
Run `python benchmarks/resident.py` from a checkout with the v0.2.3 tag,
the test dependencies and an available Apple GPU. None of these timings
replace the synchronous [68 comparisons](RESULTS.md).""")
    (ROOT / "RESIDENT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    old = json.loads(
        subprocess.check_output(
            ["git", "show", "v0.2.3:benchmarks/results.json"], cwd=ROOT
        )
    )
    types = {cls.__name__: (cls, ref) for cls, ref in cases()}
    rows = []
    for r in old["results"]:
        for op in ("fit", "predict"):
            if r["metal"][op] is None or r["metal"][op] < r["sklearn"][op]:
                continue
            print(r["name"], r["n"], op, flush=True)
            rows.append(operation(*types[r["name"]], r["n"] > 1024, op))
    assert len(rows) == 21
    (ROOT / "resident.json").write_text(
        json.dumps(dict(version=pm.__version__, results=rows), indent=2) + "\n"
    )
    report(rows)
