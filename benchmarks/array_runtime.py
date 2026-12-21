"""Run with v0.1.3 first, then v0.2.0. See ARRAY.md for methodology."""

import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import pyrust_ml as pm
from pyrust_ml.pipeline import make_pipeline

ROOT = Path(__file__).parent
REPEATS = 40


def summary(values):
    samples = np.array(values)
    boot = np.random.default_rng(301).choice(samples, (2000, len(samples)))
    ci = np.percentile(np.median(boot, axis=1), [2.5, 97.5])
    return dict(
        median_us=float(np.median(samples)),
        p95_us=float(np.percentile(samples, 95)),
        ci95_us=ci.tolist(),
        samples=len(samples),
    )


def measure(fn, reference=None):
    elapsed = []
    for i in range(REPEATS + 3):
        start = perf_counter_ns()
        result = fn()
        duration = (perf_counter_ns() - start) / 1000
        if i >= 3:
            elapsed.append(duration)
        if reference is not None:
            np.testing.assert_array_equal(result, reference)
    return summary(elapsed)


def bench(n, d, k):
    rng = np.random.default_rng(301)
    train = rng.standard_normal((4096, d), dtype=np.float32)
    train[:, :k] *= 3
    x = rng.standard_normal((n, d), dtype=np.float32)
    y = train[:, 0] > train[:, 1]
    s, p, m = pm.StandardScaler(), pm.PCA(k), pm.LogisticRegression()
    pipe = make_pipeline(s, p, m).fit(train, y)
    expected = pipe.predict(x)
    import hashlib

    row = dict(
        rows=n,
        features=d,
        components=k,
        labels_sha256=hashlib.sha256(expected.tobytes()).hexdigest(),
    )
    times = row["timings"] = {}
    for device in ("cpu", "metal"):
        for stage in (s, p, m):
            stage.backend = device
        times["eager_" + device] = measure(lambda: pipe.predict(x), expected)
    if pm.__version__ == "0.1.3":
        return row
    import pyrust_array as pa
    from pyrust_ml import _native

    a, b, c = np.empty_like(x), np.empty((n, k), np.float32), np.empty(n)

    def preallocated():
        _native.transform(x, s.mean_, s.scale_, None, a)
        _native.transform(a, p.mean_, None, p.components_, b)
        _native.linear(b, m.coef_[0], m.intercept_[0], c)
        return m.classes_[(c > 0).astype(int)]

    times["preallocated_cpu"] = measure(preallocated, expected)
    host = pa.array(x)
    for stage in (s, p, m):
        stage.backend = "cpu"
    times["native_eager_cpu"] = measure(lambda: pipe.predict(host.numpy()), expected)
    resident = host.to_device("metal")
    for device in ("cpu", "metal", "auto"):
        plan = pipe.compile(device=device)
        if device == "auto":
            for _ in range(8):
                plan(host).numpy()
        times["fused_" + device] = measure(lambda: plan(host).numpy(), expected)
        if device == "auto":
            row["auto_selected"] = plan.last_backend
        if device == "metal":
            times["resident_metal"] = measure(lambda: plan(resident).numpy(), expected)
            parts = np.array_split(x, 8)
            times["batch8_metal"] = measure(
                lambda: np.concatenate(plan.batch(parts)), expected
            )
            times["separate8_metal"] = measure(
                lambda: np.concatenate([plan(a).numpy() for a in parts]), expected
            )
            trace = []
            for _ in range(REPEATS):
                _native.metal_profile(True)
                plan(resident).numpy()
                trace.append(_native.metal_profile(False))
            row["metal_diagnostics_us"] = dict(
                zip(
                    (
                        "encode",
                        "commit_and_validate",
                        "remaining_wait",
                        "commit_to_gpu_start",
                        "gpu",
                        "bridge_until_complete",
                    ),
                    np.median(trace, axis=0) * 1e6,
                )
            )
        if device != "auto":
            relaxed = pipe.compile(device=device, strict=False)
            times["folded_" + device] = measure(lambda: relaxed(host).numpy(), expected)
    row["host_probes"] = {
        "wrap": measure(lambda: pa.asarray(x)),
        "convert_float64": measure(lambda: x.astype(float)),
        "allocate": measure(lambda: pa.empty(x.shape)),
        "copy": measure(lambda: np.copyto(a, x)),
        "finite": measure(lambda: np.isfinite(x).all()),
        "upload": measure(lambda: host.to_device("metal")),
        "labels": measure(lambda: m.classes_[(c > 0).astype(int)]),
    }
    row["eliminated_stage_output_bytes"] = 4 * n * (d + k)
    return row


if __name__ == "__main__":
    base = ROOT / "array_baseline.json"
    rows = [bench(*shape) for shape in [(512, 8, 4), (16384, 16, 8), (65536, 64, 16)]]
    path = base if pm.__version__ == "0.1.3" else ROOT / "array_results.json"
    if path != base:
        for a, b in zip(rows, json.loads(base.read_text())["results"], strict=True):
            assert a["labels_sha256"] == b["labels_sha256"]
            for name, timing in b["timings"].items():
                a["timings"]["v013_" + name] = timing
    path.write_text(
        json.dumps(
            dict(version=pm.__version__, numpy=np.__version__, results=rows), indent=2
        )
        + "\n"
    )
