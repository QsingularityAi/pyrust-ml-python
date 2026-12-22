# PyRust Array

The v0.2.2 wheel includes both `pyrust_array` and `pyrust_ml`. This release targets repeated inference on Apple Silicon. Training continues
through the existing estimators. Install with the [Python guide](README.md).

## Run a pipeline

```python
import numpy as np
import pyrust_array as pa
import pyrust_ml as pm
from pyrust_ml.pipeline import make_pipeline

X = pa.randn((8192, 16), seed=301).numpy()
y = X[:, 0] > X[:, 1]
pipe = make_pipeline(pm.StandardScaler(), pm.PCA(8), pm.LogisticRegression())
pipe.fit(X[:4096], y[:4096])

plan = pipe.compile(device="auto")
test = X[4096:]
labels = plan(test).numpy()
np.testing.assert_array_equal(labels, pipe.predict(test))
pending = plan.submit(test)
labels_again = pa.synchronize(pending)
first, second = plan.batch([test[:100], test[100:]])
```

A plan snapshots fitted parameters. Recompile after fitting again. Accepted
steps are an optional StandardScaler, optional PCA and one of LinearRegression,
binary LogisticRegression or binary LinearSVC. The maximum input width is
1,024. Use real numeric, finite matrices. Named DataFrames passed to a plan
must preserve fitted column order. Converting to arrays discards names.
Use `method="predict_proba"` for logistic probabilities or
`method="decision_function"` for binary scores.

Strict evaluation keeps the float32 intermediate stages. CPU inference
uses small stack tiles. Metal evaluates the chain in one kernel and returns
high and low score components. Labels and probabilities are constructed
on the host. Floating-point results can differ across devices, especially
near class boundaries. Opting into `strict=False` folds affine coefficients
in float64 and skips intermediate rounding. Check scores and labels on
your own held-out data before using it.

## Standalone estimator plans

Version 0.2.1 adds `pa.compile` for individual fitted PyRust ML estimators.
StandardScaler and PCA default to transform. GaussianNB, decision trees,
random forests, gradient boosting, K-nearest neighbors, NearestCentroid
and KMeans default to predict. A standalone plan copies the fitted model,
including training rows for KNN. It uses the estimator's normal kernels
and backend thresholds with the device specified at compilation. The
linear fusion and calibration rules apply only to linear plans.

```python
tree = pm.DecisionTreeClassifier().fit(X[:4096], y[:4096])
predict = pa.compile(tree, device="auto")
parts = predict.batch(np.array_split(test, 8))
np.testing.assert_array_equal(np.concatenate(parts), tree.predict(test))
```

## Reuse GPU storage

```python
if pm.metal_available():
    with pa.execution(device="metal") as runtime:
        resident = runtime.asarray(test)
        scaler, pca, model = [step for _, step in pipe.steps]
        scaled = scaler.transform(resident)
        projected = pca.transform(scaled)
        labels = model.predict(projected).numpy()

        gpu = pa.compile(pipe)
        for _ in range(10):
            labels = gpu(resident).numpy()
```

Standard Metal calls can use the shared buffer directly after input
validation when a C-contiguous float32 view covers the full allocation.
An offset or truncated slice, dtype conversion or noncontiguous layout
requires staging. CPU validation still reads the features.

A resident input is a contiguous copy in shared Metal memory. Mutating
the original array will not change it. Keep the input and compiled plan
alive to reuse both input and parameter buffers. The direct estimator
chain builds a fresh plan on demand. Materializing an intermediate breaks
fusion. Standalone transforms and unsupported chains use the individual
estimator backends. Explicit Metal plans raise when Metal is unavailable.
The bridge caps combined buffer sizes at 512 MiB per dispatch.

Auto linear plans start on CPU for small calls. With at least one million estimated
feature operations and input up to 256 MiB, an available GPU participates
in eight calibration calls per shape and residency. Each call computes
one result. The plan compares the median of the final three observations
per backend and retains up to 32 signatures. Inspect `plan.timings` in
nanoseconds and `plan.last_backend`. Timing covers scoring and any upload,
excluding conversion and final label construction. A Metal runtime error
disables further attempts for that auto plan. Calibration costs time and
cannot guarantee the best choice under changing load.

## Work with arrays

```python
x = pa.randn((65536, 128), dtype=pa.float32, seed=5)
centered = x - x.mean(axis=0)
result = centered.numpy()
normalize = pa.compile(lambda values, mean, scale: (values - mean) / scale)
scaled = normalize(x, pa.zeros(128), pa.ones(128)).numpy()
```

- `pa.asarray(ndarray)` borrows compatible CPU storage. `pa.array` copies
  numeric data. New CPU allocations from `empty`, `ones`, `zeros` and
  `array` are 64-byte aligned. `arange` and `randn` are also available.
  Array metadata includes shape, dtype, byte strides, offset relative to
  the root ndarray, size and nbytes. Basic slicing and transpose share
  storage. Reshape may copy. Advanced indexing copies.
- A deferred result reads operands at first evaluation, then caches the
  result. Indexing, metadata queries, NumPy conversion and views may force
  evaluation. Use a fresh expression for changed inputs. `numpy()` exposes
  the underlying array. Respect read-only views. CPU DLPack exchange uses
  `np.from_dlpack(x)` and `pa.from_dlpack(x)`. Metal data is synchronized
  and exported as host memory. NumPy DLPack restrictions apply.
- `submit()` uses a two-worker host executor. A Future retains the input
  while the worker runs the synchronous backend. Wait with `result()` or
  `pa.synchronize(future)` before mutating inputs. `plan.batch` concatenates
  input rows on the host, performs one call and returns split array views.
- For contiguous float32 arrays with matching shape or a final-axis
  vector, add, subtract, multiply and divide use compiled CPU kernels
  or Metal. A subtraction followed by division with matching parameters
  can fuse. Metal selection for these operations uses the execution context
  or a Metal operand. `array.backend` after evaluation describes execution.
  `array.device` indicates direct Metal input binding eligibility. Views
  can lose eligibility. Use `pa.to_device(x, "metal")` to upload again.
- A callable passed to `pa.compile` builds deferred expressions on each
  call. Arbitrary Python functions are not translated to machine code.
  General broadcasting, concatenation, power, reductions (mean, variance,
  std, sum, min, max), dot, matmul, solve, svd, eigh, sigmoid, softmax,
  argmin, argmax, topk, euclidean, cosine similarity and pairwise Euclidean
  distance use NumPy on CPU, including inside Metal contexts. Multi-output
  operations are eager. Topk returns descending values and indices.
  Pairwise distance allocates a dense result and can lose precision for
  close vectors with large offsets.

See the [measurements](benchmarks/ARRAY.md) and [contributor guide](CONTRIBUTING.md).
