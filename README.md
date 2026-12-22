# PyRust ML for Python

Train tabular models on an Apple Silicon Mac from a Python script, Conda
environment or Jupyter notebook. This is the native Python companion to
[PyRust ML](https://github.com/QsingularityAi/pyrust-ml). It runs locally on
Apple Silicon with NumPy, native NEON CPU kernels and optional Metal GPU
acceleration. It needs no Node.js, browser or cloud service. Use standard CPython
3.11–3.14 on arm64 macOS 12 or newer.

[Notebook](examples/tabular.ipynb) · [Benchmarks and accuracy](benchmarks/RESULTS.md) · [Downloads](https://github.com/QsingularityAi/pyrust-ml-python/releases/tag/v0.2.3) · [Contributing](CONTRIBUTING.md)

## Install in an active Conda environment

Check that Python reports arm64. The pinned requirements file selects a
GitHub wheel for your Python version. pip installs NumPy if needed.
The package is distributed via GitHub Releases.

```sh
python -c "import platform; print(platform.machine())"
python -m pip install -r https://raw.githubusercontent.com/QsingularityAi/pyrust-ml-python/v0.2.3/install.txt
python -c "import pyrust_ml; print(pyrust_ml.__version__)"
```

In an existing notebook, use the following cell and restart the kernel
if you already imported an older version.

```python
%pip install -r https://raw.githubusercontent.com/QsingularityAi/pyrust-ml-python/v0.2.3/install.txt
```

## Start a new notebook environment

```sh
conda create -n pyrust-ml python=3.13 pip numpy pandas jupyterlab ipykernel -y
conda activate pyrust-ml
python -m pip install -r https://raw.githubusercontent.com/QsingularityAi/pyrust-ml-python/v0.2.3/install.txt
python -m ipykernel install --user --name pyrust-ml --display-name "Python (PyRust ML)"
jupyter lab
```

Select **Python (PyRust ML)** and open the [tabular tutorial](examples/tabular.ipynb).
It runs offline with generated data and shows how to substitute your own CSV.
If you prefer a preconfigured environment, clone this repository and run
`conda env create -f environment.yml`.

## Change the model import

```python
import numpy as np
from pyrust_ml.linear_model import LogisticRegression
from pyrust_ml.preprocessing import StandardScaler
from pyrust_ml.pipeline import make_pipeline

rng = np.random.default_rng(42)
X = rng.standard_normal((10_000, 8), dtype=np.float32)
y = (X[:, 0] - 0.5 * X[:, 1] > 0).astype(int)

model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(X[:8000], y[:8000])
print(model.predict(X[8000:8005]))
print(model.score(X[8000:], y[8000:]))
```

Already using scikit-learn? Keep its splitters, metrics, pipelines and
GridSearchCV. Change supported estimator imports from `sklearn` to
`pyrust_ml`. Install scikit-learn 1.6+ before importing PyRust ML to enable
its estimator mixins. The native estimators also work with NumPy alone.

## Choose a backend

All estimators default to `backend="auto"`. Selection uses operation-specific
work estimates, feature count, tree depth, neighborhood size and memory limits.
The decision is independent for training and each inference batch. These are
heuristics tuned on an M4 Pro. Smaller batches often run faster on the CPU.
Use the two explicit modes to measure your own data.

```python
import pyrust_ml as pm

print(pm.metal_available())
forest = pm.RandomForestClassifier(n_estimators=15, random_state=42, backend="auto")
forest.fit(X[:8000], y[:8000])
predictions = forest.predict(X[8000:])
print(forest.fit_backend_, forest.predict_backend_)
```

- `"cpu"` uses native ARM64 and NumPy without initializing Metal.
- `"metal"` requires a working GPU device and runs the supported parallel
  stages there. The first call compiles the bundled Metal shaders. The
  library caches pipelines and waits for results before returning.
- `"auto"` retries on CPU if Metal is unavailable or a dispatch exceeds its
  512 MiB aggregate buffer budget. Explicit Metal mode raises an error in
  these cases. CPU-only systems on supported Macs still work.
- `fit_backend_` and `predict_backend_` identify the last dispatched operation
  of each kind. DBSCAN and single linkage only fit. Inverse transforms
  remain NumPy operations. Choose the backend per step in pipelines.

### What runs on Metal

| Models | Training | Prediction or transform |
|---|---|---|
| LinearRegression, PCA | Cross-products with mean correction or centered scatter, layout conversion on least-squares fallback | Affine scores or centered projections |
| LogisticRegression, LinearSVC | Per-row Hessian products for compact designs, Newton margins for larger ones | Affine scores |
| StandardScaler | Centered variance blocks | Centering and scaling |
| GaussianNB, NearestCentroid | Grouped sums and Gaussian scatter | Gaussian scores or nearest center |
| KNeighborsClassifier, KNeighborsRegressor | Training matrix transpose | Striped neighbor ranking or distance slabs |
| Decision trees, random forests, gradient boosting | Feature binning | Batched tree traversal |
| KMeans | Seed distances and Lloyd assignment | Nearest center |
| DBSCAN, AgglomerativeClustering | Radius bitmap or pairwise distances | — |

Metal execution is hybrid. The CPU retains double-precision solves, gradient
and Hessian reductions, cluster updates, graph traversal, tree construction,
leaf values and final voting. Metal uses pairs of floats for sensitive sums.
Results can differ slightly in floating point, especially for ill-conditioned
data, nearly tied decisions or repeated PCA eigenvalues. Compare on a
validation split before switching. Single linkage on Metal needs quadratic
distance storage, so auto uses the linear-workspace CPU implementation
for very large inputs.

## Supported estimators

| Module under pyrust_ml | Estimators | Scope |
|---|---|---|
| preprocessing, decomposition | StandardScaler, PCA | Centered data, population variance, covariance PCA with integer component count |
| linear_model | LinearRegression, LogisticRegression | Single-target least squares, L2 logistic with a Newton solver |
| svm | LinearSVC | L2 squared hinge with a penalized intercept |
| naive_bayes | GaussianNB | Diagonal Gaussian likelihoods, binary NEON scoring |
| neighbors | NearestCentroid, KNeighborsClassifier, KNeighborsRegressor | Euclidean distance, uniform weights |
| tree | DecisionTreeClassifier, DecisionTreeRegressor | 128 equal-width bins, default depth 8 |
| ensemble | RandomForestClassifier, RandomForestRegressor | Bootstrap forests, default depth 8 |
| ensemble | GradientBoostingClassifier, GradientBoostingRegressor | Binary log loss or single-output squared error |
| cluster | KMeans, DBSCAN, AgglomerativeClustering | Single k-means++ start or supplied centers, Euclidean DBSCAN, single linkage |

## Data and compatibility

- Use a finite, dense, two-dimensional numeric array or pandas DataFrame.
  Impute missing values and encode categories before fitting. Pass a
  one-dimensional target. Preserve feature order at prediction time.
- For repeated fits, convert once with
  `np.ascontiguousarray(df.to_numpy(), dtype=np.float32)`. Inputs are
  converted to float32, so center large-offset measurements first if
  their small differences matter. Many reductions use double precision.
  Keep arrays unchanged while native work runs.
- These estimators implement a subset of the scikit-learn API. Their
  defaults, fitted attributes, stopping rules and predictions can differ.
  There is no sparse input, partial_fit, sample weighting or automatic
  fallback to a scikit-learn model. Check validation scores on your data.
- Multiclass linear classifiers use one-vs-rest. Newton fits support up
  to 1,024 features. PCA allocates quadratic storage and limits features
  to 16,384. Use it for tall tables. DBSCAN builds a bit graph for up to
  16,384 rows. Hierarchical clustering is quadratic in time. Histogram
  trees limit depth to 32. The Python pipeline supports sequential steps.
  For hyperparameter search, use scikit-learn's pipeline.
- This release targets standard CPython on Apple Silicon. Intel, Rosetta,
  Linux, Windows, PyPy and free-threaded Python builds are unsupported.

## New in v0.2.3

Metal KMeans can certify stable assignments for well-separated clusters.
After updating centers, it checks the distance from each point to its
assigned center. When the closest centers are more than three times the
largest radius apart, the triangle inequality rules out a label change.
A native verification pass computes the final inertia using the same
fused operations as Metal. Empty clusters, tiny separations and uncertain
cases use the normal assignment pass. The iteration count includes the
verified fixed point when another iteration would have run.

NearestCentroid combines binary class sums and counts in one kernel.
Binary classification can return indicator labels without an extra gather.
PCA has dedicated two-component kernels for 8 and 16 input features.
Large transforms with bounded coefficients avoid an extra result scan.
The Newton solvers for logistic regression and linear SVM reuse widened
rows for the same two feature widths.

For repeated small requests, group rows with `plan.batch`. Each result
preserves its input row order. This requires all requests to be available
together. See the [resident and batch measurements](benchmarks/RESIDENT.md)
for separate timing of the 20 cases where v0.2.2 lost to scikit-learn.

## PyRust Array

Compile a fitted pipeline once for repeated inference. The example uses
the training and test arrays from the quick start.

```python
import pyrust_array as pa
from pyrust_ml.pipeline import make_pipeline
from pyrust_ml import StandardScaler, PCA, LogisticRegression

pipe = make_pipeline(StandardScaler(), PCA(4), LogisticRegression())
pipe.fit(X[:8000], y[:8000])
plan = pa.compile(pipe, device="auto")
labels = plan(X[8000:]).numpy()
future = plan.submit(X[8000:])
assert (future.result() == labels).all()
```

The compiled CPU path works in small tiles. Metal can run the three stages
in one command with reusable fitted parameters. Both return NumPy results
on demand. Recompile after refitting. See the [array guide](ARRAY.md) for
memory ownership, supported operations, precision and device selection.
The [pipeline measurements](benchmarks/ARRAY.md) separate resident inputs
from calls that copy data on every invocation.

## Performance

The runtime overlaps input checks with GPU execution for transforms,
linear scoring, tree traversal and KNN storage. PCA, StandardScaler and tall least squares
can compute the column means on CPU while Metal accumulates cross-products.
The centered calculation runs when large offsets would make the correction
unreliable. See the [per-operation changes from v0.2.2](benchmarks/METAL.md).

Metal results from 4 KiB through 8 MiB can use shared storage directly.
NumPy keeps the buffer alive even when a slice is the only remaining view.
The pool holds up to four idle result buffers plus two scratch sets of
four buffers. Each cached buffer is limited to 8 MiB. The bridge polls a
shared event for up to 350 microseconds after submission and blocks for
longer jobs. Output is ready when the call returns.

For a small batch, submitting a single command and waiting for the GPU
can cost more than computing the entire result on the CPU. Use auto for
mixed workloads. Use explicit Metal to measure the hybrid GPU path, including
copying and synchronization. Metal never silently switches to CPU mode.

See the [paired benchmark](benchmarks/RESULTS.md) for fit times, inference
times and quality. Speed depends on data and hardware. Measurements use
contiguous arrays. CSV loading and DataFrame conversion are separate costs.

## Source build

Install the Xcode Command Line Tools, then run `python -m pip install .`
from this checkout. Cython and setuptools are isolated build dependencies.
See [CONTRIBUTING.md](CONTRIBUTING.md) for tests and a kernel overview.
Licensed under [MIT](LICENSE).
