# PyRust ML for Python

Train tabular models on an Apple Silicon Mac from a Python script, Conda
environment or Jupyter notebook. This is the native Python companion to
[PyRust ML](https://github.com/QsingularityAi/pyrust-ml). It runs locally on
the ARM64 CPU with NumPy, compiled PyRust kernels, NEON and Apple libdispatch.
It needs no Node.js, browser, cloud service or GPU. Use standard CPython
3.11–3.14 on arm64 macOS 12 or newer.

[Notebook](examples/tabular.ipynb) · [Benchmarks and accuracy](benchmarks/RESULTS.md) · [Downloads](https://github.com/QsingularityAi/pyrust-ml-python/releases/tag/v0.1.0) · [Contributing](CONTRIBUTING.md)

## Install in an active Conda environment

Check that Python reports arm64. The pinned requirements file selects a
GitHub wheel for your Python version. pip installs NumPy if needed.
The package is distributed via GitHub Releases.

```sh
python -c "import platform; print(platform.machine())"
python -m pip install -r https://raw.githubusercontent.com/QsingularityAi/pyrust-ml-python/v0.1.0/install.txt
python -c "import pyrust_ml; print(pyrust_ml.__version__)"
```

In an existing notebook, use the following cell and restart the kernel
if you already imported an older version.

```python
%pip install -r https://raw.githubusercontent.com/QsingularityAi/pyrust-ml-python/v0.1.0/install.txt
```

## Start a new notebook environment

```sh
conda create -n pyrust-ml python=3.13 pip numpy pandas jupyterlab ipykernel -y
conda activate pyrust-ml
python -m pip install -r https://raw.githubusercontent.com/QsingularityAi/pyrust-ml-python/v0.1.0/install.txt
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

## Performance

See the [paired benchmark](benchmarks/RESULTS.md) for fit times, inference
times and quality. Speed depends on data and hardware. Measurements use
contiguous arrays. CSV loading and DataFrame conversion are separate costs.

## Source build

Install the Xcode Command Line Tools, then run `python -m pip install .`
from this checkout. Cython and setuptools are isolated build dependencies.
See [CONTRIBUTING.md](CONTRIBUTING.md) for tests and a kernel overview.
Licensed under [MIT](LICENSE).
