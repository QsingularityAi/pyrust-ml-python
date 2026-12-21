"""Compile fitted PyRust ML pipelines into reusable inference plans."""

from collections import OrderedDict
from threading import Lock
from time import perf_counter_ns
import numpy as np
from pyrust_ml import (
    StandardScaler,
    PCA,
    LinearRegression,
    LogisticRegression,
    LinearSVC,
    _native,
    _metal,
)
from ._array import Array, asarray, device_name, execution, upload


class _Inference:
    def _validate_columns(self, x):
        if (
            self._columns is not None
            and hasattr(x, "columns")
            and not np.array_equal(self._columns, x.columns)
        ):
            raise ValueError("Feature names and order must match training")

    def __call__(self, x):
        self._validate_columns(x)
        source = x if isinstance(x, Array) else asarray(x, device="cpu")
        return _Prediction(self, source)

    def submit(self, x):
        return self(x).submit()

    def batch(self, inputs):
        groups = []
        for a in inputs:
            self._validate_columns(a)
            groups.append(np.asarray(a))
        if not groups:
            return []
        indices = np.cumsum([len(a) for a in groups[:-1]])
        return [
            Array(a) for a in np.split(self(np.concatenate(groups)).numpy(), indices)
        ]


class Plan(_Inference):
    """Immutable parameter snapshot with per-shape CPU/Metal measurements."""

    def __init__(self, steps, device, strict, method):
        self.device = device_name(device)
        self.method = method
        self.strict = strict
        self._lock = Lock()
        self._buffers = None
        self.timings = OrderedDict()
        self._cpu_only = False
        self.last_backend = None
        layers = list(steps)
        self._columns = getattr(layers[0], "feature_names_in_", None)
        if self._columns is not None:
            self._columns = self._columns.copy()
        model = layers.pop()
        scaler = layers.pop(0) if layers and type(layers[0]) is StandardScaler else None
        pca = layers.pop(0) if layers and type(layers[0]) is PCA else None
        if layers or type(model) not in (
            LinearRegression,
            LogisticRegression,
            LinearSVC,
        ):
            raise TypeError(
                "Expected optional StandardScaler, optional PCA, then a PyRust linear model"
            )
        if method not in (
            "predict",
            "predict_proba",
            "decision_function",
        ) or not hasattr(model, method):
            raise ValueError("Unsupported output method")
        self.classes = (
            None
            if type(model) is LinearRegression
            else np.array(model.classes_, copy=True)
        )
        if self.classes is not None and len(self.classes) != 2:
            raise ValueError("Expected binary classifier")
        w = np.array(model.coef_, dtype=float, copy=True).ravel()
        bias = float(np.asarray(model.intercept_).item())
        k = len(w)
        d = pca.components_.shape[1] if pca else k
        if not 0 < k <= d <= 1024:
            raise ValueError("Expected 1 to 1024 features")
        mean = np.asarray(scaler.mean_, float) if scaler else np.zeros(d)
        scale = np.asarray(scaler.scale_, float) if scaler else np.ones(d)
        center = np.asarray(pca.mean_, float) if pca else np.zeros(d)
        basis = (
            np.array(pca.components_, np.float32, copy=True)
            if pca
            else np.zeros(1, np.float32)
        )
        if (
            any(t.shape != (d,) for t in (mean, scale, center))
            or (pca and basis.shape != (k, d))
            or np.any(scale <= 0)
        ):
            raise ValueError("Incompatible fitted parameters")
        mode = int(scaler is not None) + 2 * int(pca is not None)
        if not strict:
            if pca:
                w = basis.T @ w
                bias -= center @ w
            w /= scale
            bias -= mean @ w
            k, mode, basis = d, 0, np.zeros(1, np.float32)
        self._params = np.concatenate((mean, scale, center, w, [bias]))
        self._basis = basis.ravel()
        if not np.isfinite(self._params).all() or not np.isfinite(basis).all():
            raise ValueError("Nonfinite parameters")
        self.d, self.k, self.mode = d, k, mode

    def _metal_score(self, x, owner):
        with self._lock:
            if self._buffers is None:
                params = self._params.copy()
                params[self.d : 2 * self.d] **= -1
                self._buffers = upload(_metal._split(params)), upload(self._basis)
            (y, yo), (z, zo) = self._buffers
        if (
            not 0 < self.k <= self.d <= 1024
            or self.mode not in range(4)
            or y.size != 2 * (3 * self.d + self.k + 1)
            or z.size != (self.d * self.k if self.mode & 2 else 1)
            or (not self.mode & 2 and self.d != self.k)
        ):
            raise ValueError("Inconsistent Metal plan dimensions")
        pairs = _metal._run(
            "array_chain",
            x,
            (len(x), 2),
            np.float32,
            y,
            z,
            k=self.k,
            mode=self.mode,
            lanes=2,
            check=True,
            bindings=(owner, yo, zo),
        )
        return _metal._join(pairs)

    def _run(self, source):
        raw = source.numpy()
        if raw.dtype.kind not in "fiub":
            raise ValueError("Expected real numeric features")
        x = np.require(raw, dtype=np.float32, requirements=["C", "A"])
        if x.ndim != 2 or x.shape[1] != self.d or not len(x) or x.size >= 2**31:
            raise ValueError("Invalid feature matrix")
        owner = source._owner if x is raw else None
        key = (x.shape, owner is not None)
        tune = (
            self.device == "auto"
            and not self._cpu_only
            and x.size * (self.k if self.mode & 2 else 1) >= 1000000
            and x.nbytes <= 256 << 20
            and _metal.metal_available()
        )
        backend = self.device
        if tune:
            with self._lock:
                if key not in self.timings and len(self.timings) >= 32:
                    self.timings.popitem(last=False)
                samples = self.timings.setdefault(key, {"cpu": [], "metal": []})
                cpu, gpu = samples.values()
                if len(cpu) + len(gpu) < 8:
                    backend = (
                        "metal"
                        if len(gpu) < len(cpu)
                        or (owner is not None and len(cpu) == len(gpu))
                        else "cpu"
                    )
                else:
                    backend = min(samples, key=lambda b: sorted(samples[b][1:])[1])
        elif backend == "auto":
            backend = "cpu"
        start = perf_counter_ns()
        if backend == "metal":
            try:
                scores = self._metal_score(x, owner)
            except _metal.MetalError:
                if self.device != "auto":
                    raise
                self._cpu_only = True
                backend = "cpu"
        if backend == "cpu":
            scores = _native.chain(x, self._params, self._basis, self.k, self.mode)
        if tune:
            with self._lock:
                if len(samples[backend]) < 4:
                    samples[backend].append(perf_counter_ns() - start)
        self.last_backend = backend
        if self.method == "predict_proba":
            scores = np.exp(-np.logaddexp(0.0, -scores))
            scores = np.column_stack((1 - scores, scores))
        elif self.method == "predict" and self.classes is not None:
            scores = self.classes[(scores > 0).astype(int)]
        return scores, backend


class EstimatorPlan(_Inference):
    """Snapshot a standalone estimator and coalesce rows before dispatch."""

    def __init__(self, model, device, method):
        from copy import deepcopy

        self.device = device
        self.method = method
        self._model = deepcopy(model)
        self._model.backend = device
        self._columns = getattr(self._model, "feature_names_in_", None)
        self.last_backend = None

    def _run(self, source):
        out = getattr(self._model, self.method)(source.numpy())
        self.last_backend = self._model.predict_backend_
        return out, self.last_backend


class _Prediction(Array):
    def __init__(self, plan, source):
        super().__init__(op=plan, args=(source,), device=plan.device)

    def _compute(self):
        return self._op._run(self._args[0])


def compile(pipeline, *, device=None, strict=True, method="predict"):
    """Snapshot a fitted estimator or build a lazy expression callable."""
    target = device_name(device)
    if callable(pipeline) and not hasattr(pipeline, "steps"):

        def expression(*args):
            with execution(target):
                return asarray(pipeline(*(asarray(a) for a in args)))

        return expression
    steps = (
        [step for _, step in pipeline.steps]
        if hasattr(pipeline, "steps")
        else [pipeline]
    )
    if len(steps) == 1:
        from pyrust_ml import (
            GaussianNB,
            DecisionTreeClassifier,
            DecisionTreeRegressor,
            RandomForestClassifier,
            RandomForestRegressor,
            GradientBoostingClassifier,
            GradientBoostingRegressor,
            KNeighborsClassifier,
            KNeighborsRegressor,
            NearestCentroid,
            KMeans,
        )

        model = steps[0]
        if type(model) in (PCA, StandardScaler):
            if method not in ("predict", "transform"):
                raise ValueError("Expected transform")
            method = "transform"
        if type(model) in (
            PCA,
            StandardScaler,
            GaussianNB,
            DecisionTreeClassifier,
            DecisionTreeRegressor,
            RandomForestClassifier,
            RandomForestRegressor,
            GradientBoostingClassifier,
            GradientBoostingRegressor,
            KNeighborsClassifier,
            KNeighborsRegressor,
            NearestCentroid,
            KMeans,
        ):
            if not hasattr(model, "n_features_in_"):
                raise ValueError("Call fit before compiling")
            if method not in (
                "transform",
                "predict",
                "predict_proba",
                "decision_function",
            ) or not hasattr(model, method):
                raise ValueError("Unsupported inference method")
            return EstimatorPlan(model, target, method)
    return Plan(steps, target, strict, method)
