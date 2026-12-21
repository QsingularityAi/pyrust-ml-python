"""Lazy numerical nodes, shared memory ownership and execution contexts."""

import math
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from threading import Lock

import numpy as np
from pyrust_ml import _metal, _native

_device = ContextVar("array_device", default="auto")
_workers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pyrust")
_ops = (np.add, np.subtract, np.multiply, np.divide)


def device_name(value):
    value = _device.get() if value is None else value
    if value not in ("cpu", "metal", "auto"):
        raise ValueError("Expected auto, cpu or metal")
    return value


def upload(a):
    if not _metal.metal_available():
        raise _metal.MetalError("Metal unavailable")
    a = np.ascontiguousarray(a)
    owner = _native.upload(a.view(np.uint8).reshape(-1))
    return np.frombuffer(owner, a.dtype, count=a.size).reshape(a.shape), owner


class Array:
    """An ndarray view or a deferred expression evaluated once on demand."""

    __array_priority__ = 1000
    _pyrust_array = True

    def __init__(self, data=None, *, op=None, args=(), device=None, owner=None):
        self._data = data
        self._owner = owner
        self._op = op
        self._args = args
        self._target = device_name(device)
        self._lock = Lock()
        self._steps = ()
        self.backend = (
            None if data is None else ("metal" if owner is not None else "cpu")
        )

    def numpy(self):
        if self._data is None:
            with self._lock:
                if self._data is None:
                    result, backend = self._compute()
                    self.backend = backend
                    self._data = np.asarray(result)
                    self._op, self._args, self._steps = None, (), ()
        return self._data

    def _compute(self):
        if self._steps:
            from ._plan import Plan

            steps, method = self._steps
            from pyrust_ml import PCA, StandardScaler

            if (
                method != "transform"
                and len(getattr(steps[-1], "classes_", ())) <= 2
                and [type(s) for s in steps[:-1]]
                in ([], [StandardScaler], [PCA], [StandardScaler, PCA])
                and steps[0].n_features_in_ <= 1024
            ):
                return Plan(steps, self._target, True, method)._run(self._args[0])
            x = self._args[0].numpy()
            for stage in steps[:-1]:
                x = stage.transform(x)
            result = getattr(steps[-1], method)(x)
            return result, steps[-1].predict_backend_
        if self._op in _ops:
            return self._binary()
        return self._op(
            *(a.numpy() if isinstance(a, Array) else a for a in self._args)
        ), "cpu"

    def _binary(self):
        left, right = self._args
        op = _ops.index(self._op)
        # Only elide a subtraction if its output shape and dtype are unchanged.
        if op == 3 and isinstance(left, Array) and left._target == self._target:
            with left._lock:
                pair = left._args if left._op is np.subtract else None
            if pair:
                base, mean = pair
                fused = self._kernel(base, mean, right, 4)
                if fused is not None:
                    return fused
        value = self._kernel(left, right, right, op)
        if value is not None:
            return value
        return self._op(
            *[a.numpy() if isinstance(a, Array) else a for a in self._args]
        ), "cpu"

    def _kernel(self, a, b, c, op):
        if not all(isinstance(v, Array) for v in (a, b, c)):
            return None
        x, y, z = (v.numpy() for v in (a, b, c))
        if (
            not x.size
            or x.ndim == 0
            or x.size >= 2**31
            or not all(
                v.dtype == np.float32 and v.flags.c_contiguous and v.flags.aligned
                for v in (x, y, z)
            )
            or y.shape != z.shape
            or y.shape not in (x.shape, x.shape[-1:])
        ):
            return None
        mat = x.reshape(-1, y.size)
        if self._target == "metal" or (self._target == "auto" and a._owner is not None):
            out = _metal._run(
                "array_binary",
                mat,
                x.shape,
                np.float32,
                y,
                z,
                m=y.size,
                mode=op,
                bindings=(a._owner, b._owner, c._owner),
            )
            return out, "metal"
        return _native.elementwise(mat, y.ravel(), z.ravel(), op).reshape(
            x.shape
        ), "cpu"

    def _stage(self, model, method):
        source, steps = (
            (self._args[0], self._steps[0])
            if self._steps and self._steps[1] == "transform"
            else (self, ())
        )
        target = _device.get()
        result = Array(
            args=(source,), device=self._target if target == "auto" else target
        )
        result._steps = (steps + (model,), method)
        return result

    @property
    def device(self):
        return "metal" if self._owner is not None else "cpu"

    @property
    def offset(self):
        a = root = self.numpy()
        while isinstance(root.base, np.ndarray):
            root = root.base
        return a.ctypes.data - root.ctypes.data

    @property
    def shape(self):
        return self.numpy().shape

    @property
    def strides(self):
        return self.numpy().strides

    @property
    def dtype(self):
        return self.numpy().dtype

    @property
    def ndim(self):
        return self.numpy().ndim

    @property
    def size(self):
        return self.numpy().size

    @property
    def nbytes(self):
        return self.numpy().nbytes

    @property
    def T(self):
        return self.transpose()

    def __len__(self):
        return len(self.numpy())

    def __array__(self, dtype=None, copy=None):
        a = self.numpy()
        if dtype is not None and np.dtype(dtype) != a.dtype:
            if copy is False:
                raise ValueError("Conversion requires a copy")
            return a.astype(dtype)
        return a.copy() if copy else a

    def __dlpack__(self, *args, **kwargs):
        return self.numpy().__dlpack__(*args, **kwargs)

    def __dlpack_device__(self):
        return self.numpy().__dlpack_device__()

    def __getitem__(self, key):
        return asarray(self.numpy()[key], device="cpu")

    def __setitem__(self, key, value):
        self.numpy()[key] = value

    def reshape(self, *shape):
        return Array(self.numpy().reshape(*shape), device=self._target)

    def transpose(self, *axes):
        return Array(self.numpy().transpose(*axes), device=self._target)

    def to_device(self, device):
        return asarray(self, device=device)

    def submit(self):
        return _workers.submit(copy_context().run, self.numpy)


def asarray(x, dtype=None, *, device=None):
    target = device_name(device)
    if isinstance(x, Array):
        if (dtype is None or np.dtype(dtype) == x.dtype) and (
            device is None
            or target == x._target
            and (target != "metal" or x.device == "metal")
        ):
            return x
        x = x.numpy()
    a = np.asarray(x, dtype=dtype)
    if a.dtype.kind not in "buifcUS":
        raise TypeError("Unsupported array dtype")
    if target == "metal" and a.size:
        view, owner = upload(a)
        return Array(view.reshape(a.shape), owner=owner, device=target)
    return Array(a, device=target)


def empty(shape, dtype=np.float32, *, device=None):
    import operator

    dims = (
        tuple(map(operator.index, shape))
        if np.ndim(shape)
        else (operator.index(shape),)
    )
    dt = np.dtype(dtype)
    if dt.kind not in "buifc" or any(i < 0 for i in dims):
        raise ValueError("Invalid shape or dtype")
    n = math.prod(dims)
    storage = _native.ArrayStorage(n * dt.itemsize)
    return asarray(np.frombuffer(storage, dt, count=n).reshape(dims), device=device)


def array(x, dtype=None, *, device=None):
    a = np.asarray(x, dtype=dtype)
    if device_name(device) == "metal":
        return asarray(a, device="metal")
    out = empty(a.shape, a.dtype, device=device)
    out.numpy()[...] = a
    return out


def node(fn, *args, **kwargs):
    target = _device.get()
    if target == "auto" and any(
        isinstance(x, Array) and x._target == "metal" for x in args
    ):
        target = "metal"
    args = tuple(
        asarray(x, device="cpu") if isinstance(x, (list, tuple, np.ndarray)) else x
        for x in args
    )
    if kwargs:
        from functools import partial

        fn = partial(fn, **kwargs)
    return Array(op=fn, args=args, device=target)


class execution:
    def __init__(self, device="auto"):
        self.device = device_name(device)

    def __enter__(self):
        self.token = _device.set(self.device)
        return self

    def __exit__(self, *exc):
        _device.reset(self.token)

    def asarray(self, x, dtype=None):
        return asarray(x, dtype, device=self.device)
