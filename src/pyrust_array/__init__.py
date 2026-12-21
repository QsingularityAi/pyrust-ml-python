"""PyRust Array for Apple Silicon."""

import operator
from functools import partial
import numpy as np
from ._array import (
    Array as Array,
    array as array,
    asarray,
    empty,
    execution as execution,
    node,
)
from ._plan import compile as compile

float32 = np.float32
float64 = np.float64


def _fill(value, shape, dtype=np.float32, *, device=None):
    out = empty(shape, dtype, device=device)
    out.numpy().fill(value)
    return out


zeros = partial(_fill, 0)
ones = partial(_fill, 1)


def arange(*args, device=None, **kwargs):
    return array(np.arange(*args, **kwargs), device=device)


def randn(*shape, dtype=float32, device=None, seed=None):
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return array(
        np.random.default_rng(seed).standard_normal(shape, dtype=dtype), device=device
    )


def from_dlpack(x):
    return asarray(np.from_dlpack(x))


def reshape(x, shape):
    return asarray(x).reshape(shape)


def transpose(x, axes=None):
    return asarray(x).transpose(axes)


def slice(x, key):
    return asarray(x)[key]


def concatenate(xs, axis=0):
    return node(lambda *a: np.concatenate(a, axis=axis), *xs)


def broadcast(x, shape):
    return Array(np.broadcast_to(np.asarray(x), shape))


def evaluate(x):
    return asarray(x).numpy() if not isinstance(x, Array) else x.numpy()


def synchronize(x):
    return x.result() if hasattr(x, "result") else evaluate(x)


def to_device(x, device):
    return asarray(x, device=device)


def _install():
    for name, op in zip(
        ("add", "subtract", "multiply", "divide", "power", "matmul"),
        ("add", "sub", "mul", "truediv", "pow", "matmul"),
    ):
        func = partial(node, getattr(np, name))
        globals()[name] = func
        setattr(Array, f"__{op}__", lambda x, y, f=func: f(x, y))
        setattr(Array, f"__r{op}__", lambda x, y, f=func: f(y, x))
    for name in ("sum", "mean", "var", "std", "min", "max", "argmin", "argmax"):

        def reduction(x, axis=None, _fn=getattr(np, name), **kwargs):
            return node(_fn, x, axis=axis, **kwargs)

        globals()[name] = reduction
        setattr(Array, name, reduction)


_install()
variance = globals()["var"]
Array.variance = Array.var
dot = partial(node, np.dot)
solve = partial(node, np.linalg.solve)


def svd(x, **kwargs):
    result = np.linalg.svd(np.asarray(x), **kwargs)
    return tuple(map(asarray, result)) if isinstance(result, tuple) else asarray(result)


def eigh(x):
    return tuple(map(asarray, np.linalg.eigh(np.asarray(x))))


def sigmoid(x):
    return node(
        lambda a: np.exp(
            -np.logaddexp(0.0, np.negative(a, dtype=np.result_type(a, np.float32)))
        ),
        x,
    )


def softmax(x, axis=-1):
    def apply(a):
        ex = np.exp(a - np.max(a, axis=axis, keepdims=True))
        return ex / ex.sum(axis=axis, keepdims=True)

    return node(apply, x)


def topk(x, k, axis=-1):
    a = np.asarray(x)
    k = operator.index(k)
    if not 0 < k <= a.shape[axis]:
        raise ValueError("Invalid k")
    indices = np.flip(a.argsort(axis=axis), axis=axis).take(range(k), axis=axis)
    return asarray(np.take_along_axis(a, indices, axis=axis)), asarray(indices)


def euclidean(x, y, axis=-1):
    return node(lambda a, b: np.linalg.norm(a - b, axis=axis), x, y)


def cosine(x, y, axis=-1):
    return node(
        lambda a, b: (
            (a * b).sum(axis=axis)
            / (np.linalg.norm(a, axis=axis) * np.linalg.norm(b, axis=axis))
        ),
        x,
        y,
    )


def pairwise_distance(x, y=None):
    def distances(a, b):
        a, b = a.astype(float), b.astype(float)
        return np.sqrt(
            np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * (a @ b.T), 0)
        )

    return node(distances, x, x if y is None else y)
