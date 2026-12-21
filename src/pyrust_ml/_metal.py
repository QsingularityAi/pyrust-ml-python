"""Internal Metal operations. No GPU initialization on import."""

import ctypes as ct
import math
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from . import _native

_lock = Lock()
_empty = np.zeros(4, np.uint32)
_limit = 512 << 20


class MetalError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _library():
    with _lock:
        lib = ct.CDLL(_native.__file__)
        lib.pm_init.argtypes = [ct.c_char_p, ct.c_char_p]
        lib.pm_run.argtypes = [
            ct.c_char_p,
            ct.c_uint,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_void_p,
            ct.c_char_p,
        ]
        msg = ct.create_string_buffer(2048)
        shader = Path(__file__).with_name("kernels") / "compute.metal"
        if not lib.pm_init(shader.read_bytes(), msg):
            return None, msg.value.decode()
        return lib, ""


def metal_available():
    return _library()[0] is not None


def _run(
    name, x, shape, dtype, y=_empty, z=_empty, *, m=0, k=0, block=0, mode=0, lanes=1
):
    lib, error = _library()
    if not lib:
        raise MetalError(error)
    x, y, z = (np.ascontiguousarray(a) for a in (x, y, z))
    count = math.prod(shape)
    threads = count // lanes
    if (
        x.dtype != np.float32
        or x.ndim != 2
        or not 0 < threads < 2**31
        or count % lanes
        or min(x.size, y.size, z.size) == 0
    ):
        raise ValueError("Invalid Metal buffers")
    if x.nbytes + y.nbytes + z.nbytes + count * np.dtype(dtype).itemsize > _limit:
        raise MetalError("Metal dispatch exceeds 512 MiB buffer budget")
    out = np.empty(shape, dtype)
    arrays = (x, y, z, out)
    ptrs = (ct.c_void_p * 4)(*(a.ctypes.data for a in arrays))
    sizes = (ct.c_size_t * 4)(*(a.nbytes for a in arrays))
    params = (ct.c_uint * 8)(*x.shape, m, k, block, mode, 0, 0)
    msg = ct.create_string_buffer(2048)
    if not lib.pm_run(name.encode(), threads, params, ptrs, sizes, msg):
        raise MetalError(msg.value.decode())
    return out


def _split(a):
    a = np.asarray(a, np.float64)
    high = a.astype(np.float32)
    if not np.isfinite(high).all():
        raise MetalError("Parameters outside Metal numeric range")
    return np.stack((high, (a - high).astype(np.float32)), axis=-1)


def _join(a):
    v = a[..., 0].astype(float) + a[..., 1]
    if not np.isfinite(v).all():
        raise MetalError("Nonfinite Metal reduction")
    return v


def assign(x, centers):
    if centers.ndim != 2 or centers.shape[1] != x.shape[1] or not len(centers):
        raise ValueError("Invalid centers")
    out = _run(
        "nearest",
        x,
        (len(x), 2),
        np.uint32,
        np.asarray(centers, np.float32),
        m=len(centers),
        lanes=2,
    )
    return out[:, 0].copy(), out[:, 1].view(np.float32).copy()


def density(x, eps, minimum):
    n = len(x)
    if n > 16384:
        raise ValueError("DBSCAN supports at most 16384 rows")
    words = (n + 31) // 32
    graph = _run(
        "graph",
        x,
        (n, words),
        np.uint32,
        np.array([np.float32(eps) ** 2], np.float32),
        m=words,
    )
    return _native.density(x, eps, minimum, graph)


def spanning(x):
    return _native.spanning(x, _run("pairwise", x, (len(x), len(x)), np.float32))


def store(x):
    return _run("transpose_rows", x, x.shape[::-1], np.float32).T


def topk(x, train, k):
    n, d = x.shape
    m = len(train)
    if not 0 < k <= m or train.shape != (m, d):
        raise ValueError("Invalid neighbors or features")
    if k > 16:
        batch = max(1, (1 << 22) // m)
        train = np.ascontiguousarray(train, dtype=np.float32)
        if n * k >= 2**31:
            raise ValueError("Invalid KNN dimensions")
        out = np.empty((n, k), np.uint32)
        for i in range(0, n, batch):
            q = x[i : i + batch]
            slab = _run("distance_slab", q, (len(q), m), np.float32, train, m=m)
            out[i : i + batch] = np.argsort(slab, axis=1, kind="stable")[:, :k]
        return out
    stripes = min(m, 128, max(1, 65536 // n), max(1, 2**21 // (n * k)))
    buf = _run(
        "rank_stripe",
        x,
        (n, stripes, k, 2),
        np.uint32,
        np.asarray(train.T, np.float32),
        m=m,
        k=k,
        block=stripes,
        lanes=2 * k,
    )
    return _native.merge_stripes(buf, m)


def bin_features(x, cuts):
    if cuts.shape != (x.shape[1], 127):
        raise ValueError("Invalid cut points")
    return _run("binning", x, x.shape, np.uint8, np.asarray(cuts, np.float32))


def walks(x, trees):
    if not trees or any(t.ndim != 2 or t.shape[1] != 4 or not len(t) for t in trees):
        raise ValueError("Invalid trees")
    if max(map(len, trees)) >= 2**24:
        raise MetalError("Tree offsets exceed float32 integer precision")
    bounds = np.cumsum([0] + list(map(len, trees)), dtype=np.uint32)
    nodes = np.concatenate(trees)
    ids = _run(
        "traverse", x, (len(trees), len(x)), np.uint32, nodes.astype(np.float32), bounds
    )
    if ids.max() >= len(nodes):
        raise ValueError("Invalid tree traversal")
    return nodes[ids, 1]


def _partials(x, width, mode, mean=None, ids=_empty):
    n, d = x.shape
    block = max(128, (n * width + 2**22 - 1) // 2**22)
    parts = (n + block - 1) // block
    if width > 2**24 or block > 2**30:
        raise MetalError("Reduction exceeds Metal workspace")
    if mode >= 2 and (ids.shape != (n,) or ids.dtype != np.uint32):
        raise ValueError("Invalid class ids")
    if mode != 2 and np.size(mean) != (d if mode == 0 else width):
        raise ValueError("Invalid centers")
    a = _run(
        "partials",
        x,
        (parts, width, 2),
        np.float32,
        _empty if mean is None else _split(mean),
        ids,
        m=width,
        mode=mode,
        block=block,
        lanes=2,
    )
    return _join(a).sum(axis=0)


def stats(x, cov):
    _native.check(x)
    n, d = x.shape
    if cov and d > 16384:
        raise ValueError("Covariance is limited to 16384 features")
    mean = x.mean(axis=0, dtype=float)
    if cov:
        return np.concatenate((mean, _partials(x, d * d, 0, mean)))
    var = _partials(x, d, 1, mean) / n
    return np.concatenate((mean, np.where(var > 0, np.sqrt(var), 1.0), var))


def grouped(x, ids, k):
    n, d = x.shape
    if not 0 < k <= n or k * d > 16777216 or ids.max() >= k:
        raise ValueError("Invalid group dimensions")
    count = np.bincount(ids, minlength=k)
    sums = _partials(x, k * d, 2, ids=ids).reshape(k, d)
    mean = sums / np.maximum(count[:, None], 1)
    scatter = _partials(x, k * d, 3, mean, ids).reshape(k, d)
    return mean, scatter, count.astype(float)


def centers(x, ids, k):
    count = np.bincount(ids, minlength=k)
    sums = _partials(x, k * x.shape[1], 2, ids=ids).reshape(k, -1)
    return (sums / np.maximum(count[:, None], 1)).astype(np.float32), count.astype(
        np.uint32
    )


def transform(x, mean, scale, weights):
    _native.check(x)
    n, d = x.shape
    if mean.shape != (d,):
        raise ValueError("Invalid mean")
    if scale is not None and scale.shape == (d,):
        out = _run(
            "normalize", x, x.shape, np.float32, _split(mean), _split(1.0 / scale)
        )
    elif weights is not None and weights.shape == (len(weights), d):
        out = _run(
            "project",
            x,
            (n, len(weights)),
            np.float32,
            _split(mean),
            np.asarray(weights, np.float32),
            m=len(weights),
        )
    else:
        raise ValueError("Invalid transform")
    if not np.isfinite(out).all():
        raise MetalError("Nonfinite Metal output")
    return out


def linear(x, w, b, check=True):
    if check:
        _native.check(x)
    k = 1 if w.ndim == 1 else len(w)
    if w.size != x.shape[1] * k or np.size(b) != k:
        raise ValueError("Invalid coefficients")
    v = _join(
        _run(
            "affine", x, (len(x), k, 2), np.float32, _split(w), _split(b), m=k, lanes=2
        )
    )
    return v[:, 0] if w.ndim == 1 else v


def loss(x, y, w, buf, hinge, derivatives):
    logits = linear(x, w[:-1], w[-1], False)
    return _native.loss(x, y, w, buf, hinge, derivatives, logits)


def gaussian(x, mean, precision, prior):
    k = len(prior)
    if mean.shape != (k, x.shape[1]) or precision.shape != mean.shape:
        raise ValueError("Invalid Gaussian parameters")
    params = _split(np.stack((mean, precision)))
    return _join(
        _run(
            "gaussian",
            x,
            (len(x), k, 2),
            np.float32,
            params,
            _split(prior),
            m=k,
            lanes=2,
        )
    )


def bayes(x, p, k):
    if p.shape != (k * (1 + 2 * x.shape[1]),):
        raise ValueError("Invalid Gaussian parameters")
    means, precision = p[k:].reshape(2, k, -1)
    scores = gaussian(x, means, precision, p[:k])
    ids = scores.argmax(axis=1)
    if k > 1:
        top = np.partition(scores, -2, axis=1)[:, -2:]
        close = top[:, 1] - top[:, 0] <= 1e-9 * (1 + np.abs(top).max(axis=1))
        if close.any():
            ids[close] = _native.bayes(x[close], p, k)
    return ids
