"""Repeat short calls separately, leaving the original paired run unchanged."""

import json
from array_runtime import ROOT, measure
from compare import cases, compare

rows = []


def profile(name, n, key, estimator, x, y, q, transform, times):
    from statistics import median

    for i, op in enumerate(("fit", "transform" if transform else "predict")):
        if (i and not len(q)) or median(t[i] for t in times) >= 10:
            continue
        fn = getattr(estimator, op)
        args = (q,) if i else (x, y)
        rows.append(
            dict(name=name, n=n, key=key, operation=op, **measure(lambda: fn(*args)))
        )


if __name__ == "__main__":
    for large in (False, True):
        for cls, ref in cases():
            compare(cls, ref, large, profile)
            print(cls.__name__, large, len(rows), flush=True)
            (ROOT / "short_calls.json").write_text(json.dumps(rows, indent=2) + "\n")
