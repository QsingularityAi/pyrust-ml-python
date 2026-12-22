"""Compare two installed builds on held-out rows from local sklearn datasets.

Run once with v0.2.3 and a temporary .npz path, then with v0.2.4 and
the same path. Use the same versions of NumPy and sklearn for both runs.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import sklearn
from sklearn.datasets import load_digits, load_iris, load_wine
from sklearn.model_selection import train_test_split
import pyrust_ml as pm


def evaluate():
    values = {}
    for name, load in [
        ("iris", load_iris),
        ("wine", load_wine),
        ("digits", load_digits),
    ]:
        features, labels = load(return_X_y=True)
        x, q, y, target = train_test_split(
            features, labels, test_size=0.25, random_state=301, stratify=labels
        )
        mu = x.mean(axis=0)
        sigma = x.std(axis=0)
        sigma[sigma == 0] = 1
        x, q = [np.ascontiguousarray((a - mu) / sigma, np.float32) for a in (x, q)]
        # Include both binary and multiclass encodings. The class indicator
        # uses only training labels to choose a class.
        positive = y.min()
        for cls in (
            pm.NearestCentroid,
            pm.GaussianNB,
            pm.LogisticRegression,
            pm.LinearSVC,
        ):
            for binary in (True, False):
                key = f"{name}/{cls.__name__}/" + ("binary" if binary else "multiclass")
                model = cls(backend="metal").fit(x, y == positive if binary else y)
                values[key] = model.predict(q)
                assert model.fit_backend_ == model.predict_backend_ == "metal"
                values[key + "/truth"] = target == positive if binary else target
        init = np.stack([x[y == c][0] for c in np.unique(y)])
        model = pm.KMeans(len(init), init=init, backend="metal").fit(x)
        values[name + "/KMeans/labels"] = model.predict(q)
        values[name + "/KMeans/train"] = model.labels_
        values[name + "/KMeans/centers"] = model.cluster_centers_
        values[name + "/KMeans/inertia"] = np.asarray(model.inertia_)
        values[name + "/KMeans/iterations"] = np.asarray(model.n_iter_)
        assert model.fit_backend_ == model.predict_backend_ == "metal"
        # Also exercise the specialized two-component projection widths.
        widths = [features.shape[1]] if name != "digits" else [8, 16, 64]
        for d in widths:
            model = pm.PCA(2, backend="metal").fit(x[:, :d])
            values[f"{name}/PCA/{d}"] = model.transform(q[:, :d])
            assert model.fit_backend_ == model.predict_backend_ == "metal"
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    outputs = evaluate()
    if pm.__version__ == "0.2.3":
        with args.reference.open("xb") as f:
            np.savez(f, **outputs)
        return
    if pm.__version__ != "0.2.4":
        raise RuntimeError("Expected v0.2.3 or v0.2.4")
    results = []
    with np.load(args.reference, allow_pickle=False) as old:
        assert set(old.files) == set(outputs)
        for key, actual in outputs.items():
            expected = old[key]
            assert expected.dtype == actual.dtype
            if "/PCA/" in key:
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=2e-6)
            else:
                np.testing.assert_array_equal(actual, expected, err_msg=key)
            if key.endswith("/truth"):
                continue
            row = dict(
                case=key,
                shape=list(actual.shape),
                matching=bool(np.array_equal(actual, expected)),
            )
            if key + "/truth" in outputs:
                row["accuracy_both"] = float(np.mean(actual == outputs[key + "/truth"]))
            if actual.dtype.kind == "f":
                row["max_abs_difference"] = float(np.abs(actual - expected).max())
            results.append(row)
    report = dict(
        previous="0.2.3",
        current=pm.__version__,
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        results=results,
    )
    Path(__file__).with_name("holdout.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(len(results), "comparisons,", sum(r["matching"] for r in results), "exact")


if __name__ == "__main__":
    main()
