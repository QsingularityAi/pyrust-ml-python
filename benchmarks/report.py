"""Render the saved benchmark without rerunning timings."""
import json
from pathlib import Path

root = Path(__file__).parent
data = json.loads((root / "results.json").read_text())
rows = data["results"]
env = data["environment"]
assert len(rows) == 36


def wins(batch, op):
    pairs = [(r["pyrust"][op], r["sklearn"][op]) for r in batch if r["m"] or op == "fit"]
    return f"{sum(a < b for a, b in pairs)}/{len(pairs)}"


lines = [
    "# Tabular benchmark",
    "",
    " · ".join(f"{k} {v}" for k, v in env.items()),
    "",
    f"PyRust ML was faster in {wins(rows, 'fit')} fits and "
    f"{wins(rows, 'predict')} predictions or transforms in this run.",
    "",
    "Times are milliseconds, with PyRust ML first and scikit-learn second. "
    "Speedup divides scikit-learn time by PyRust ML time. Scores use the same order. "
    "Higher scores are better except for maximum absolute error, where zero is best.",
    "",
    "One synthetic workload per size cannot predict performance on your table. "
    "Targets are noise-free linear functions or their signs. Clusters are well separated. "
    "The libraries use different solvers, tree splits, precision and parallelism. "
    "PyRust ML uses histogram splits, which can change validation scores. "
    "Small timing differences can reverse between runs.",
]
for size, batch in [("Small", rows[:18]), ("Large", rows[18:])]:
    lines.extend([
        "", f"## {size}", "",
        f"Faster in {wins(batch, 'fit')} fits and {wins(batch, 'predict')} inference calls.",
        "",
        "| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |",
        "|---|---:|---:|---:|---:|---:|---:|---|---:|",
    ])
    for r in batch:
        a, b = r["pyrust"], r["sklearn"]
        cols = [r["name"], f"{r['n']} / {r['m']}", str(r["d"])]
        for key in ("fit", "predict"):
            x, y = a[key], b[key]
            cols.extend([f"{x:.5g} / {y:.5g}", f"{y/x:.3f}×"] if x else ["—", "—"])
        cols.extend([r["metric"], f"{a['quality']:.7g} / {b['quality']:.7g}"])
        lines.append("| " + " | ".join(cols) + " |")
lines.append("""
## Method

Each pair uses the same contiguous float32 data and alternates execution order.
The median covers three measured trials after one warmup, with a fresh model
each time. Timers include fit and inference separately, including output
creation. They exclude data preparation, estimator construction and scoring.
Both libraries use their default thread settings.

Trees and 15-tree forests use depth 8. Boosting uses 20 trees of depth 3.
KMeans starts from the same eight centers. PCA uses two components, with
signs aligned before error measurement. Clustering scores compare against
planted labels. DBSCAN and single linkage only use training data.
Supervised scores use held-out rows.

Run these commands from the repository root in an environment with the
test dependencies installed. They replace the saved measurements and report.

```sh
python benchmarks/compare.py
python benchmarks/report.py
```

[Raw measurements](results.json) · [Benchmark implementation](compare.py)
""")
(root / "RESULTS.md").write_text("\n".join(lines))
