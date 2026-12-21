"""Render the saved benchmark without rerunning timings."""

import json
from pathlib import Path

root = Path(__file__).parent
data = json.loads((root / "results.json").read_text())
rows = data["results"]
env = data["environment"]
assert len(rows) == 36


def wins(batch, op, backend="pyrust"):
    pairs = [(r[backend][op], r["sklearn"][op]) for r in batch if r["m"] or op == "fit"]
    return f"{sum(a < b for a, b in pairs)}/{len(pairs)}"


lines = [
    "# Tabular benchmark",
    "",
    " · ".join(f"{k} {v}" for k, v in env.items()),
    "",
    f"Forced Metal was faster than scikit-learn in {wins(rows, 'fit', 'metal')} fits and "
    f"{wins(rows, 'predict', 'metal')} predictions or transforms in this run.",
    "",
    "Times are milliseconds, with PyRust ML auto first and scikit-learn second. "
    "Speedup divides scikit-learn time by PyRust ML time. Scores use the same order. "
    "Higher scores are better except for maximum absolute error, where zero is best.",
    "",
    "One synthetic workload per size cannot predict performance on your table. "
    "Targets are noise-free linear functions or their signs. Clusters are well separated. "
    "The libraries use different solvers, tree splits, precision and parallelism. "
    "PyRust ML uses histogram splits, which can change validation scores. "
    "Small timing differences can reverse between runs.",
]
lines.extend(
    [
        "",
        "| Mode | Faster fits vs sklearn | Faster inference vs sklearn | Largest output difference vs CPU |",
        "|---|---:|---:|---:|",
    ]
)
for key, label in [("pyrust", "Auto"), ("cpu", "CPU"), ("metal", "Metal")]:
    delta = max(r[key]["max_cpu_delta"] for r in rows)
    lines.append(
        f"| {label} | {wins(rows, 'fit', key)} | {wins(rows, 'predict', key)} | {delta:.4g} |"
    )
gpu_calls = sum(r["pyrust"]["routes"].count("metal") for r in rows)
lines.extend(
    [
        "",
        f"Auto used Metal for {gpu_calls} of the 68 operations. See the backend tables below for each selection.",
    ]
)
for size, batch in [("Small", rows[:18]), ("Large", rows[18:])]:
    lines.extend(
        [
            "",
            f"## {size}",
            "",
            f"Auto was faster in {wins(batch, 'fit')} fits and {wins(batch, 'predict')} inference calls.",
            "",
            "| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |",
            "|---|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for r in batch:
        a, b = r["pyrust"], r["sklearn"]
        cols = [r["name"], f"{r['n']} / {r['m']}", str(r["d"])]
        for key in ("fit", "predict"):
            x, y = a[key], b[key]
            cols.extend([f"{x:.5g} / {y:.5g}", f"{y / x:.3f}×"] if x else ["—", "—"])
        cols.extend([r["metric"], f"{a['quality']:.7g} / {b['quality']:.7g}"])
        lines.append("| " + " | ".join(cols) + " |")
for size, batch in [("Small", rows[:18]), ("Large", rows[18:])]:
    lines.extend(
        [
            "",
            f"## {size} backend comparison",
            "",
            f"Metal was faster than scikit-learn in {wins(batch, 'fit', 'metal')} fits and {wins(batch, 'predict', 'metal')} inference calls.",
            "",
            "Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.",
            "",
            "| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in batch:
        cols = [r["name"], " / ".join(x or "—" for x in r["pyrust"]["routes"])]
        for key in ("fit", "predict"):
            a, b = r["cpu"][key], r["metal"][key]
            cols.append(f"{a:.5g} / {b:.5g}" if a is not None else "—")
            cols.append(f"{r['sklearn'][key] / b:.3f}×" if b is not None else "—")
        cols.append(f"{r['metal']['max_cpu_delta']:.4g}")
        lines.append("| " + " | ".join(cols) + " |")
lines.append("""
## Method

Auto, scikit-learn, CPU and Metal use the same contiguous float32 data.
Execution order rotates each trial. Metal timings include host copies,
synchronization and CPU stages. First-use shader compilation and pipeline
creation occur before measured trials. No prediction results are reused.
The harness requires identical discrete labels and checks numeric predictions
and transforms against CPU with absolute tolerance 2e-6 and relative tolerance
1e-6. Scores in the main tables compare auto with scikit-learn. The raw data
includes separate scores for all four modes.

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
test dependencies installed and a visible Metal device. They replace the saved measurements and report.

```sh
python benchmarks/compare.py
python benchmarks/report.py
```

[Raw measurements](results.json) · [Benchmark implementation](compare.py)
""")
(root / "RESULTS.md").write_text("\n".join(lines))
