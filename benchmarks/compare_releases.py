"""Compare measured Metal latencies and wins with the published v0.2.0 run."""

import json
import subprocess
from pathlib import Path
from statistics import median

root = Path(__file__).parent
old = json.loads(
    subprocess.check_output(["git", "show", "v0.2.0:benchmarks/results.json"], cwd=root)
)
new = json.loads((root / "results.json").read_text())


def indexed(data):
    return {(r["name"], r["n"], r["m"], r["d"]): r for r in data["results"]}


before, after = indexed(old), indexed(new)
assert len(before) == 36 and before.keys() == after.keys()
comparisons = []
for key, a in before.items():
    b = after[key]
    for op in ("fit", "predict"):
        if op == "predict" and not a["m"]:
            continue
        x, y = a["metal"][op], b["metal"][op]
        won_before = x < a["sklearn"][op]
        won_now = y < b["sklearn"][op]
        comparisons.append((a, b, op, x, y, won_before, won_now))
assert len(comparisons) == 68
misses = [r for r in comparisons if not r[-2]]
gains = sum(r[-1] for r in misses)
losses = sum(r[-2] and not r[-1] for r in comparisons)
scores = sum(
    a["metal"]["quality"] == after[key]["metal"]["quality"] for key, a in before.items()
)
lines = [
    "# Forced Metal performance since v0.2.0",
    "",
    f"Metal beat scikit-learn in {sum(r[-1] for r in comparisons)} of 68 comparisons in the new run. "
    f"Of the {len(misses)} previous misses, {sum(r[4] < r[3] for r in misses)} ran faster than before "
    f"and {gains} beat scikit-learn. {losses} earlier wins became misses.",
    "",
    f"The median speedup among the previous misses was {median(r[3] / r[4] for r in misses):.2f}×. "
    f"{scores} of 36 Metal quality scores matched the earlier run exactly.",
    "",
    "Speedup divides the earlier Metal time by the new Metal time. A win compares with "
    "scikit-learn in the same run. These are separate runs on synthetic data. "
    "Timing variation can change the winner, especially for short operations.",
    "",
    "[Previous measurements](https://github.com/QsingularityAi/pyrust-ml-python/blob/v0.2.0/benchmarks/results.json) · [New measurements](results.json) · [Method](RESULTS.md#method)",
]
for title, group in [
    ("Previous misses", misses),
    ("Previous wins", [r for r in comparisons if r[-2]]),
]:
    lines.extend(
        [
            "",
            f"## {title}",
            "",
            "| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |",
            "|---|---:|---|---:|---:|---:|---:|---|",
        ]
    )
    for a, b, op, x, y, _, won in group:
        label = (
            "transform"
            if op == "predict" and a["name"] in ("PCA", "StandardScaler")
            else op
        )
        winner = "Metal" if won else "sklearn" if y > b["sklearn"][op] else "tie"
        lines.append(
            f"| {a['name']} | {a['n']} | {label} | {x:.5g} | {y:.5g} | {x / y:.3f}× | {b['sklearn'][op]:.5g} | {winner} |"
        )
(root / "METAL.md").write_text("\n".join(lines) + "\n")
