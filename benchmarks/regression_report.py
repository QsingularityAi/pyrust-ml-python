"""Track the five changes in winner and the other 16 previous Metal losses."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent


def read(file, version=None):
    if version:
        return json.loads(
            subprocess.check_output(
                ["git", "show", f"{version}:benchmarks/{file}"], cwd=ROOT
            )
        )
    return json.loads((ROOT / file).read_text())


def paired(version=None):
    rows = {}
    for r in read("results.json", version)["results"]:
        for op in ("fit", "predict"):
            if r["sklearn"][op] is None:
                continue
            label = (
                "transform"
                if op == "predict" and r["name"] in ("PCA", "StandardScaler")
                else op
            )
            rows[r["name"], r["n"], label] = (
                1000 * r["metal"][op],
                1000 * r["sklearn"][op],
            )
    assert len(rows) == 68
    return rows


def warm(version=None):
    return {
        (r["name"], r["n"], r["operation"], r["key"]): r
        for r in read("short_calls.json", version)
    }


def won(times):
    return times[0] < times[1]


def main():
    original, prior, current = paired("v0.2.2"), paired("v0.2.3"), paired()
    previous, latest = warm("v0.2.3"), warm()
    assert original.keys() == prior.keys() == current.keys()
    regressions = [k for k in prior if not won(prior[k]) and won(original[k])]
    others = [k for k in prior if not won(prior[k]) and not won(original[k])]
    assert len(regressions) == 5 and len(others) == 16
    lines = [
        """# Metal regression checks

The five regressions are cases where Metal beat scikit-learn in v0.2.2 and
lost in v0.2.3. A recovery means Metal again beat scikit-learn in the
v0.2.4 [paired comparison](RESULTS.md). The other 16 cases were slower
in both earlier releases. Row counts describe the training set.

Times are medians in microseconds. Each release had its own scikit-learn
timings. The first table in each section uses the original synchronous
harness with three timed trials after warmup. Only these calls count
toward the 68 comparisons. See [all changes](METAL.md) for any new losses.
"""
    ]
    for header, group in [
        ("Five regressions", regressions),
        ("Other previous losses", others),
    ]:
        lines.extend(
            [
                f"## {header}",
                "",
                f"Metal won {sum(won(current[k]) for k in group)} of {len(group)} in the paired run. "
                f"Metal latency decreased in {sum(current[k][0] < prior[k][0] for k in group)} compared with v0.2.3.",
                "",
                "| Estimator | Rows | Call | Metal 0.2.2 | Metal 0.2.3 | Metal 0.2.4 | sklearn (paired) | Winner |",
                "|---|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for k in group:
            a, b = current[k]
            label = "Metal" if a < b else "sklearn" if a > b else "Tie"
            lines.append(
                f"| {k[0]} | {k[1]:,} | {k[2]} | {original[k][0]:.2f} | {prior[k][0]:.2f} | {a:.2f} | {b:.2f} | {label} |"
            )
        lines.extend(
            [
                "",
                "### Repeated calls",
                "",
                "This separate diagnostic repeats each short call 40 times on one estimator. "
                "Repeated calls can give a different winner. The [raw measurements](short_calls.json) "
                "include 95% bootstrap intervals for the medians.",
                "",
                "| Estimator | Rows | Call | Metal 0.2.3 | Metal 0.2.4 | Metal p95 | sklearn |",
                "|---|---:|---|---:|---:|---:|---:|",
            ]
        )
        for k in group:
            before = previous[k + ("metal",)]
            now = latest[k + ("metal",)]
            ref = latest[k + ("sklearn",)]
            assert now["samples"] == ref["samples"] == 40
            lines.append(
                f"| {k[0]} | {k[1]:,} | {k[2]} | {before['median_us']:.2f} | {now['median_us']:.2f} | {now['p95_us']:.2f} | {ref['median_us']:.2f} |"
            )
        lines.append("")
    (ROOT / "REGRESSIONS.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
