"""Summarize saved pipeline inference measurements."""

import json
from pathlib import Path

root = Path(__file__).parent
data = json.loads((root / "array_results.json").read_text())
rows = data["results"]
methods = {
    "v013_eager_cpu": "v0.1.3 CPU",
    "eager_cpu": "v0.2.3 eager CPU",
    "preallocated_cpu": "Preallocated CPU kernels",
    "native_eager_cpu": "Native allocation, eager CPU",
    "fused_cpu": "Compiled CPU",
    "v013_eager_metal": "v0.1.3 Metal",
    "eager_metal": "v0.2.3 eager Metal",
    "fused_metal": "Compiled Metal, host input",
    "resident_metal": "Compiled Metal, resident input",
    "fused_auto": "Compiled auto, host input",
    "separate8_metal": "Eight Metal calls",
    "batch8_metal": "One Metal batch of eight",
    "folded_cpu": "Folded CPU, relaxed",
    "folded_metal": "Folded Metal, relaxed",
}
lines = [
    """# Repeated pipeline inference

StandardScaler → PCA → binary LogisticRegression on an Apple M4 Pro.
Each cell gives median / p95 latency in microseconds. Smaller is faster.
The columns show rows × features → components. Each configuration produced
the same predicted labels as v0.1.3 on these seeded inputs. This checks
label parity on three tables. Other data and close decisions can differ.

| Path | 512 × 8 → 4 | 16,384 × 16 → 8 | 65,536 × 64 → 16 |
|---|---:|---:|---:|"""
]
for key, name in methods.items():
    stats = [r["timings"][key] for r in rows]
    lines.append(
        "| "
        + name
        + " | "
        + " | ".join(f"{s['median_us']:,.1f} / {s['p95_us']:,.1f}" for s in stats)
        + " |"
    )

lines.append("""
## Where the time goes

| Rows | Auto chose | Upload once (µs) | Resident rows/s | Batched rows/s | Two intermediate matrices avoided (MiB) |
|---:|---|---:|---:|---:|---:|""")
for r in rows:

    def throughput(key):
        return r["rows"] * 1e6 / r["timings"][key]["median_us"]

    lines.append(
        f"| {r['rows']:,} | {r['auto_selected']} | {r['host_probes']['upload']['median_us']:,.2f} | {throughput('resident_metal'):,.0f} | {throughput('batch8_metal'):,.0f} | {r['eliminated_stage_output_bytes'] / 2**20:.3f} |"
    )
lines.append("""
The compiled pipeline replaces three synchronous Metal commands with one.
The memory column counts the float32 scaler and PCA outputs that the fused
kernel avoids. It is a size calculation, not a measurement of process memory.
The resident case reuses a shared input. Host-input timings include staging.
Batched timings include combining and splitting eight chunks and assembling
the final label vector. For small inputs the CPU remains much faster.

Separate instrumented runs of the resident kernel give these medians in
microseconds. GPU times overlap host validation and waiting. Do not sum
the columns. The diagnostic forces command completion to read timestamps.

| Rows | Encode and prepare | Commit and validate | Host wait | Commit to GPU start | GPU execution |
|---:|---:|---:|---:|---:|---:|""")
for r in rows:
    probes = r["metal_diagnostics_us"]
    lines.append(
        f"| {r['rows']:,} | "
        + " | ".join(
            f"{probes[key]:.2f}"
            for key in (
                "encode",
                "commit_and_validate",
                "remaining_wait",
                "commit_to_gpu_start",
                "gpu",
            )
        )
        + " |"
    )
lines.append("""
## Method and reproduction

All fits use 4,096 separate synthetic training rows. Measurements use three
warmups and 40 timed calls per variant, after compiling and calibrating.
The [raw results](array_results.json) include 95% percentile bootstrap
intervals for the median from 2,000 resamples, plus independent host probes.
They quantify variability within this run. The fixed variant order and
different processes for [v0.1.3](array_baseline.json) and v0.2.3 can affect
comparisons. Preallocated timings bypass estimator wrappers so the difference
includes Python overhead. Native eager passes a zero-copy NumPy view into
the existing pipeline. Strict and relaxed precision are described in the
[array guide](../ARRAY.md).

For the separate [short-call profile](short_calls.json), a fresh run of
the [68 cases](RESULTS.md) selects each backend and operation with a median
under 10 ms. Each selected call runs 40 additional times after three warmups
on the same estimator. This diagnostic does not replace the paired results.

Run from the v0.2.3 checkout with two installed environments. Set PY013 to
the v0.1.3 interpreter and use v0.2.3 with test dependencies for the rest.

```sh
"$PY013" benchmarks/array_runtime.py
python benchmarks/array_runtime.py
python benchmarks/array_report.py
python benchmarks/short_calls.py
```""")
(root / "ARRAY.md").write_text("\n".join(lines) + "\n")
