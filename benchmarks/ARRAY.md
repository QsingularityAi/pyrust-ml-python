# Repeated pipeline inference

StandardScaler → PCA → binary LogisticRegression on an Apple M4 Pro.
Each cell gives median / p95 latency in microseconds. Smaller is faster.
The columns show rows × features → components. Each configuration produced
the same predicted labels as v0.1.3 on these seeded inputs. This checks
label parity on three tables. Other data and close decisions can differ.

| Path | 512 × 8 → 4 | 16,384 × 16 → 8 | 65,536 × 64 → 16 |
|---|---:|---:|---:|
| v0.1.3 CPU | 10.9 / 11.8 | 267.6 / 625.3 | 3,109.0 / 3,627.6 |
| v0.2.2 eager CPU | 11.1 / 11.8 | 287.0 / 641.2 | 3,056.6 / 3,385.6 |
| Preallocated CPU kernels | 9.8 / 10.2 | 284.1 / 606.4 | 2,547.0 / 2,983.8 |
| Native allocation, eager CPU | 11.3 / 12.7 | 270.6 / 689.6 | 2,778.5 / 3,113.7 |
| Compiled CPU | 8.6 / 9.3 | 161.2 / 225.5 | 2,425.2 / 2,678.5 |
| v0.1.3 Metal | 396.9 / 908.3 | 622.5 / 824.6 | 6,684.2 / 7,835.2 |
| v0.2.2 eager Metal | 372.4 / 726.5 | 535.6 / 658.8 | 5,339.2 / 5,927.5 |
| Compiled Metal, host input | 163.3 / 216.7 | 353.8 / 533.9 | 2,565.8 / 2,880.6 |
| Compiled Metal, resident input | 162.8 / 207.9 | 327.6 / 445.3 | 1,495.7 / 1,593.2 |
| Compiled auto, host input | 8.2 / 8.3 | 159.9 / 561.1 | 2,410.1 / 2,648.4 |
| Eight Metal calls | 1,237.0 / 1,425.7 | 1,762.4 / 1,949.8 | 6,781.8 / 9,025.3 |
| One Metal batch of eight | 174.3 / 187.8 | 394.1 / 498.1 | 2,891.0 / 3,190.4 |
| Folded CPU, relaxed | 4.0 / 4.3 | 62.1 / 78.3 | 210.1 / 428.6 |
| Folded Metal, relaxed | 137.2 / 230.6 | 203.9 / 282.3 | 1,623.7 / 2,059.3 |

## Where the time goes

| Rows | Auto chose | Upload once (µs) | Resident rows/s | Batched rows/s | Two intermediate matrices avoided (MiB) |
|---:|---|---:|---:|---:|---:|
| 512 | cpu | 1.42 | 3,145,929 | 2,936,900 | 0.023 |
| 16,384 | cpu | 13.48 | 50,005,189 | 41,570,568 | 1.500 |
| 65,536 | cpu | 1,040.62 | 43,815,409 | 22,668,808 | 20.000 |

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
|---:|---:|---:|---:|---:|---:|
| 512 | 3.25 | 2.23 | 158.83 | 60.02 | 32.13 |
| 16,384 | 3.17 | 16.29 | 345.23 | 79.71 | 199.46 |
| 65,536 | 5.46 | 355.46 | 1620.54 | 107.62 | 1729.40 |

## Method and reproduction

All fits use 4,096 separate synthetic training rows. Measurements use three
warmups and 40 timed calls per variant, after compiling and calibrating.
The [raw results](array_results.json) include 95% percentile bootstrap
intervals for the median from 2,000 resamples, plus independent host probes.
They quantify variability within this run. The fixed variant order and
different processes for [v0.1.3](array_baseline.json) and v0.2.2 can affect
comparisons. Preallocated timings bypass estimator wrappers so the difference
includes Python overhead. Native eager passes a zero-copy NumPy view into
the existing pipeline. Strict and relaxed precision are described in the
[array guide](../ARRAY.md).

For the separate [short-call profile](short_calls.json), a fresh run of
the [68 cases](RESULTS.md) selects each backend and operation with a median
under 10 ms. Each selected call runs 40 additional times after three warmups
on the same estimator. This diagnostic does not replace the paired results.

Run from the v0.2.2 checkout with two installed environments. Set PY013 to
the v0.1.3 interpreter and use v0.2.2 with test dependencies for the rest.

```sh
"$PY013" benchmarks/array_runtime.py
python benchmarks/array_runtime.py
python benchmarks/array_report.py
python benchmarks/short_calls.py
```
