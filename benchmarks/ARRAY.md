# Repeated pipeline inference

StandardScaler → PCA → binary LogisticRegression on an Apple M4 Pro.
Each cell gives median / p95 latency in microseconds. Smaller is faster.
The columns show rows × features → components. Each configuration produced
the same predicted labels as v0.1.3 on these seeded inputs. This checks
label parity on three tables. Other data and close decisions can differ.

| Path | 512 × 8 → 4 | 16,384 × 16 → 8 | 65,536 × 64 → 16 |
|---|---:|---:|---:|
| v0.1.3 CPU | 10.9 / 11.8 | 267.6 / 625.3 | 3,109.0 / 3,627.6 |
| v0.2.3 eager CPU | 12.5 / 15.7 | 293.0 / 628.3 | 2,887.9 / 3,470.1 |
| Preallocated CPU kernels | 9.8 / 12.6 | 283.0 / 681.2 | 3,100.9 / 3,312.3 |
| Native allocation, eager CPU | 11.4 / 14.6 | 290.7 / 643.7 | 3,143.7 / 3,480.1 |
| Compiled CPU | 9.4 / 9.9 | 157.5 / 564.0 | 2,800.0 / 3,158.5 |
| v0.1.3 Metal | 396.9 / 908.3 | 622.5 / 824.6 | 6,684.2 / 7,835.2 |
| v0.2.3 eager Metal | 439.8 / 2,321.8 | 514.1 / 1,098.6 | 5,405.6 / 8,466.0 |
| Compiled Metal, host input | 170.1 / 1,943.7 | 358.0 / 1,040.8 | 3,007.5 / 4,024.4 |
| Compiled Metal, resident input | 153.9 / 1,666.9 | 342.0 / 1,572.8 | 1,554.6 / 3,957.7 |
| Compiled auto, host input | 8.2 / 11.1 | 162.0 / 574.0 | 2,504.6 / 3,096.9 |
| Eight Metal calls | 1,284.9 / 5,229.7 | 1,783.9 / 7,135.3 | 7,073.1 / 9,915.3 |
| One Metal batch of eight | 169.7 / 1,001.8 | 376.0 / 1,943.1 | 2,949.2 / 5,391.6 |
| Folded CPU, relaxed | 4.0 / 4.3 | 63.4 / 78.1 | 241.7 / 545.7 |
| Folded Metal, relaxed | 135.6 / 183.5 | 191.0 / 238.8 | 1,550.2 / 1,979.1 |

## Where the time goes

| Rows | Auto chose | Upload once (µs) | Resident rows/s | Batched rows/s | Two intermediate matrices avoided (MiB) |
|---:|---|---:|---:|---:|---:|
| 512 | cpu | 1.33 | 3,326,933 | 3,017,320 | 0.023 |
| 16,384 | cpu | 14.21 | 47,912,317 | 43,579,278 | 1.500 |
| 65,536 | cpu | 1,143.38 | 42,156,643 | 22,221,401 | 20.000 |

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
| 512 | 2.90 | 2.10 | 167.08 | 61.44 | 32.12 |
| 16,384 | 3.13 | 17.60 | 343.81 | 75.06 | 199.27 |
| 65,536 | 6.52 | 356.69 | 1945.65 | 92.85 | 1997.65 |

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
```
