# Repeated pipeline inference

StandardScaler → PCA → binary LogisticRegression on an Apple M4 Pro.
Each cell gives median / p95 latency in microseconds. Smaller is faster.
The columns show rows × features → components. Each configuration produced
the same predicted labels as v0.1.3 on these seeded inputs. This checks
label parity on three tables. Other data and close decisions can differ.

| Path | 512 × 8 → 4 | 16,384 × 16 → 8 | 65,536 × 64 → 16 |
|---|---:|---:|---:|
| v0.1.3 CPU | 10.9 / 11.8 | 267.6 / 625.3 | 3,109.0 / 3,627.6 |
| v0.2.0 eager CPU | 12.4 / 13.3 | 282.5 / 692.2 | 3,304.7 / 3,582.6 |
| Preallocated CPU kernels | 11.1 / 13.9 | 270.2 / 647.9 | 2,993.6 / 3,597.0 |
| Native allocation, eager CPU | 12.4 / 13.7 | 273.2 / 628.7 | 3,169.9 / 3,464.7 |
| Compiled CPU | 9.2 / 10.6 | 159.7 / 563.1 | 2,926.1 / 3,180.4 |
| v0.1.3 Metal | 396.9 / 908.3 | 622.5 / 824.6 | 6,684.2 / 7,835.2 |
| v0.2.0 eager Metal | 376.7 / 495.7 | 777.4 / 4,321.1 | 8,092.2 / 13,021.0 |
| Compiled Metal, host input | 157.6 / 192.8 | 366.0 / 520.2 | 2,836.6 / 3,995.4 |
| Compiled Metal, resident input | 142.5 / 248.0 | 349.8 / 1,451.4 | 1,556.3 / 2,662.2 |
| Compiled auto, host input | 8.4 / 10.8 | 165.4 / 571.3 | 2,850.1 / 3,935.8 |
| Eight Metal calls | 1,184.8 / 4,927.7 | 1,823.1 / 5,672.2 | 7,461.3 / 11,629.5 |
| One Metal batch of eight | 167.6 / 294.2 | 396.3 / 2,166.2 | 4,221.0 / 6,508.0 |
| Folded CPU, relaxed | 4.6 / 4.9 | 80.6 / 108.0 | 297.3 / 498.4 |
| Folded Metal, relaxed | 138.3 / 253.5 | 193.2 / 435.2 | 1,893.4 / 2,440.9 |

## Where the time goes

| Rows | Auto chose | Upload once (µs) | Resident rows/s | Batched rows/s | Two intermediate matrices avoided (MiB) |
|---:|---|---:|---:|---:|---:|
| 512 | cpu | 1.75 | 3,593,499 | 3,054,820 | 0.023 |
| 16,384 | cpu | 14.35 | 46,836,520 | 41,338,923 | 1.500 |
| 65,536 | metal | 1,236.81 | 42,109,795 | 15,526,026 | 20.000 |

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
| 512 | 4.15 | 3.02 | 166.65 | 62.90 | 31.98 |
| 16,384 | 3.50 | 35.46 | 326.02 | 76.96 | 199.46 |
| 65,536 | 6.96 | 759.96 | 1296.79 | 86.85 | 1882.44 |

## Method and reproduction

All fits use 4,096 separate synthetic training rows. Measurements use three
warmups and 40 timed calls per variant, after compiling and calibrating.
The [raw results](array_results.json) include 95% percentile bootstrap
intervals for the median from 2,000 resamples, plus independent host probes.
They quantify variability within this run. The fixed variant order and
different processes for [v0.1.3](array_baseline.json) and v0.2.0 can affect
comparisons. Preallocated timings bypass estimator wrappers so the difference
includes Python overhead. Native eager passes a zero-copy NumPy view into
the existing pipeline. Strict and relaxed precision are described in the
[array guide](../ARRAY.md).

For the separate [short-call profile](short_calls.json), a fresh run of
the [68 cases](RESULTS.md) selects each backend and operation with a median
under 10 ms. Each selected call runs 40 additional times after three warmups
on the same estimator. This diagnostic does not replace the paired results.

Run from the v0.2.0 checkout with two installed environments. Set PY013 to
the v0.1.3 interpreter and use v0.2.0 with test dependencies for the rest.

```sh
"$PY013" benchmarks/array_runtime.py
python benchmarks/array_runtime.py
python benchmarks/array_report.py
python benchmarks/short_calls.py
```
