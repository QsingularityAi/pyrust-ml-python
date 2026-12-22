# Repeated pipeline inference

StandardScaler → PCA → binary LogisticRegression on an Apple M4 Pro.
Each cell gives median / p95 latency in microseconds. Smaller is faster.
The columns show rows × features → components. Each configuration produced
the same predicted labels as v0.1.3 on these seeded inputs. This checks
label parity on three tables. Other data and close decisions can differ.

| Path | 512 × 8 → 4 | 16,384 × 16 → 8 | 65,536 × 64 → 16 |
|---|---:|---:|---:|
| v0.1.3 CPU | 10.9 / 11.8 | 267.6 / 625.3 | 3,109.0 / 3,627.6 |
| v0.2.4 eager CPU | 12.2 / 14.0 | 267.1 / 685.7 | 2,701.5 / 3,189.5 |
| Preallocated CPU kernels | 10.4 / 11.0 | 274.5 / 578.1 | 2,568.4 / 3,197.6 |
| Native allocation, eager CPU | 12.0 / 12.4 | 271.5 / 594.2 | 2,779.2 / 3,329.1 |
| Compiled CPU | 9.2 / 9.5 | 162.1 / 565.5 | 2,512.6 / 3,120.7 |
| v0.1.3 Metal | 396.9 / 908.3 | 622.5 / 824.6 | 6,684.2 / 7,835.2 |
| v0.2.4 eager Metal | 426.3 / 846.0 | 506.7 / 551.9 | 4,963.8 / 5,233.9 |
| Compiled Metal, host input | 164.4 / 168.2 | 357.6 / 643.6 | 2,877.0 / 3,596.4 |
| Compiled Metal, resident input | 165.4 / 267.2 | 352.6 / 370.2 | 1,492.3 / 1,860.4 |
| Compiled auto, host input | 8.3 / 9.4 | 152.7 / 512.5 | 2,449.2 / 3,040.9 |
| Eight Metal calls | 1,228.7 / 1,355.4 | 1,780.7 / 1,910.4 | 4,148.1 / 5,610.7 |
| One Metal batch of eight | 171.9 / 193.0 | 378.5 / 540.5 | 2,824.9 / 3,816.4 |
| Folded CPU, relaxed | 4.2 / 4.5 | 64.3 / 81.0 | 216.7 / 270.1 |
| Folded Metal, relaxed | 138.0 / 161.6 | 213.1 / 221.4 | 1,522.1 / 1,791.7 |

## Where the time goes

| Rows | Auto chose | Upload once (µs) | Resident rows/s | Batched rows/s | Two intermediate matrices avoided (MiB) |
|---:|---|---:|---:|---:|---:|
| 512 | cpu | 1.46 | 3,094,824 | 2,978,190 | 0.023 |
| 16,384 | cpu | 14.15 | 46,465,658 | 43,286,658 | 1.500 |
| 65,536 | cpu | 1,081.96 | 43,915,735 | 23,199,779 | 20.000 |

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
| 512 | 3.00 | 2.21 | 162.90 | 61.90 | 32.37 |
| 16,384 | 2.58 | 16.33 | 344.60 | 79.48 | 199.19 |
| 65,536 | 4.10 | 256.02 | 1908.79 | 83.48 | 1947.37 |

## Method and reproduction

All fits use 4,096 separate synthetic training rows. Measurements use three
warmups and 40 timed calls per variant, after compiling and calibrating.
The [raw results](array_results.json) include 95% percentile bootstrap
intervals for the median from 2,000 resamples, plus independent host probes.
They quantify variability within this run. The fixed variant order and
different processes for [v0.1.3](array_baseline.json) and v0.2.4 can affect
comparisons. Preallocated timings bypass estimator wrappers so the difference
includes Python overhead. Native eager passes a zero-copy NumPy view into
the existing pipeline. Strict and relaxed precision are described in the
[array guide](../ARRAY.md).

For the separate [short-call profile](short_calls.json), a fresh run of
the [68 cases](RESULTS.md) selects each backend and operation with a median
under 10 ms. Each selected call runs 40 additional times after three warmups
on the same estimator. This diagnostic does not replace the paired results.

Run from the v0.2.4 checkout with two installed environments. Set PY013 to
the v0.1.3 interpreter and use v0.2.4 with test dependencies for the rest.

```sh
"$PY013" benchmarks/array_runtime.py
python benchmarks/array_runtime.py
python benchmarks/array_report.py
python benchmarks/short_calls.py
```
