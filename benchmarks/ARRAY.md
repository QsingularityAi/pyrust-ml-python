# Repeated pipeline inference

StandardScaler → PCA → binary LogisticRegression on an Apple M4 Pro.
Each cell gives median / p95 latency in microseconds. Smaller is faster.
The columns show rows × features → components. Each configuration produced
the same predicted labels as v0.1.3 on these seeded inputs. This checks
label parity on three tables. Other data and close decisions can differ.

| Path | 512 × 8 → 4 | 16,384 × 16 → 8 | 65,536 × 64 → 16 |
|---|---:|---:|---:|
| v0.1.3 CPU | 10.9 / 11.8 | 267.6 / 625.3 | 3,109.0 / 3,627.6 |
| v0.2.1 eager CPU | 12.3 / 12.7 | 256.0 / 631.6 | 2,785.1 / 3,372.2 |
| Preallocated CPU kernels | 10.9 / 13.2 | 250.0 / 632.4 | 2,650.9 / 3,184.1 |
| Native allocation, eager CPU | 12.3 / 12.7 | 304.5 / 610.8 | 2,734.4 / 3,302.7 |
| Compiled CPU | 9.2 / 9.6 | 158.1 / 568.1 | 2,547.4 / 3,087.6 |
| v0.1.3 Metal | 396.9 / 908.3 | 622.5 / 824.6 | 6,684.2 / 7,835.2 |
| v0.2.1 eager Metal | 389.1 / 770.1 | 665.6 / 791.0 | 5,692.5 / 5,961.2 |
| Compiled Metal, host input | 164.6 / 200.4 | 381.3 / 497.1 | 2,598.5 / 2,878.4 |
| Compiled Metal, resident input | 164.7 / 174.7 | 356.8 / 379.7 | 1,470.6 / 1,631.8 |
| Compiled auto, host input | 8.3 / 12.8 | 158.4 / 562.0 | 2,505.1 / 3,075.5 |
| Eight Metal calls | 1,218.5 / 1,393.0 | 1,743.4 / 1,890.7 | 6,304.3 / 9,013.7 |
| One Metal batch of eight | 170.0 / 300.9 | 417.0 / 560.5 | 2,834.1 / 3,004.3 |
| Folded CPU, relaxed | 4.3 / 4.7 | 67.8 / 89.2 | 217.1 / 478.0 |
| Folded Metal, relaxed | 138.9 / 266.6 | 214.8 / 275.4 | 1,527.2 / 1,878.6 |

## Where the time goes

| Rows | Auto chose | Upload once (µs) | Resident rows/s | Batched rows/s | Two intermediate matrices avoided (MiB) |
|---:|---|---:|---:|---:|---:|
| 512 | cpu | 1.31 | 3,108,522 | 3,011,765 | 0.023 |
| 16,384 | cpu | 12.62 | 45,917,674 | 39,292,194 | 1.500 |
| 65,536 | cpu | 1,160.52 | 44,563,366 | 23,124,402 | 20.000 |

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
| 512 | 3.48 | 2.37 | 162.27 | 61.50 | 32.33 |
| 16,384 | 2.79 | 16.29 | 344.54 | 75.19 | 199.25 |
| 65,536 | 5.54 | 364.65 | 1585.56 | 88.15 | 1714.37 |

## Method and reproduction

All fits use 4,096 separate synthetic training rows. Measurements use three
warmups and 40 timed calls per variant, after compiling and calibrating.
The [raw results](array_results.json) include 95% percentile bootstrap
intervals for the median from 2,000 resamples, plus independent host probes.
They quantify variability within this run. The fixed variant order and
different processes for [v0.1.3](array_baseline.json) and v0.2.1 can affect
comparisons. Preallocated timings bypass estimator wrappers so the difference
includes Python overhead. Native eager passes a zero-copy NumPy view into
the existing pipeline. Strict and relaxed precision are described in the
[array guide](../ARRAY.md).

For the separate [short-call profile](short_calls.json), a fresh run of
the [68 cases](RESULTS.md) selects each backend and operation with a median
under 10 ms. Each selected call runs 40 additional times after three warmups
on the same estimator. This diagnostic does not replace the paired results.

Run from the v0.2.1 checkout with two installed environments. Set PY013 to
the v0.1.3 interpreter and use v0.2.1 with test dependencies for the rest.

```sh
"$PY013" benchmarks/array_runtime.py
python benchmarks/array_runtime.py
python benchmarks/array_report.py
python benchmarks/short_calls.py
```
