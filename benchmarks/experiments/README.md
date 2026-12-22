# Metal optimization diagnostics

## v0.2.1

The [first development build](0.2.1-initial.json) used one covariance
entry per SIMD group and synchronous staging on a single host thread.
It won 48 of 68 comparisons on forced Metal. The release version computes
four adjacent products per SIMD group, stages larger inputs in parallel,
binds the fitted KNN matrix directly and specializes the binary GaussianNB
shader for 8 and 16 features. Both builds use the same paired benchmark.
See [v0.2.1 versus v0.2.0](../METAL.md) and the separate
[PyRust Array measurements](../RESIDENT.md). Driver scheduling and device
load affect these comparisons, especially after long CPU workloads.

## v0.1.3

[Initial run](0.1.3-initial.json) records the first development build of
0.1.3 on the M4 Pro. It includes shared outputs and concurrent validation.
Forced Metal won 29 of 36 fits and 16 of 32 inference comparisons. The
release then added label-only nearest-center prediction, direct double
precision aggregation of leaf values, and concurrent mean calculation
during StandardScaler training. Both builds used the same benchmark harness.

Use the [release measurements](https://github.com/QsingularityAi/pyrust-ml-python/blob/v0.1.3/benchmarks/results.json) for the published wheels.
The [comparison with 0.1.2](https://github.com/QsingularityAi/pyrust-ml-python/blob/v0.1.3/benchmarks/METAL.md) uses the full release run.
Both sets of timings include synchronization and result creation. Individual
measurements can vary substantially with device activity.

### Release latency diagnostic

The following independent run of `python benchmarks/dispatch.py` used the
0.1.3 release wheel on the same Apple M4 Pro. Times include all synchronous
work. The transpose uses the KNN training layout conversion. These six
measurements are separate from the 68 benchmark comparisons.

```text
Synchronous Metal latency in microseconds (100 warm calls)
rows features operation p10 median p90
512 8 transpose 124.1 138.1 276.9
512 8 scale 125.9 142.9 480.2
512 8 project 109.2 130.1 296.0
16384 16 transpose 185.1 317.2 1349.4
16384 16 scale 216.7 242.7 971.1
16384 16 project 156.9 172.8 248.3
```

## v0.2.1 dispatch latency

The following independent run of `python benchmarks/dispatch.py` uses
the installed v0.2.1 wheel. A 512-row projection and scaling operation
each exceeded 100 microseconds at the median, even for repeated calls.
These are complete operations including synchronization and output creation.

```text
Synchronous Metal latency in microseconds (100 warm calls)
rows features operation p10 median p90
512 8 transpose 115.6 133.3 249.0
512 8 scale 111.5 134.4 150.7
512 8 project 103.5 113.0 141.8
16384 16 transpose 207.4 221.0 268.5
16384 16 scale 257.2 281.6 309.0
16384 16 project 157.4 161.6 181.8
```

## v0.2.2 dispatch latency

The same dispatch diagnostic on the v0.2.2 wheel used 100 warm calls per
operation. It measures complete requests. The transpose, scale and project
medians for 16,384 rows fell from 221, 282 and 162 microseconds respectively
in v0.2.1. Use [the paired report](../RESULTS.md) to compare with
scikit-learn and [the regression report](../REGRESSIONS.md) to see how
repeated calls differ from the paired run.

```text
Synchronous Metal latency in microseconds (100 warm calls)
rows features operation p10 median p90
512 8 transpose 122.9 138.0 427.3
512 8 scale 121.5 140.2 148.5
512 8 project 110.9 125.8 143.2
16384 16 transpose 150.8 161.5 226.1
16384 16 scale 166.4 177.2 242.9
16384 16 project 147.5 150.2 162.4
```
