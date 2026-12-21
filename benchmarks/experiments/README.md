# Metal optimization diagnostics

[Initial run](0.1.3-initial.json) records the first development build of
0.1.3 on the M4 Pro. It includes shared outputs and concurrent validation.
Forced Metal won 29 of 36 fits and 16 of 32 inference comparisons. The
release then added label-only nearest-center prediction, direct double
precision aggregation of leaf values, and concurrent mean calculation
during StandardScaler training. Both builds used the same benchmark harness.

Use the [release measurements](../results.json) for the published wheels.
The [comparison with 0.1.2](../METAL.md) uses the full release run.
Both sets of timings include synchronization and result creation. Individual
measurements can vary substantially with device activity.

## Release latency diagnostic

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
