# PyRust Array on the 17 previous Metal misses

These are separate warm measurements on an Apple M4 Pro with the same
synthetic data and estimator settings as the [paired suite](RESULTS.md).
Each reported value is the median in microseconds over 40 calls after
three warmups. The [JSON file](resident.json) includes p95 and bootstrap
intervals. Resident calls reuse a preloaded float32 input and include
host validation, GPU synchronization and result creation. A diagnostic
dispatch checked the bound input byte count for every case. Upload cost
is shown separately. Plain NumPy inputs include staging in the timed call.

| Estimator | Operation | Input rows | sklearn | Metal host | Upload | Metal resident |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | predict | 512 | 32.92 | 116.54 | 1.54 | 126.98 |
| LogisticRegression | predict | 512 | 54.35 | 127.48 | 1.29 | 127.92 |
| LinearSVC | predict | 512 | 44.54 | 128.46 | 1.50 | 127.90 |
| GaussianNB | predict | 512 | 53.23 | 136.83 | 1.33 | 134.75 |
| DecisionTreeClassifier | predict | 512 | 37.92 | 140.75 | 1.33 | 140.48 |
| DecisionTreeRegressor | predict | 512 | 32.02 | 136.85 | 1.33 | 137.04 |
| GradientBoostingClassifier | predict | 512 | 127.29 | 157.29 | 1.88 | 152.65 |
| PCA | fit | 1,024 | 115.12 | 165.38 | 1.46 | 167.23 |
| PCA | transform | 512 | 29.81 | 136.73 | 1.29 | 125.94 |
| StandardScaler | fit | 1,024 | 160.54 | 149.35 | 1.98 | 141.06 |
| StandardScaler | transform | 512 | 35.40 | 124.88 | 1.33 | 125.44 |
| LinearRegression | predict | 16,384 | 83.73 | 196.90 | 62.88 | 154.63 |
| LogisticRegression | predict | 16,384 | 137.35 | 215.15 | 66.79 | 190.96 |
| KNeighborsRegressor | fit | 16,384 | 103.83 | 236.73 | 64.77 | 220.02 |
| PCA | fit | 65,536 | 649.33 | 596.04 | 270.40 | 556.65 |
| PCA | transform | 16,384 | 137.81 | 183.52 | 14.00 | 146.04 |
| StandardScaler | transform | 16,384 | 191.67 | 215.75 | 14.00 | 181.48 |

## Throughput with eight requests available together

These times divide one complete batch by eight. They describe throughput,
not the time to answer a single request. Both libraries concatenate inputs
and split predictions. Seven additional batches use distinct seeded data.
Fit calls cannot share an independent fitted model this way. The single
plan column measures a compiled plan with one resident input. Compilation
is excluded. The batch columns use host input. Outputs are checked against
unbatched Metal results. Label checks are exact and floating-point checks
use absolute tolerance 2e-6 and relative tolerance 1e-6.

| Estimator | Rows per request | Single plan | Metal batch / 8 | sklearn batch / 8 |
|---|---:|---:|---:|---:|
| LinearRegression | 512 | 133.42 | 19.57 | 7.59 |
| LogisticRegression | 512 | 134.38 | 20.89 | 10.02 |
| LinearSVC | 512 | 132.25 | 19.66 | 9.92 |
| GaussianNB | 512 | 138.69 | 19.11 | 24.80 |
| DecisionTreeClassifier | 512 | 140.90 | 21.50 | 13.40 |
| DecisionTreeRegressor | 512 | 146.48 | 20.51 | 10.92 |
| GradientBoostingClassifier | 512 | 149.92 | 28.27 | 121.41 |
| PCA | 512 | 130.19 | 19.27 | 9.21 |
| StandardScaler | 512 | 129.85 | 19.14 | 9.87 |
| LinearRegression | 16,384 | 154.25 | 144.01 | 112.15 |
| LogisticRegression | 16,384 | 189.42 | 173.52 | 161.32 |
| PCA | 16,384 | 136.83 | 109.25 | 165.68 |
| StandardScaler | 16,384 | 186.17 | 138.92 | 251.85 |

Run `python benchmarks/resident.py` from a checkout with the v0.2.0 tag,
the test dependencies and an available Apple GPU. None of these timings
replace the synchronous [68 comparisons](RESULTS.md).
