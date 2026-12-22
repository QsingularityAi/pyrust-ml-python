# PyRust Array on the 21 previous Metal misses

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
| LinearRegression | fit | 1,024 | 208.54 | 176.15 | 1.50 | 156.75 |
| LinearRegression | predict | 512 | 33.52 | 126.67 | 1.42 | 126.44 |
| LogisticRegression | fit | 1,024 | 796.79 | 534.46 | 1.50 | 551.71 |
| LogisticRegression | predict | 512 | 55.58 | 118.15 | 1.33 | 133.54 |
| LinearSVC | predict | 512 | 54.46 | 134.92 | 1.56 | 128.46 |
| GaussianNB | predict | 512 | 52.31 | 134.00 | 1.52 | 139.37 |
| KNeighborsClassifier | fit | 1,024 | 207.44 | 134.25 | 1.46 | 134.96 |
| DecisionTreeClassifier | predict | 512 | 38.29 | 135.88 | 1.40 | 134.48 |
| DecisionTreeRegressor | predict | 512 | 31.54 | 142.27 | 1.33 | 143.75 |
| GradientBoostingClassifier | predict | 512 | 119.62 | 153.88 | 1.46 | 142.60 |
| GradientBoostingRegressor | predict | 512 | 112.79 | 164.17 | 1.38 | 165.27 |
| PCA | fit | 1,024 | 104.23 | 170.23 | 1.50 | 152.81 |
| PCA | transform | 512 | 33.33 | 139.65 | 1.38 | 131.25 |
| StandardScaler | transform | 512 | 33.71 | 124.17 | 1.56 | 126.50 |
| KMeans | predict | 512 | 78.06 | 131.56 | 1.58 | 129.35 |
| LinearRegression | predict | 16,384 | 88.04 | 163.15 | 14.52 | 140.83 |
| KNeighborsClassifier | fit | 16,384 | 339.00 | 171.10 | 14.54 | 151.19 |
| KNeighborsRegressor | fit | 16,384 | 107.40 | 184.46 | 14.56 | 161.56 |
| PCA | fit | 65,536 | 651.10 | 560.40 | 49.77 | 515.81 |
| PCA | transform | 16,384 | 136.71 | 168.71 | 14.04 | 137.75 |
| KMeans | predict | 16,384 | 417.19 | 150.94 | 14.67 | 140.85 |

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
| LinearRegression | 512 | 133.90 | 18.52 | 7.54 |
| LogisticRegression | 512 | 141.33 | 20.56 | 10.78 |
| LinearSVC | 512 | 143.67 | 20.87 | 10.50 |
| GaussianNB | 512 | 141.44 | 19.38 | 24.64 |
| DecisionTreeClassifier | 512 | 149.71 | 20.78 | 13.64 |
| DecisionTreeRegressor | 512 | 145.69 | 19.86 | 10.35 |
| GradientBoostingClassifier | 512 | 153.67 | 27.43 | 119.95 |
| GradientBoostingRegressor | 512 | 163.31 | 26.76 | 120.10 |
| PCA | 512 | 129.69 | 18.65 | 9.13 |
| StandardScaler | 512 | 125.62 | 19.02 | 9.79 |
| KMeans | 512 | 130.85 | 17.85 | 46.12 |
| LinearRegression | 16,384 | 153.62 | 120.33 | 120.95 |
| PCA | 16,384 | 144.10 | 103.92 | 163.14 |
| KMeans | 16,384 | 138.08 | 102.79 | 208.07 |

Run `python benchmarks/resident.py` from a checkout with the v0.2.3 tag,
the test dependencies and an available Apple GPU. None of these timings
replace the synchronous [68 comparisons](RESULTS.md).
