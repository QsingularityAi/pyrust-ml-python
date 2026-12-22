# PyRust Array on the 22 previous Metal misses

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
| LinearRegression | predict | 512 | 33.15 | 131.31 | 1.33 | 126.10 |
| LogisticRegression | predict | 512 | 55.08 | 127.81 | 1.33 | 128.06 |
| LinearSVC | predict | 512 | 54.65 | 127.85 | 1.54 | 130.25 |
| GaussianNB | predict | 512 | 54.25 | 137.69 | 1.33 | 137.27 |
| KNeighborsClassifier | fit | 1,024 | 210.56 | 126.48 | 1.42 | 127.10 |
| DecisionTreeClassifier | predict | 512 | 33.94 | 142.56 | 1.29 | 140.00 |
| DecisionTreeRegressor | predict | 512 | 31.65 | 156.75 | 1.29 | 149.73 |
| GradientBoostingClassifier | predict | 512 | 115.08 | 165.40 | 1.38 | 164.10 |
| GradientBoostingRegressor | predict | 512 | 114.21 | 165.56 | 1.42 | 165.83 |
| RandomForestClassifier | predict | 512 | 390.81 | 183.67 | 1.38 | 184.17 |
| PCA | fit | 1,024 | 112.06 | 175.85 | 1.42 | 175.04 |
| PCA | transform | 512 | 32.33 | 124.58 | 1.33 | 129.25 |
| StandardScaler | transform | 512 | 33.00 | 132.60 | 1.58 | 132.73 |
| KMeans | predict | 512 | 64.79 | 127.25 | 1.50 | 126.08 |
| LinearRegression | predict | 16,384 | 89.48 | 165.88 | 14.50 | 142.08 |
| LogisticRegression | predict | 16,384 | 143.00 | 189.40 | 14.54 | 168.79 |
| KNeighborsClassifier | fit | 16,384 | 349.62 | 199.50 | 12.62 | 179.50 |
| KNeighborsRegressor | fit | 16,384 | 100.19 | 196.83 | 12.62 | 180.60 |
| PCA | fit | 65,536 | 643.56 | 573.88 | 50.83 | 528.96 |
| PCA | transform | 16,384 | 135.46 | 182.73 | 12.58 | 133.33 |
| StandardScaler | transform | 16,384 | 183.94 | 200.40 | 12.58 | 188.31 |
| KMeans | predict | 16,384 | 392.15 | 150.79 | 14.50 | 141.85 |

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
| LinearRegression | 512 | 138.35 | 19.76 | 7.72 |
| LogisticRegression | 512 | 135.40 | 19.88 | 10.80 |
| LinearSVC | 512 | 137.71 | 19.53 | 10.52 |
| GaussianNB | 512 | 142.88 | 20.73 | 32.07 |
| DecisionTreeClassifier | 512 | 131.27 | 20.18 | 13.36 |
| DecisionTreeRegressor | 512 | 144.10 | 20.93 | 10.42 |
| GradientBoostingClassifier | 512 | 161.15 | 27.86 | 122.94 |
| GradientBoostingRegressor | 512 | 159.27 | 27.59 | 119.05 |
| RandomForestClassifier | 512 | 176.85 | 41.47 | 249.80 |
| PCA | 512 | 131.15 | 19.55 | 9.06 |
| StandardScaler | 512 | 133.06 | 20.02 | 9.82 |
| KMeans | 512 | 126.40 | 16.54 | 45.80 |
| LinearRegression | 16,384 | 153.81 | 127.84 | 127.00 |
| LogisticRegression | 16,384 | 186.52 | 154.24 | 156.85 |
| PCA | 16,384 | 133.48 | 103.20 | 152.68 |
| StandardScaler | 16,384 | 189.60 | 133.50 | 227.97 |
| KMeans | 16,384 | 142.19 | 104.58 | 195.23 |

Run `python benchmarks/resident.py` from a checkout with the v0.2.1 tag,
the test dependencies and an available Apple GPU. None of these timings
replace the synchronous [68 comparisons](RESULTS.md).
