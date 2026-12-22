# PyRust Array on the 20 previous Metal misses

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
| LinearRegression | predict | 512 | 30.40 | 124.33 | 1.52 | 125.40 |
| LogisticRegression | predict | 512 | 56.83 | 129.98 | 1.29 | 141.79 |
| LinearSVC | predict | 512 | 56.21 | 135.04 | 1.33 | 128.23 |
| GaussianNB | predict | 512 | 57.19 | 138.81 | 1.67 | 132.85 |
| KNeighborsClassifier | fit | 1,024 | 225.58 | 144.65 | 1.50 | 157.06 |
| NearestCentroid | fit | 1,024 | 244.69 | 140.92 | 1.42 | 141.29 |
| DecisionTreeClassifier | predict | 512 | 35.60 | 147.54 | 1.56 | 143.60 |
| DecisionTreeRegressor | predict | 512 | 34.71 | 136.79 | 1.33 | 146.35 |
| GradientBoostingClassifier | predict | 512 | 128.73 | 154.27 | 1.33 | 157.35 |
| GradientBoostingRegressor | predict | 512 | 123.42 | 166.23 | 1.42 | 158.06 |
| PCA | fit | 1,024 | 114.31 | 171.81 | 1.62 | 173.21 |
| PCA | transform | 512 | 32.98 | 133.04 | 1.69 | 127.50 |
| StandardScaler | transform | 512 | 36.48 | 132.50 | 1.69 | 131.54 |
| KMeans | fit | 1,024 | 470.96 | 149.38 | 1.71 | 150.62 |
| LinearRegression | predict | 16,384 | 90.56 | 168.44 | 14.50 | 141.85 |
| LogisticRegression | predict | 16,384 | 168.35 | 173.21 | 14.04 | 151.02 |
| KNeighborsClassifier | fit | 16,384 | 357.08 | 193.21 | 14.08 | 170.46 |
| KNeighborsRegressor | fit | 16,384 | 104.52 | 185.98 | 14.04 | 163.46 |
| PCA | transform | 16,384 | 136.96 | 173.52 | 14.00 | 133.21 |
| StandardScaler | transform | 16,384 | 189.06 | 143.02 | 14.08 | 147.77 |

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
| LinearRegression | 512 | 131.62 | 20.68 | 7.80 |
| LogisticRegression | 512 | 146.69 | 20.60 | 11.62 |
| LinearSVC | 512 | 141.27 | 21.93 | 11.46 |
| GaussianNB | 512 | 138.92 | 20.68 | 24.68 |
| DecisionTreeClassifier | 512 | 147.06 | 22.48 | 14.00 |
| DecisionTreeRegressor | 512 | 142.96 | 21.02 | 11.00 |
| GradientBoostingClassifier | 512 | 157.23 | 27.61 | 121.99 |
| GradientBoostingRegressor | 512 | 157.48 | 27.12 | 123.38 |
| PCA | 512 | 123.98 | 18.77 | 9.67 |
| StandardScaler | 512 | 124.44 | 19.02 | 9.66 |
| LinearRegression | 16,384 | 152.44 | 122.72 | 121.34 |
| LogisticRegression | 16,384 | 220.08 | 149.30 | 148.76 |
| PCA | 16,384 | 143.35 | 107.21 | 156.83 |
| StandardScaler | 16,384 | 158.67 | 125.81 | 237.41 |

Run `python benchmarks/resident.py` from a checkout with the v0.2.2 tag,
the test dependencies and an available Apple GPU. None of these timings
replace the synchronous [68 comparisons](RESULTS.md).
