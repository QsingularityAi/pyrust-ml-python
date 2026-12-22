# Metal regression checks

The two regressions are cases where Metal beat scikit-learn in v0.2.1 and
lost in v0.2.2. A recovery means Metal again beat scikit-learn in the
v0.2.3 [paired comparison](RESULTS.md). The other 18 cases were slower
in both earlier releases. Row counts describe the training set.

Times are medians in microseconds. Each release had its own scikit-learn
timings. The first table in each section uses the original synchronous
harness with three timed trials after warmup. Only these calls count
toward the 68 comparisons. See [all changes](METAL.md) for any new losses.

## Two regressions

Metal won 2 of 2 in the paired run. Metal latency decreased in 2 compared with v0.2.2.

| Estimator | Rows | Call | Metal 0.2.1 | Metal 0.2.2 | Metal 0.2.3 | sklearn (paired) | Winner |
|---|---:|---|---:|---:|---:|---:|---|
| NearestCentroid | 1,024 | fit | 167.96 | 463.08 | 160.54 | 318.17 | Metal |
| KMeans | 1,024 | fit | 497.21 | 657.71 | 468.88 | 659.96 | Metal |

### Repeated calls

This separate diagnostic repeats each short call 40 times on one estimator. Repeated calls can give a different winner. The [raw measurements](short_calls.json) include 95% bootstrap intervals for the medians.

| Estimator | Rows | Call | Metal 0.2.2 | Metal 0.2.3 | Metal p95 | sklearn |
|---|---:|---|---:|---:|---:|---:|
| NearestCentroid | 1,024 | fit | 144.75 | 135.75 | 196.26 | 260.35 |
| KMeans | 1,024 | fit | 274.23 | 147.83 | 180.07 | 447.71 |

## Other previous losses

Metal won 2 of 18 in the paired run. Metal latency decreased in 4 compared with v0.2.2.

| Estimator | Rows | Call | Metal 0.2.1 | Metal 0.2.2 | Metal 0.2.3 | sklearn (paired) | Winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1,024 | predict | 147.46 | 138.50 | 426.71 | 41.83 | sklearn |
| LogisticRegression | 1,024 | predict | 325.42 | 148.38 | 451.58 | 64.00 | sklearn |
| LinearSVC | 1,024 | predict | 152.67 | 149.04 | 155.33 | 63.83 | sklearn |
| GaussianNB | 1,024 | predict | 164.46 | 226.12 | 178.75 | 66.54 | sklearn |
| KNeighborsClassifier | 1,024 | fit | 440.46 | 433.33 | 450.42 | 323.50 | sklearn |
| DecisionTreeClassifier | 1,024 | predict | 156.25 | 150.67 | 168.96 | 70.62 | sklearn |
| DecisionTreeRegressor | 1,024 | predict | 150.79 | 153.21 | 166.12 | 72.46 | sklearn |
| GradientBoostingClassifier | 1,024 | predict | 522.25 | 474.62 | 477.58 | 232.88 | sklearn |
| GradientBoostingRegressor | 1,024 | predict | 468.42 | 469.88 | 481.54 | 200.54 | sklearn |
| PCA | 1,024 | fit | 191.62 | 186.46 | 520.21 | 181.50 | sklearn |
| PCA | 1,024 | transform | 146.58 | 148.17 | 639.17 | 43.67 | sklearn |
| StandardScaler | 1,024 | transform | 137.75 | 119.54 | 152.50 | 49.92 | sklearn |
| LinearRegression | 65,536 | predict | 557.08 | 461.71 | 185.92 | 149.88 | sklearn |
| LogisticRegression | 65,536 | predict | 288.00 | 223.96 | 214.17 | 217.62 | Metal |
| KNeighborsClassifier | 16,384 | fit | 627.92 | 621.75 | 659.04 | 620.17 | sklearn |
| KNeighborsRegressor | 16,384 | fit | 586.62 | 630.50 | 678.96 | 248.88 | sklearn |
| PCA | 65,536 | transform | 201.88 | 165.79 | 475.62 | 164.96 | sklearn |
| StandardScaler | 65,536 | transform | 277.38 | 213.62 | 181.92 | 254.67 | Metal |

### Repeated calls

This separate diagnostic repeats each short call 40 times on one estimator. Repeated calls can give a different winner. The [raw measurements](short_calls.json) include 95% bootstrap intervals for the medians.

| Estimator | Rows | Call | Metal 0.2.2 | Metal 0.2.3 | Metal p95 | sklearn |
|---|---:|---|---:|---:|---:|---:|
| LinearRegression | 1,024 | predict | 135.58 | 135.23 | 153.62 | 33.58 |
| LogisticRegression | 1,024 | predict | 116.35 | 122.15 | 167.26 | 46.77 |
| LinearSVC | 1,024 | predict | 127.02 | 134.88 | 263.42 | 46.73 |
| GaussianNB | 1,024 | predict | 136.40 | 127.23 | 145.49 | 58.90 |
| KNeighborsClassifier | 1,024 | fit | 151.40 | 134.40 | 172.50 | 221.90 |
| DecisionTreeClassifier | 1,024 | predict | 134.90 | 136.52 | 1249.32 | 37.69 |
| DecisionTreeRegressor | 1,024 | predict | 133.08 | 142.40 | 717.89 | 31.10 |
| GradientBoostingClassifier | 1,024 | predict | 164.58 | 162.15 | 172.72 | 127.23 |
| GradientBoostingRegressor | 1,024 | predict | 167.67 | 165.02 | 174.96 | 123.67 |
| PCA | 1,024 | fit | 169.96 | 179.00 | 256.52 | 114.48 |
| PCA | 1,024 | transform | 128.40 | 127.98 | 1414.97 | 34.04 |
| StandardScaler | 1,024 | transform | 136.46 | 131.92 | 1535.33 | 40.75 |
| LinearRegression | 65,536 | predict | 162.85 | 164.21 | 178.17 | 86.54 |
| LogisticRegression | 65,536 | predict | 191.52 | 178.92 | 190.28 | 156.02 |
| KNeighborsClassifier | 16,384 | fit | 138.21 | 142.35 | 270.54 | 375.65 |
| KNeighborsRegressor | 16,384 | fit | 146.85 | 157.37 | 191.87 | 108.44 |
| PCA | 65,536 | transform | 165.67 | 156.62 | 353.84 | 137.85 |
| StandardScaler | 65,536 | transform | 197.33 | 173.67 | 717.08 | 184.83 |
