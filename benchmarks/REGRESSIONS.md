# Metal regression checks

The five regressions are cases where Metal beat scikit-learn in v0.2.2 and
lost in v0.2.3. A recovery means Metal again beat scikit-learn in the
v0.2.4 [paired comparison](RESULTS.md). The other 16 cases were slower
in both earlier releases. Row counts describe the training set.

Times are medians in microseconds. Each release had its own scikit-learn
timings. The first table in each section uses the original synchronous
harness with three timed trials after warmup. Only these calls count
toward the 68 comparisons. See [all changes](METAL.md) for any new losses.

## Five regressions

Metal won 3 of 5 in the paired run. Metal latency decreased in 4 compared with v0.2.3.

| Estimator | Rows | Call | Metal 0.2.2 | Metal 0.2.3 | Metal 0.2.4 | sklearn (paired) | Winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1,024 | fit | 196.83 | 504.79 | 485.08 | 324.38 | sklearn |
| LogisticRegression | 1,024 | fit | 599.33 | 916.79 | 824.00 | 1005.54 | Metal |
| KMeans | 1,024 | predict | 109.54 | 142.67 | 151.25 | 193.12 | Metal |
| PCA | 65,536 | fit | 590.67 | 967.46 | 899.00 | 731.29 | sklearn |
| KMeans | 65,536 | predict | 199.96 | 467.42 | 169.71 | 398.38 | Metal |

### Repeated calls

This separate diagnostic repeats each short call 40 times on one estimator. Repeated calls can give a different winner. The [raw measurements](short_calls.json) include 95% bootstrap intervals for the medians.

| Estimator | Rows | Call | Metal 0.2.3 | Metal 0.2.4 | Metal p95 | sklearn |
|---|---:|---|---:|---:|---:|---:|
| LinearRegression | 1,024 | fit | 191.71 | 183.92 | 498.72 | 213.79 |
| LogisticRegression | 1,024 | fit | 574.35 | 559.52 | 598.88 | 812.23 |
| KMeans | 1,024 | predict | 127.98 | 130.75 | 453.94 | 59.71 |
| PCA | 65,536 | fit | 568.67 | 559.19 | 969.83 | 643.54 |
| KMeans | 65,536 | predict | 155.12 | 148.06 | 172.75 | 346.88 |

## Other previous losses

Metal won 0 of 16 in the paired run. Metal latency decreased in 11 compared with v0.2.3.

| Estimator | Rows | Call | Metal 0.2.2 | Metal 0.2.3 | Metal 0.2.4 | sklearn (paired) | Winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1,024 | predict | 138.50 | 426.71 | 156.92 | 41.75 | sklearn |
| LogisticRegression | 1,024 | predict | 148.38 | 451.58 | 442.08 | 67.21 | sklearn |
| LinearSVC | 1,024 | predict | 149.04 | 155.33 | 148.96 | 60.96 | sklearn |
| GaussianNB | 1,024 | predict | 226.12 | 178.75 | 171.33 | 70.33 | sklearn |
| KNeighborsClassifier | 1,024 | fit | 433.33 | 450.42 | 474.38 | 300.29 | sklearn |
| DecisionTreeClassifier | 1,024 | predict | 150.67 | 168.96 | 159.58 | 70.62 | sklearn |
| DecisionTreeRegressor | 1,024 | predict | 153.21 | 166.12 | 155.04 | 72.75 | sklearn |
| GradientBoostingClassifier | 1,024 | predict | 474.62 | 477.58 | 486.21 | 226.50 | sklearn |
| GradientBoostingRegressor | 1,024 | predict | 469.88 | 481.54 | 526.17 | 189.46 | sklearn |
| PCA | 1,024 | fit | 186.46 | 520.21 | 493.17 | 160.21 | sklearn |
| PCA | 1,024 | transform | 148.17 | 639.17 | 456.33 | 42.88 | sklearn |
| StandardScaler | 1,024 | transform | 119.54 | 152.50 | 156.79 | 45.42 | sklearn |
| LinearRegression | 65,536 | predict | 461.71 | 185.92 | 429.33 | 141.92 | sklearn |
| KNeighborsClassifier | 16,384 | fit | 621.75 | 659.04 | 620.08 | 479.29 | sklearn |
| KNeighborsRegressor | 16,384 | fit | 630.50 | 678.96 | 612.92 | 157.46 | sklearn |
| PCA | 65,536 | transform | 165.79 | 475.62 | 470.92 | 175.96 | sklearn |

### Repeated calls

This separate diagnostic repeats each short call 40 times on one estimator. Repeated calls can give a different winner. The [raw measurements](short_calls.json) include 95% bootstrap intervals for the medians.

| Estimator | Rows | Call | Metal 0.2.3 | Metal 0.2.4 | Metal p95 | sklearn |
|---|---:|---|---:|---:|---:|---:|
| LinearRegression | 1,024 | predict | 135.23 | 131.56 | 207.13 | 31.79 |
| LogisticRegression | 1,024 | predict | 122.15 | 115.42 | 153.73 | 46.06 |
| LinearSVC | 1,024 | predict | 134.88 | 126.83 | 138.47 | 45.00 |
| GaussianNB | 1,024 | predict | 127.23 | 134.46 | 150.70 | 57.17 |
| KNeighborsClassifier | 1,024 | fit | 134.40 | 132.21 | 154.81 | 216.88 |
| DecisionTreeClassifier | 1,024 | predict | 136.52 | 133.96 | 136.22 | 39.52 |
| DecisionTreeRegressor | 1,024 | predict | 142.40 | 134.21 | 174.51 | 34.00 |
| GradientBoostingClassifier | 1,024 | predict | 162.15 | 164.83 | 172.45 | 125.65 |
| GradientBoostingRegressor | 1,024 | predict | 165.02 | 166.85 | 170.89 | 123.54 |
| PCA | 1,024 | fit | 179.00 | 161.15 | 180.31 | 111.12 |
| PCA | 1,024 | transform | 127.98 | 128.98 | 234.98 | 32.35 |
| StandardScaler | 1,024 | transform | 131.92 | 124.15 | 132.15 | 35.67 |
| LinearRegression | 65,536 | predict | 164.21 | 160.79 | 179.19 | 86.19 |
| KNeighborsClassifier | 16,384 | fit | 142.35 | 145.79 | 581.24 | 383.40 |
| KNeighborsRegressor | 16,384 | fit | 157.37 | 149.48 | 361.91 | 136.54 |
| PCA | 65,536 | transform | 156.62 | 165.56 | 176.62 | 135.19 |
