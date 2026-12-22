# Metal regression checks

The six regressions are cases where Metal beat scikit-learn in v0.2.0 and
lost in v0.2.1. A recovery means Metal again beat scikit-learn in the
v0.2.2 [paired comparison](RESULTS.md). The other 16 cases were slower
in both earlier releases. Row counts describe the training set.

Times are medians in microseconds. Each release had its own scikit-learn
timings. The first table in each section uses the original synchronous
harness with three timed trials after warmup. Only these calls count
toward the 68 comparisons. See [all changes](METAL.md) for any new losses.

## Six regressions

Metal won 3 of 6 in the paired run. Metal latency decreased in 5 compared with v0.2.1.

| Estimator | Rows | Call | Metal 0.2.0 | Metal 0.2.1 | Metal 0.2.2 | sklearn (paired) | Winner |
|---|---:|---|---:|---:|---:|---:|---|
| KNeighborsClassifier | 1,024 | fit | 150.29 | 440.46 | 433.33 | 314.50 | sklearn |
| GradientBoostingRegressor | 1,024 | predict | 209.12 | 468.42 | 469.88 | 186.04 | sklearn |
| RandomForestClassifier | 1,024 | predict | 383.71 | 660.54 | 516.92 | 591.46 | Metal |
| KMeans | 1,024 | predict | 125.71 | 144.67 | 109.54 | 186.42 | Metal |
| KNeighborsClassifier | 16,384 | fit | 275.25 | 627.92 | 621.75 | 490.92 | sklearn |
| KMeans | 65,536 | predict | 228.67 | 516.92 | 199.96 | 398.92 | Metal |

### Repeated calls

This separate diagnostic repeats each short call 40 times on one estimator. Repeated calls can give a different winner. The [raw measurements](short_calls.json) include 95% bootstrap intervals for the medians.

| Estimator | Rows | Call | Metal 0.2.1 | Metal 0.2.2 | Metal p95 | sklearn |
|---|---:|---|---:|---:|---:|---:|
| KNeighborsClassifier | 1,024 | fit | 112.81 | 151.40 | 158.59 | 213.44 |
| GradientBoostingRegressor | 1,024 | predict | 123.75 | 167.67 | 175.89 | 123.40 |
| RandomForestClassifier | 1,024 | predict | 242.85 | 172.48 | 217.86 | 419.25 |
| KMeans | 1,024 | predict | 130.06 | 128.10 | 131.56 | 58.06 |
| KNeighborsClassifier | 16,384 | fit | 216.71 | 138.21 | 155.41 | 371.85 |
| KMeans | 65,536 | predict | 200.83 | 145.42 | 177.00 | 377.42 |

## Other previous losses

Metal won 1 of 16 in the paired run. Metal latency decreased in 12 compared with v0.2.1.

| Estimator | Rows | Call | Metal 0.2.0 | Metal 0.2.1 | Metal 0.2.2 | sklearn (paired) | Winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1,024 | predict | 254.46 | 147.46 | 138.50 | 38.25 | sklearn |
| LogisticRegression | 1,024 | predict | 199.00 | 325.42 | 148.38 | 62.75 | sklearn |
| LinearSVC | 1,024 | predict | 152.21 | 152.67 | 149.04 | 62.62 | sklearn |
| GaussianNB | 1,024 | predict | 157.17 | 164.46 | 226.12 | 67.83 | sklearn |
| DecisionTreeClassifier | 1,024 | predict | 167.21 | 156.25 | 150.67 | 72.46 | sklearn |
| DecisionTreeRegressor | 1,024 | predict | 162.62 | 150.79 | 153.21 | 68.46 | sklearn |
| GradientBoostingClassifier | 1,024 | predict | 648.92 | 522.25 | 474.62 | 217.79 | sklearn |
| PCA | 1,024 | fit | 165.00 | 191.62 | 186.46 | 144.83 | sklearn |
| PCA | 1,024 | transform | 116.08 | 146.58 | 148.17 | 47.21 | sklearn |
| StandardScaler | 1,024 | transform | 451.96 | 137.75 | 119.54 | 49.83 | sklearn |
| LinearRegression | 65,536 | predict | 185.17 | 557.08 | 461.71 | 111.17 | sklearn |
| LogisticRegression | 65,536 | predict | 259.29 | 288.00 | 223.96 | 175.54 | sklearn |
| KNeighborsRegressor | 16,384 | fit | 620.62 | 586.62 | 630.50 | 158.21 | sklearn |
| PCA | 65,536 | fit | 1070.38 | 911.67 | 590.67 | 702.38 | Metal |
| PCA | 65,536 | transform | 284.12 | 201.88 | 165.79 | 155.92 | sklearn |
| StandardScaler | 65,536 | transform | 426.25 | 277.38 | 213.62 | 205.29 | sklearn |

### Repeated calls

This separate diagnostic repeats each short call 40 times on one estimator. Repeated calls can give a different winner. The [raw measurements](short_calls.json) include 95% bootstrap intervals for the medians.

| Estimator | Rows | Call | Metal 0.2.1 | Metal 0.2.2 | Metal p95 | sklearn |
|---|---:|---|---:|---:|---:|---:|
| LinearRegression | 1,024 | predict | 122.96 | 135.58 | 149.85 | 30.92 |
| LogisticRegression | 1,024 | predict | 119.58 | 116.35 | 161.02 | 47.00 |
| LinearSVC | 1,024 | predict | 125.90 | 127.02 | 129.28 | 53.75 |
| GaussianNB | 1,024 | predict | 132.73 | 136.40 | 155.46 | 56.96 |
| DecisionTreeClassifier | 1,024 | predict | 135.10 | 134.90 | 158.57 | 39.19 |
| DecisionTreeRegressor | 1,024 | predict | 131.69 | 133.08 | 169.20 | 33.85 |
| GradientBoostingClassifier | 1,024 | predict | 145.19 | 164.58 | 169.96 | 122.79 |
| PCA | 1,024 | fit | 161.06 | 169.96 | 178.16 | 116.46 |
| PCA | 1,024 | transform | 121.83 | 128.40 | 154.73 | 32.15 |
| StandardScaler | 1,024 | transform | 112.87 | 136.46 | 152.34 | 35.67 |
| LinearRegression | 65,536 | predict | 206.46 | 162.85 | 173.13 | 85.67 |
| LogisticRegression | 65,536 | predict | 203.40 | 191.52 | 199.30 | 159.94 |
| KNeighborsRegressor | 16,384 | fit | 219.12 | 146.85 | 191.56 | 107.35 |
| PCA | 65,536 | fit | 600.65 | 570.54 | 589.42 | 636.60 |
| PCA | 65,536 | transform | 196.79 | 165.67 | 182.10 | 135.12 |
| StandardScaler | 65,536 | transform | 268.48 | 197.33 | 205.98 | 185.56 |
