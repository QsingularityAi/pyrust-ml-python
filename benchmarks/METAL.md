# Forced Metal performance since v0.2.1

Metal beat scikit-learn in 48 of 68 comparisons in the new run. Of the 22 previous misses, 17 ran faster than before and 4 beat scikit-learn. 2 earlier wins became misses.

The median speedup among the previous misses was 1.08×. 36 of 36 Metal quality scores matched the earlier run exactly.

Speedup divides the earlier Metal time by the new Metal time. A win compares with scikit-learn in the same run. These are separate runs on synthetic data. Timing variation can change the winner, especially for short operations.

[Previous measurements](https://github.com/QsingularityAi/pyrust-ml-python/blob/v0.2.1/benchmarks/results.json) · [New measurements](results.json) · [Method](RESULTS.md#method)

## Previous misses

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | predict | 0.14746 | 0.1385 | 1.065× | 0.03825 | sklearn |
| LogisticRegression | 1024 | predict | 0.32542 | 0.14838 | 2.193× | 0.06275 | sklearn |
| LinearSVC | 1024 | predict | 0.15267 | 0.14904 | 1.024× | 0.062625 | sklearn |
| GaussianNB | 1024 | predict | 0.16446 | 0.22612 | 0.727× | 0.067834 | sklearn |
| KNeighborsClassifier | 1024 | fit | 0.44046 | 0.43333 | 1.016× | 0.3145 | sklearn |
| DecisionTreeClassifier | 1024 | predict | 0.15625 | 0.15067 | 1.037× | 0.072458 | sklearn |
| DecisionTreeRegressor | 1024 | predict | 0.15079 | 0.15321 | 0.984× | 0.068458 | sklearn |
| GradientBoostingClassifier | 1024 | predict | 0.52225 | 0.47463 | 1.100× | 0.21779 | sklearn |
| GradientBoostingRegressor | 1024 | predict | 0.46842 | 0.46987 | 0.997× | 0.18604 | sklearn |
| RandomForestClassifier | 1024 | predict | 0.66054 | 0.51692 | 1.278× | 0.59146 | Metal |
| PCA | 1024 | fit | 0.19162 | 0.18646 | 1.028× | 0.14483 | sklearn |
| PCA | 1024 | transform | 0.14658 | 0.14817 | 0.989× | 0.047208 | sklearn |
| StandardScaler | 1024 | transform | 0.13775 | 0.11954 | 1.152× | 0.049833 | sklearn |
| KMeans | 1024 | predict | 0.14467 | 0.10954 | 1.321× | 0.18642 | Metal |
| LinearRegression | 65536 | predict | 0.55708 | 0.46171 | 1.207× | 0.11117 | sklearn |
| LogisticRegression | 65536 | predict | 0.288 | 0.22396 | 1.286× | 0.17554 | sklearn |
| KNeighborsClassifier | 16384 | fit | 0.62792 | 0.62175 | 1.010× | 0.49092 | sklearn |
| KNeighborsRegressor | 16384 | fit | 0.58662 | 0.6305 | 0.930× | 0.15821 | sklearn |
| PCA | 65536 | fit | 0.91167 | 0.59067 | 1.543× | 0.70237 | Metal |
| PCA | 65536 | transform | 0.20187 | 0.16579 | 1.218× | 0.15592 | sklearn |
| StandardScaler | 65536 | transform | 0.27737 | 0.21363 | 1.298× | 0.20529 | sklearn |
| KMeans | 65536 | predict | 0.51692 | 0.19996 | 2.585× | 0.39892 | Metal |

## Previous wins

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | fit | 0.2035 | 0.19683 | 1.034× | 0.27471 | Metal |
| LogisticRegression | 1024 | fit | 0.88396 | 0.59933 | 1.475× | 0.90217 | Metal |
| LinearSVC | 1024 | fit | 0.43504 | 0.45167 | 0.963× | 0.46208 | Metal |
| GaussianNB | 1024 | fit | 0.18163 | 0.18887 | 0.962× | 0.30008 | Metal |
| KNeighborsClassifier | 1024 | predict | 0.81 | 0.79917 | 1.014× | 1.0823 | Metal |
| KNeighborsRegressor | 1024 | fit | 0.13471 | 0.14025 | 0.960× | 0.22854 | Metal |
| KNeighborsRegressor | 1024 | predict | 0.70813 | 0.70883 | 0.999× | 0.85013 | Metal |
| NearestCentroid | 1024 | fit | 0.16796 | 0.46308 | 0.363× | 0.37221 | sklearn |
| NearestCentroid | 1024 | predict | 0.13042 | 0.14383 | 0.907× | 0.34083 | Metal |
| DecisionTreeClassifier | 1024 | fit | 1.0344 | 1.0146 | 1.020× | 2.0741 | Metal |
| DecisionTreeRegressor | 1024 | fit | 1.9666 | 1.9171 | 1.026× | 2.1811 | Metal |
| GradientBoostingClassifier | 1024 | fit | 2.7688 | 3.0251 | 0.915× | 22.294 | Metal |
| GradientBoostingRegressor | 1024 | fit | 2.7605 | 2.7868 | 0.991× | 19.552 | Metal |
| RandomForestClassifier | 1024 | fit | 8.2615 | 7.7943 | 1.060× | 9.6197 | Metal |
| RandomForestRegressor | 1024 | fit | 20.208 | 19.745 | 1.023× | 20.288 | Metal |
| RandomForestRegressor | 1024 | predict | 0.66129 | 0.61487 | 1.075× | 0.75971 | Metal |
| StandardScaler | 1024 | fit | 0.19142 | 0.15879 | 1.205× | 0.1925 | Metal |
| DBSCAN | 512 | fit | 0.2325 | 0.51296 | 0.453× | 0.86117 | Metal |
| AgglomerativeClustering | 512 | fit | 0.74971 | 0.71808 | 1.044× | 0.84133 | Metal |
| KMeans | 1024 | fit | 0.49721 | 0.65771 | 0.756× | 0.58242 | sklearn |
| LinearRegression | 65536 | fit | 1.0685 | 1.2184 | 0.877× | 8.3299 | Metal |
| LogisticRegression | 65536 | fit | 14.465 | 14.94 | 0.968× | 18.219 | Metal |
| LinearSVC | 65536 | fit | 8.7531 | 8.7327 | 1.002× | 29.132 | Metal |
| LinearSVC | 65536 | predict | 0.21496 | 0.24058 | 0.893× | 0.39646 | Metal |
| GaussianNB | 65536 | fit | 0.87838 | 1.0537 | 0.834× | 4.1804 | Metal |
| GaussianNB | 65536 | predict | 0.24117 | 0.24621 | 0.980× | 0.89021 | Metal |
| KNeighborsClassifier | 16384 | predict | 7.1213 | 6.2713 | 1.136× | 11.604 | Metal |
| KNeighborsRegressor | 16384 | predict | 8.6543 | 7.2009 | 1.202× | 10.645 | Metal |
| NearestCentroid | 65536 | fit | 0.67204 | 1.0685 | 0.629× | 6.684 | Metal |
| NearestCentroid | 65536 | predict | 0.17904 | 0.52404 | 0.342× | 0.78096 | Metal |
| DecisionTreeClassifier | 65536 | fit | 21.575 | 21.429 | 1.007× | 429.36 | Metal |
| DecisionTreeClassifier | 65536 | predict | 0.67054 | 0.68512 | 0.979× | 0.80083 | Metal |
| DecisionTreeRegressor | 65536 | fit | 22.458 | 21.826 | 1.029× | 397.9 | Metal |
| DecisionTreeRegressor | 65536 | predict | 0.66242 | 0.60571 | 1.094× | 0.99071 | Metal |
| GradientBoostingClassifier | 65536 | fit | 120.35 | 114.92 | 1.047× | 3691.8 | Metal |
| GradientBoostingClassifier | 65536 | predict | 1.1049 | 1.2415 | 0.890× | 3.9421 | Metal |
| GradientBoostingRegressor | 65536 | fit | 112.71 | 107.66 | 1.047× | 3701.6 | Metal |
| GradientBoostingRegressor | 65536 | predict | 1.0583 | 1.0987 | 0.963× | 3.634 | Metal |
| RandomForestClassifier | 65536 | fit | 152.23 | 147.28 | 1.034× | 1130.9 | Metal |
| RandomForestClassifier | 65536 | predict | 2.9574 | 1.4448 | 2.047× | 9.7644 | Metal |
| RandomForestRegressor | 65536 | fit | 322.33 | 310.23 | 1.039× | 3814.6 | Metal |
| RandomForestRegressor | 65536 | predict | 1.0817 | 1.1647 | 0.929× | 13.359 | Metal |
| StandardScaler | 65536 | fit | 0.66317 | 0.65463 | 1.013× | 3.6037 | Metal |
| DBSCAN | 8192 | fit | 16.99 | 18.502 | 0.918× | 70.533 | Metal |
| AgglomerativeClustering | 8192 | fit | 83.503 | 84.158 | 0.992× | 115.94 | Metal |
| KMeans | 65536 | fit | 2.427 | 2.3286 | 1.042× | 4.1407 | Metal |
