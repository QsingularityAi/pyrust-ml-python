# Forced Metal performance since v0.2.0

Metal beat scikit-learn in 46 of 68 comparisons in the new run. Of the 17 previous misses, 10 ran faster than before and 1 beat scikit-learn. 6 earlier wins became misses.

The median speedup among the previous misses was 1.07×. 36 of 36 Metal quality scores matched the earlier run exactly.

Speedup divides the earlier Metal time by the new Metal time. A win compares with scikit-learn in the same run. These are separate runs on synthetic data. Timing variation can change the winner, especially for short operations.

[Previous measurements](https://github.com/QsingularityAi/pyrust-ml-python/blob/v0.2.0/benchmarks/results.json) · [New measurements](results.json) · [Method](RESULTS.md#method)

## Previous misses

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | predict | 0.25446 | 0.14746 | 1.726× | 0.038833 | sklearn |
| LogisticRegression | 1024 | predict | 0.199 | 0.32542 | 0.612× | 0.067959 | sklearn |
| LinearSVC | 1024 | predict | 0.15221 | 0.15267 | 0.997× | 0.06 | sklearn |
| GaussianNB | 1024 | predict | 0.15717 | 0.16446 | 0.956× | 0.066959 | sklearn |
| DecisionTreeClassifier | 1024 | predict | 0.16721 | 0.15625 | 1.070× | 0.064875 | sklearn |
| DecisionTreeRegressor | 1024 | predict | 0.16262 | 0.15079 | 1.078× | 0.072875 | sklearn |
| GradientBoostingClassifier | 1024 | predict | 0.64892 | 0.52225 | 1.243× | 0.22529 | sklearn |
| PCA | 1024 | fit | 0.165 | 0.19162 | 0.861× | 0.16162 | sklearn |
| PCA | 1024 | transform | 0.11608 | 0.14658 | 0.792× | 0.049667 | sklearn |
| StandardScaler | 1024 | fit | 0.47571 | 0.19142 | 2.485× | 0.24421 | Metal |
| StandardScaler | 1024 | transform | 0.45196 | 0.13775 | 3.281× | 0.050208 | sklearn |
| LinearRegression | 65536 | predict | 0.18517 | 0.55708 | 0.332× | 0.14688 | sklearn |
| LogisticRegression | 65536 | predict | 0.25929 | 0.288 | 0.900× | 0.2095 | sklearn |
| KNeighborsRegressor | 16384 | fit | 0.62062 | 0.58662 | 1.058× | 0.22971 | sklearn |
| PCA | 65536 | fit | 1.0704 | 0.91167 | 1.174× | 0.67825 | sklearn |
| PCA | 65536 | transform | 0.28413 | 0.20187 | 1.407× | 0.17096 | sklearn |
| StandardScaler | 65536 | transform | 0.42625 | 0.27737 | 1.537× | 0.26683 | sklearn |

## Previous wins

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | fit | 0.20021 | 0.2035 | 0.984× | 0.28033 | Metal |
| LogisticRegression | 1024 | fit | 0.88162 | 0.88396 | 0.997× | 0.90533 | Metal |
| LinearSVC | 1024 | fit | 0.47521 | 0.43504 | 1.092× | 0.46879 | Metal |
| GaussianNB | 1024 | fit | 0.18088 | 0.18163 | 0.996× | 0.29996 | Metal |
| KNeighborsClassifier | 1024 | fit | 0.15029 | 0.44046 | 0.341× | 0.32979 | sklearn |
| KNeighborsClassifier | 1024 | predict | 0.84996 | 0.81 | 1.049× | 1.0548 | Metal |
| KNeighborsRegressor | 1024 | fit | 0.14012 | 0.13471 | 1.040× | 0.20567 | Metal |
| KNeighborsRegressor | 1024 | predict | 0.74842 | 0.70813 | 1.057× | 0.82733 | Metal |
| NearestCentroid | 1024 | fit | 0.17525 | 0.16796 | 1.043× | 0.41321 | Metal |
| NearestCentroid | 1024 | predict | 0.1385 | 0.13042 | 1.062× | 0.30075 | Metal |
| DecisionTreeClassifier | 1024 | fit | 0.80108 | 1.0344 | 0.774× | 2.0714 | Metal |
| DecisionTreeRegressor | 1024 | fit | 1.9963 | 1.9666 | 1.015× | 2.1912 | Metal |
| GradientBoostingClassifier | 1024 | fit | 2.6624 | 2.7688 | 0.962× | 22.462 | Metal |
| GradientBoostingRegressor | 1024 | fit | 3.052 | 2.7605 | 1.106× | 20.821 | Metal |
| GradientBoostingRegressor | 1024 | predict | 0.20913 | 0.46842 | 0.446× | 0.19746 | sklearn |
| RandomForestClassifier | 1024 | fit | 8.5555 | 8.2615 | 1.036× | 10.125 | Metal |
| RandomForestClassifier | 1024 | predict | 0.38371 | 0.66054 | 0.581× | 0.60121 | sklearn |
| RandomForestRegressor | 1024 | fit | 20.262 | 20.208 | 1.003× | 21.403 | Metal |
| RandomForestRegressor | 1024 | predict | 0.58004 | 0.66129 | 0.877× | 0.78579 | Metal |
| DBSCAN | 512 | fit | 0.31725 | 0.2325 | 1.365× | 0.88454 | Metal |
| AgglomerativeClustering | 512 | fit | 0.6235 | 0.74971 | 0.832× | 0.851 | Metal |
| KMeans | 1024 | fit | 0.60337 | 0.49721 | 1.214× | 0.59075 | Metal |
| KMeans | 1024 | predict | 0.12571 | 0.14467 | 0.869× | 0.13662 | sklearn |
| LinearRegression | 65536 | fit | 1.1837 | 1.0685 | 1.108× | 8.4383 | Metal |
| LogisticRegression | 65536 | fit | 15.187 | 14.465 | 1.050× | 19.373 | Metal |
| LinearSVC | 65536 | fit | 9.3857 | 8.7531 | 1.072× | 31.148 | Metal |
| LinearSVC | 65536 | predict | 0.22875 | 0.21496 | 1.064× | 0.43588 | Metal |
| GaussianNB | 65536 | fit | 0.99392 | 0.87838 | 1.132× | 4.3904 | Metal |
| GaussianNB | 65536 | predict | 0.27354 | 0.24117 | 1.134× | 0.94571 | Metal |
| KNeighborsClassifier | 16384 | fit | 0.27525 | 0.62792 | 0.438× | 0.58637 | sklearn |
| KNeighborsClassifier | 16384 | predict | 7.8396 | 7.1213 | 1.101× | 10.961 | Metal |
| KNeighborsRegressor | 16384 | predict | 9.1781 | 8.6543 | 1.061× | 11.238 | Metal |
| NearestCentroid | 65536 | fit | 0.71862 | 0.67204 | 1.069× | 6.469 | Metal |
| NearestCentroid | 65536 | predict | 0.16104 | 0.17904 | 0.899× | 0.75796 | Metal |
| DecisionTreeClassifier | 65536 | fit | 22.022 | 21.575 | 1.021× | 444.87 | Metal |
| DecisionTreeClassifier | 65536 | predict | 0.53221 | 0.67054 | 0.794× | 0.84237 | Metal |
| DecisionTreeRegressor | 65536 | fit | 23.128 | 22.458 | 1.030× | 412.06 | Metal |
| DecisionTreeRegressor | 65536 | predict | 0.62392 | 0.66242 | 0.942× | 1.0645 | Metal |
| GradientBoostingClassifier | 65536 | fit | 125.33 | 120.35 | 1.041× | 3828 | Metal |
| GradientBoostingClassifier | 65536 | predict | 0.87483 | 1.1049 | 0.792× | 4.1118 | Metal |
| GradientBoostingRegressor | 65536 | fit | 122.59 | 112.71 | 1.088× | 3814.4 | Metal |
| GradientBoostingRegressor | 65536 | predict | 0.99496 | 1.0583 | 0.940× | 3.7576 | Metal |
| RandomForestClassifier | 65536 | fit | 151.93 | 152.23 | 0.998× | 1175.7 | Metal |
| RandomForestClassifier | 65536 | predict | 3.0747 | 2.9574 | 1.040× | 10.158 | Metal |
| RandomForestRegressor | 65536 | fit | 324.38 | 322.33 | 1.006× | 3914 | Metal |
| RandomForestRegressor | 65536 | predict | 1.1482 | 1.0817 | 1.061× | 13.158 | Metal |
| StandardScaler | 65536 | fit | 0.38817 | 0.66317 | 0.585× | 3.9203 | Metal |
| DBSCAN | 8192 | fit | 17.307 | 16.99 | 1.019× | 71.733 | Metal |
| AgglomerativeClustering | 8192 | fit | 84.089 | 83.503 | 1.007× | 118.32 | Metal |
| KMeans | 65536 | fit | 2.2884 | 2.427 | 0.943× | 4.2366 | Metal |
| KMeans | 65536 | predict | 0.22867 | 0.51692 | 0.442× | 0.37367 | sklearn |
