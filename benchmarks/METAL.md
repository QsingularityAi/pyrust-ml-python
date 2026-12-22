# Forced Metal performance since v0.2.2

Metal beat scikit-learn in 47 of 68 comparisons in the new run. Of the 20 previous misses, 6 ran faster than before and 4 beat scikit-learn. 5 earlier wins became misses.

The median speedup among the previous misses was 0.95×. 36 of 36 Metal quality scores matched the earlier run exactly.

Speedup divides the earlier Metal time by the new Metal time. A win compares with scikit-learn in the same run. These are separate runs on synthetic data. Timing variation can change the winner, especially for short operations.

[Previous measurements](https://github.com/QsingularityAi/pyrust-ml-python/blob/v0.2.2/benchmarks/results.json) · [New measurements](results.json) · [Method](RESULTS.md#method)

## Previous misses

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | predict | 0.1385 | 0.42671 | 0.325× | 0.041833 | sklearn |
| LogisticRegression | 1024 | predict | 0.14838 | 0.45158 | 0.329× | 0.064 | sklearn |
| LinearSVC | 1024 | predict | 0.14904 | 0.15533 | 0.959× | 0.063834 | sklearn |
| GaussianNB | 1024 | predict | 0.22612 | 0.17875 | 1.265× | 0.066542 | sklearn |
| KNeighborsClassifier | 1024 | fit | 0.43333 | 0.45042 | 0.962× | 0.3235 | sklearn |
| NearestCentroid | 1024 | fit | 0.46308 | 0.16054 | 2.884× | 0.31817 | Metal |
| DecisionTreeClassifier | 1024 | predict | 0.15067 | 0.16896 | 0.892× | 0.070625 | sklearn |
| DecisionTreeRegressor | 1024 | predict | 0.15321 | 0.16612 | 0.922× | 0.072459 | sklearn |
| GradientBoostingClassifier | 1024 | predict | 0.47463 | 0.47758 | 0.994× | 0.23287 | sklearn |
| GradientBoostingRegressor | 1024 | predict | 0.46987 | 0.48154 | 0.976× | 0.20054 | sklearn |
| PCA | 1024 | fit | 0.18646 | 0.52021 | 0.358× | 0.1815 | sklearn |
| PCA | 1024 | transform | 0.14817 | 0.63917 | 0.232× | 0.043667 | sklearn |
| StandardScaler | 1024 | transform | 0.11954 | 0.1525 | 0.784× | 0.049916 | sklearn |
| KMeans | 1024 | fit | 0.65771 | 0.46887 | 1.403× | 0.65996 | Metal |
| LinearRegression | 65536 | predict | 0.46171 | 0.18592 | 2.483× | 0.14988 | sklearn |
| LogisticRegression | 65536 | predict | 0.22396 | 0.21417 | 1.046× | 0.21763 | Metal |
| KNeighborsClassifier | 16384 | fit | 0.62175 | 0.65904 | 0.943× | 0.62017 | sklearn |
| KNeighborsRegressor | 16384 | fit | 0.6305 | 0.67896 | 0.929× | 0.24888 | sklearn |
| PCA | 65536 | transform | 0.16579 | 0.47563 | 0.349× | 0.16496 | sklearn |
| StandardScaler | 65536 | transform | 0.21363 | 0.18192 | 1.174× | 0.25467 | Metal |

## Previous wins

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | fit | 0.19683 | 0.50479 | 0.390× | 0.30808 | sklearn |
| LogisticRegression | 1024 | fit | 0.59933 | 0.91679 | 0.654× | 0.897 | sklearn |
| LinearSVC | 1024 | fit | 0.45167 | 0.45404 | 0.995× | 0.48462 | Metal |
| GaussianNB | 1024 | fit | 0.18887 | 0.20312 | 0.930× | 0.29954 | Metal |
| KNeighborsClassifier | 1024 | predict | 0.79917 | 0.79692 | 1.003× | 1.146 | Metal |
| KNeighborsRegressor | 1024 | fit | 0.14025 | 0.13637 | 1.028× | 0.25517 | Metal |
| KNeighborsRegressor | 1024 | predict | 0.70883 | 0.71742 | 0.988× | 0.93233 | Metal |
| NearestCentroid | 1024 | predict | 0.14383 | 0.13221 | 1.088× | 0.39329 | Metal |
| DecisionTreeClassifier | 1024 | fit | 1.0146 | 1.195 | 0.849× | 2.1209 | Metal |
| DecisionTreeRegressor | 1024 | fit | 1.9171 | 1.982 | 0.967× | 2.2643 | Metal |
| GradientBoostingClassifier | 1024 | fit | 3.0251 | 3.0243 | 1.000× | 22.693 | Metal |
| GradientBoostingRegressor | 1024 | fit | 2.7868 | 2.85 | 0.978× | 20.494 | Metal |
| RandomForestClassifier | 1024 | fit | 7.7943 | 8.393 | 0.929× | 10.211 | Metal |
| RandomForestClassifier | 1024 | predict | 0.51692 | 0.59971 | 0.862× | 0.63046 | Metal |
| RandomForestRegressor | 1024 | fit | 19.745 | 20.281 | 0.974× | 20.628 | Metal |
| RandomForestRegressor | 1024 | predict | 0.61487 | 0.62179 | 0.989× | 0.75696 | Metal |
| StandardScaler | 1024 | fit | 0.15879 | 0.16379 | 0.969× | 0.21792 | Metal |
| DBSCAN | 512 | fit | 0.51296 | 0.53287 | 0.963× | 0.88075 | Metal |
| AgglomerativeClustering | 512 | fit | 0.71808 | 0.69379 | 1.035× | 0.827 | Metal |
| KMeans | 1024 | predict | 0.10954 | 0.14267 | 0.768× | 0.13396 | sklearn |
| LinearRegression | 65536 | fit | 1.2184 | 1.2461 | 0.978× | 8.4645 | Metal |
| LogisticRegression | 65536 | fit | 14.94 | 13.904 | 1.075× | 19.77 | Metal |
| LinearSVC | 65536 | fit | 8.7327 | 10.175 | 0.858× | 32.422 | Metal |
| LinearSVC | 65536 | predict | 0.24058 | 0.2085 | 1.154× | 0.44675 | Metal |
| GaussianNB | 65536 | fit | 1.0537 | 0.86008 | 1.225× | 4.4227 | Metal |
| GaussianNB | 65536 | predict | 0.24621 | 0.22167 | 1.111× | 0.93429 | Metal |
| KNeighborsClassifier | 16384 | predict | 6.2713 | 7.5195 | 0.834× | 11.816 | Metal |
| KNeighborsRegressor | 16384 | predict | 7.2009 | 7.8741 | 0.915× | 10.712 | Metal |
| NearestCentroid | 65536 | fit | 1.0685 | 0.71154 | 1.502× | 6.9975 | Metal |
| NearestCentroid | 65536 | predict | 0.52404 | 0.18033 | 2.906× | 0.93525 | Metal |
| DecisionTreeClassifier | 65536 | fit | 21.429 | 21.896 | 0.979× | 435.94 | Metal |
| DecisionTreeClassifier | 65536 | predict | 0.68512 | 0.71496 | 0.958× | 0.83958 | Metal |
| DecisionTreeRegressor | 65536 | fit | 21.826 | 23.157 | 0.942× | 414.52 | Metal |
| DecisionTreeRegressor | 65536 | predict | 0.60571 | 0.68808 | 0.880× | 1.0668 | Metal |
| GradientBoostingClassifier | 65536 | fit | 114.92 | 125.12 | 0.918× | 3794.7 | Metal |
| GradientBoostingClassifier | 65536 | predict | 1.2415 | 1.0046 | 1.236× | 3.9883 | Metal |
| GradientBoostingRegressor | 65536 | fit | 107.66 | 114.1 | 0.944× | 3825.9 | Metal |
| GradientBoostingRegressor | 65536 | predict | 1.0987 | 1.025 | 1.072× | 3.7619 | Metal |
| RandomForestClassifier | 65536 | fit | 147.28 | 157.07 | 0.938× | 1165 | Metal |
| RandomForestClassifier | 65536 | predict | 1.4448 | 1.4675 | 0.985× | 10.565 | Metal |
| RandomForestRegressor | 65536 | fit | 310.23 | 320.77 | 0.967× | 3863.6 | Metal |
| RandomForestRegressor | 65536 | predict | 1.1647 | 1.2725 | 0.915× | 13.872 | Metal |
| PCA | 65536 | fit | 0.59067 | 0.96746 | 0.611× | 0.699 | sklearn |
| StandardScaler | 65536 | fit | 0.65463 | 0.71762 | 0.912× | 3.9285 | Metal |
| DBSCAN | 8192 | fit | 18.502 | 19.113 | 0.968× | 70.45 | Metal |
| AgglomerativeClustering | 8192 | fit | 84.158 | 91.112 | 0.924× | 120.18 | Metal |
| KMeans | 65536 | fit | 2.3286 | 1.5358 | 1.516× | 4.0792 | Metal |
| KMeans | 65536 | predict | 0.19996 | 0.46742 | 0.428× | 0.39771 | sklearn |
