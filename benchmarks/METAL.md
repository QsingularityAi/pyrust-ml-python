# Forced Metal performance since v0.1.2

Metal beat scikit-learn in 47 of 68 comparisons in the new run. Of the 22 previous misses, 13 ran faster than before and 4 beat scikit-learn. 3 earlier wins became misses.

The median speedup among the previous misses was 1.09×. 36 of 36 Metal quality scores matched the earlier run exactly.

Speedup divides the earlier Metal time by the new Metal time. A win compares with scikit-learn in the same run. These are separate runs on synthetic data. Timing variation can change the winner, especially for short operations.

[Previous measurements](https://github.com/QsingularityAi/pyrust-ml-python/blob/v0.1.2/benchmarks/results.json) · [New measurements](results.json) · [Method](RESULTS.md#method)

## Previous misses

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | fit | 0.94783 | 0.29917 | 3.168× | 0.33058 | Metal |
| LinearRegression | 1024 | predict | 0.31162 | 0.17729 | 1.758× | 0.039583 | sklearn |
| LogisticRegression | 1024 | predict | 0.14992 | 0.16654 | 0.900× | 0.072041 | sklearn |
| LinearSVC | 1024 | fit | 0.498 | 0.41733 | 1.193× | 0.44833 | Metal |
| LinearSVC | 1024 | predict | 0.13196 | 0.14246 | 0.926× | 0.060459 | sklearn |
| GaussianNB | 1024 | predict | 0.17071 | 0.26679 | 0.640× | 0.072792 | sklearn |
| KNeighborsRegressor | 1024 | fit | 0.48171 | 0.51671 | 0.932× | 0.27046 | sklearn |
| DecisionTreeClassifier | 1024 | predict | 0.18238 | 0.15704 | 1.161× | 0.089666 | sklearn |
| DecisionTreeRegressor | 1024 | predict | 0.14383 | 0.48425 | 0.297× | 0.076584 | sklearn |
| GradientBoostingRegressor | 1024 | predict | 0.23804 | 0.57737 | 0.412× | 0.23429 | sklearn |
| PCA | 1024 | fit | 0.37658 | 0.16042 | 2.348× | 0.14379 | sklearn |
| PCA | 1024 | transform | 0.14046 | 0.14075 | 0.998× | 0.0455 | sklearn |
| StandardScaler | 1024 | transform | 0.15142 | 0.13329 | 1.136× | 0.052958 | sklearn |
| KMeans | 1024 | fit | 0.614 | 0.30446 | 2.017× | 0.45821 | Metal |
| KMeans | 1024 | predict | 0.13679 | 0.13225 | 1.034× | 0.092541 | sklearn |
| LinearRegression | 65536 | predict | 0.23012 | 0.19375 | 1.188× | 0.14279 | sklearn |
| LogisticRegression | 65536 | predict | 0.31233 | 0.21025 | 1.486× | 0.21783 | Metal |
| KNeighborsClassifier | 16384 | fit | 0.69292 | 0.67754 | 1.023× | 0.62033 | sklearn |
| KNeighborsRegressor | 16384 | fit | 0.42075 | 0.72467 | 0.581× | 0.23788 | sklearn |
| PCA | 65536 | fit | 2.0959 | 1.0842 | 1.933× | 0.9305 | sklearn |
| PCA | 65536 | transform | 0.524 | 0.37458 | 1.399× | 0.17842 | sklearn |
| StandardScaler | 65536 | transform | 0.2705 | 0.41517 | 0.652× | 0.29858 | sklearn |

## Previous wins

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LogisticRegression | 1024 | fit | 0.9095 | 1.0484 | 0.868× | 1.2727 | Metal |
| GaussianNB | 1024 | fit | 0.1735 | 0.19696 | 0.881× | 0.37562 | Metal |
| KNeighborsClassifier | 1024 | fit | 0.167 | 0.48971 | 0.341× | 0.43033 | sklearn |
| KNeighborsClassifier | 1024 | predict | 0.92483 | 0.87821 | 1.053× | 1.2141 | Metal |
| KNeighborsRegressor | 1024 | predict | 0.96783 | 0.73333 | 1.320× | 0.89821 | Metal |
| NearestCentroid | 1024 | fit | 0.16296 | 0.14208 | 1.147× | 0.451 | Metal |
| NearestCentroid | 1024 | predict | 0.11175 | 0.1255 | 0.890× | 0.37938 | Metal |
| DecisionTreeClassifier | 1024 | fit | 0.98175 | 0.70146 | 1.400× | 2.0938 | Metal |
| DecisionTreeRegressor | 1024 | fit | 1.8723 | 1.9327 | 0.969× | 2.2524 | Metal |
| GradientBoostingClassifier | 1024 | fit | 2.6687 | 3.1663 | 0.843× | 22.961 | Metal |
| GradientBoostingClassifier | 1024 | predict | 0.23875 | 0.24667 | 0.968× | 0.26446 | Metal |
| GradientBoostingRegressor | 1024 | fit | 2.5953 | 2.5428 | 1.021× | 21.351 | Metal |
| RandomForestClassifier | 1024 | fit | 8.4098 | 8.551 | 0.983× | 10.793 | Metal |
| RandomForestClassifier | 1024 | predict | 0.6 | 0.33167 | 1.809× | 0.67221 | Metal |
| RandomForestRegressor | 1024 | fit | 19.539 | 19.672 | 0.993× | 21.144 | Metal |
| RandomForestRegressor | 1024 | predict | 0.57796 | 0.60225 | 0.960× | 0.80533 | Metal |
| StandardScaler | 1024 | fit | 0.17379 | 0.46708 | 0.372× | 0.18871 | sklearn |
| DBSCAN | 512 | fit | 0.34533 | 0.49767 | 0.694× | 0.88821 | Metal |
| AgglomerativeClustering | 512 | fit | 0.68096 | 0.37058 | 1.838× | 0.80471 | Metal |
| LinearRegression | 65536 | fit | 2.2667 | 1.4012 | 1.618× | 8.2298 | Metal |
| LogisticRegression | 65536 | fit | 16.053 | 14.522 | 1.105× | 19.393 | Metal |
| LinearSVC | 65536 | fit | 9.6571 | 11.14 | 0.867× | 32.559 | Metal |
| LinearSVC | 65536 | predict | 0.25738 | 0.21708 | 1.186× | 0.43442 | Metal |
| GaussianNB | 65536 | fit | 1.0738 | 1.0357 | 1.037× | 4.4615 | Metal |
| GaussianNB | 65536 | predict | 0.28229 | 0.26571 | 1.062× | 0.98296 | Metal |
| KNeighborsClassifier | 16384 | predict | 7.4101 | 7.6912 | 0.963× | 11.074 | Metal |
| KNeighborsRegressor | 16384 | predict | 12.046 | 9.7378 | 1.237× | 11.405 | Metal |
| NearestCentroid | 65536 | fit | 0.95621 | 0.73475 | 1.301× | 7.2427 | Metal |
| NearestCentroid | 65536 | predict | 0.2345 | 0.16667 | 1.407× | 1.2143 | Metal |
| DecisionTreeClassifier | 65536 | fit | 21.946 | 22.078 | 0.994× | 448.62 | Metal |
| DecisionTreeClassifier | 65536 | predict | 0.60533 | 0.805 | 0.752× | 0.9395 | Metal |
| DecisionTreeRegressor | 65536 | fit | 22.337 | 21.832 | 1.023× | 410.49 | Metal |
| DecisionTreeRegressor | 65536 | predict | 0.70237 | 0.64612 | 1.087× | 1.1705 | Metal |
| GradientBoostingClassifier | 65536 | fit | 129.05 | 123.63 | 1.044× | 3832.6 | Metal |
| GradientBoostingClassifier | 65536 | predict | 1.5895 | 1.0693 | 1.486× | 3.913 | Metal |
| GradientBoostingRegressor | 65536 | fit | 119.1 | 117.65 | 1.012× | 3818.7 | Metal |
| GradientBoostingRegressor | 65536 | predict | 1.5974 | 0.99038 | 1.613× | 3.7256 | Metal |
| RandomForestClassifier | 65536 | fit | 148.57 | 156.13 | 0.952× | 1193.8 | Metal |
| RandomForestClassifier | 65536 | predict | 3.0353 | 3.099 | 0.979× | 10.363 | Metal |
| RandomForestRegressor | 65536 | fit | 312.83 | 324.21 | 0.965× | 3969.9 | Metal |
| RandomForestRegressor | 65536 | predict | 1.5919 | 1.0635 | 1.497× | 14.061 | Metal |
| StandardScaler | 65536 | fit | 0.89767 | 0.81246 | 1.105× | 4.8323 | Metal |
| DBSCAN | 8192 | fit | 16.47 | 22.901 | 0.719× | 71.822 | Metal |
| AgglomerativeClustering | 8192 | fit | 78.121 | 99.731 | 0.783× | 121.93 | Metal |
| KMeans | 65536 | fit | 2.0953 | 3.1098 | 0.674× | 4.3604 | Metal |
| KMeans | 65536 | predict | 0.23175 | 0.46375 | 0.500× | 0.42379 | sklearn |
