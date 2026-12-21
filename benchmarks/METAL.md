# Forced Metal performance since v0.1.1

Metal beat scikit-learn in 46 of 68 comparisons in the new run. Of the 35 previous misses, 34 ran faster than before and 13 beat scikit-learn. 0 earlier wins became misses.

The median speedup among the previous misses was 1.61×. 36 of 36 Metal quality scores matched the earlier run exactly.

Speedup divides the earlier Metal time by the new Metal time. A win compares with scikit-learn in the same run. These are separate runs on synthetic data. Timing variation can change the winner, especially for short operations.

[Previous measurements](https://github.com/QsingularityAi/pyrust-ml-python/blob/v0.1.1/benchmarks/results.json) · [New measurements](results.json) · [Method](RESULTS.md#method)

## Previous misses

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | fit | 0.73033 | 0.94783 | 0.771× | 0.36979 | sklearn |
| LinearRegression | 1024 | predict | 0.43754 | 0.31162 | 1.404× | 0.042875 | sklearn |
| LogisticRegression | 1024 | fit | 4.2457 | 0.9095 | 4.668× | 1.0892 | Metal |
| LogisticRegression | 1024 | predict | 0.23904 | 0.14992 | 1.594× | 0.073958 | sklearn |
| LinearSVC | 1024 | fit | 4.7534 | 0.498 | 9.545× | 0.46887 | sklearn |
| LinearSVC | 1024 | predict | 0.22871 | 0.13196 | 1.733× | 0.06425 | sklearn |
| GaussianNB | 1024 | fit | 0.69167 | 0.1735 | 3.987× | 0.32142 | Metal |
| GaussianNB | 1024 | predict | 0.25488 | 0.17071 | 1.493× | 0.069209 | sklearn |
| KNeighborsRegressor | 1024 | fit | 0.50983 | 0.48171 | 1.058× | 0.34654 | sklearn |
| KNeighborsRegressor | 1024 | predict | 1.2781 | 0.96783 | 1.321× | 1.0612 | Metal |
| DecisionTreeClassifier | 1024 | predict | 0.24817 | 0.18238 | 1.361× | 0.068041 | sklearn |
| DecisionTreeRegressor | 1024 | predict | 0.24008 | 0.14383 | 1.669× | 0.0735 | sklearn |
| GradientBoostingClassifier | 1024 | predict | 0.59133 | 0.23875 | 2.477× | 0.26054 | Metal |
| GradientBoostingRegressor | 1024 | predict | 0.743 | 0.23804 | 3.121× | 0.19754 | sklearn |
| RandomForestClassifier | 1024 | predict | 0.69658 | 0.6 | 1.161× | 0.63833 | Metal |
| RandomForestRegressor | 1024 | predict | 0.76392 | 0.57796 | 1.322× | 0.75613 | Metal |
| PCA | 1024 | fit | 0.7915 | 0.37658 | 2.102× | 0.14325 | sklearn |
| PCA | 1024 | transform | 0.46204 | 0.14046 | 3.290× | 0.046833 | sklearn |
| StandardScaler | 1024 | fit | 0.80592 | 0.17379 | 4.637× | 0.19062 | Metal |
| StandardScaler | 1024 | transform | 0.23967 | 0.15142 | 1.583× | 0.049541 | sklearn |
| AgglomerativeClustering | 512 | fit | 0.82783 | 0.68096 | 1.216× | 0.78542 | Metal |
| KMeans | 1024 | fit | 0.64863 | 0.614 | 1.056× | 0.48121 | sklearn |
| KMeans | 1024 | predict | 0.22129 | 0.13679 | 1.618× | 0.083584 | sklearn |
| LinearRegression | 65536 | predict | 0.43962 | 0.23012 | 1.910× | 0.133 | sklearn |
| LogisticRegression | 65536 | fit | 26.436 | 16.053 | 1.647× | 19.022 | Metal |
| LogisticRegression | 65536 | predict | 0.43104 | 0.31233 | 1.380× | 0.2345 | sklearn |
| LinearSVC | 65536 | predict | 0.41487 | 0.25738 | 1.612× | 0.44158 | Metal |
| GaussianNB | 65536 | predict | 0.85683 | 0.28229 | 3.035× | 0.91879 | Metal |
| KNeighborsClassifier | 16384 | fit | 0.81888 | 0.69292 | 1.182× | 0.59004 | sklearn |
| KNeighborsRegressor | 16384 | fit | 0.80821 | 0.42075 | 1.921× | 0.19733 | sklearn |
| DecisionTreeClassifier | 65536 | predict | 0.92454 | 0.60533 | 1.527× | 0.84562 | Metal |
| DecisionTreeRegressor | 65536 | predict | 1.1007 | 0.70237 | 1.567× | 0.97342 | Metal |
| PCA | 65536 | fit | 3.7537 | 2.0959 | 1.791× | 0.68575 | sklearn |
| PCA | 65536 | transform | 0.63929 | 0.524 | 1.220× | 0.16492 | sklearn |
| StandardScaler | 65536 | transform | 0.55671 | 0.2705 | 2.058× | 0.24296 | sklearn |

## Previous wins

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| KNeighborsClassifier | 1024 | fit | 0.25575 | 0.167 | 1.531× | 0.36967 | Metal |
| KNeighborsClassifier | 1024 | predict | 1.3388 | 0.92483 | 1.448× | 1.2236 | Metal |
| NearestCentroid | 1024 | fit | 0.3895 | 0.16296 | 2.390× | 0.31696 | Metal |
| NearestCentroid | 1024 | predict | 0.22954 | 0.11175 | 2.054× | 0.25808 | Metal |
| DecisionTreeClassifier | 1024 | fit | 1.057 | 0.98175 | 1.077× | 2.082 | Metal |
| DecisionTreeRegressor | 1024 | fit | 2.0144 | 1.8723 | 1.076× | 2.2011 | Metal |
| GradientBoostingClassifier | 1024 | fit | 3.0143 | 2.6687 | 1.129× | 22.691 | Metal |
| GradientBoostingRegressor | 1024 | fit | 2.8544 | 2.5953 | 1.100× | 20.04 | Metal |
| RandomForestClassifier | 1024 | fit | 8.3827 | 8.4098 | 0.997× | 10.627 | Metal |
| RandomForestRegressor | 1024 | fit | 19.387 | 19.539 | 0.992× | 20.257 | Metal |
| DBSCAN | 512 | fit | 0.378 | 0.34533 | 1.095× | 0.85825 | Metal |
| LinearRegression | 65536 | fit | 4.0032 | 2.2667 | 1.766× | 8.395 | Metal |
| LinearSVC | 65536 | fit | 25.543 | 9.6571 | 2.645× | 30.148 | Metal |
| GaussianNB | 65536 | fit | 2.5544 | 1.0738 | 2.379× | 4.2058 | Metal |
| KNeighborsClassifier | 16384 | predict | 7.5365 | 7.4101 | 1.017× | 11.743 | Metal |
| KNeighborsRegressor | 16384 | predict | 10.746 | 12.046 | 0.892× | 12.547 | Metal |
| NearestCentroid | 65536 | fit | 1.325 | 0.95621 | 1.386× | 6.9739 | Metal |
| NearestCentroid | 65536 | predict | 0.39342 | 0.2345 | 1.678× | 1.0476 | Metal |
| DecisionTreeClassifier | 65536 | fit | 21.908 | 21.946 | 0.998× | 437.01 | Metal |
| DecisionTreeRegressor | 65536 | fit | 21.539 | 22.337 | 0.964× | 396.59 | Metal |
| GradientBoostingClassifier | 65536 | fit | 117.35 | 129.05 | 0.909× | 3711.3 | Metal |
| GradientBoostingClassifier | 65536 | predict | 2.2672 | 1.5895 | 1.426× | 3.9783 | Metal |
| GradientBoostingRegressor | 65536 | fit | 109.63 | 119.1 | 0.921× | 3723.7 | Metal |
| GradientBoostingRegressor | 65536 | predict | 2.0168 | 1.5974 | 1.263× | 3.7449 | Metal |
| RandomForestClassifier | 65536 | fit | 145.87 | 148.57 | 0.982× | 1151.1 | Metal |
| RandomForestClassifier | 65536 | predict | 3.4152 | 3.0353 | 1.125× | 9.9407 | Metal |
| RandomForestRegressor | 65536 | fit | 309.91 | 312.83 | 0.991× | 3812.8 | Metal |
| RandomForestRegressor | 65536 | predict | 2.1496 | 1.5919 | 1.350× | 13.318 | Metal |
| StandardScaler | 65536 | fit | 1.7062 | 0.89767 | 1.901× | 3.6315 | Metal |
| DBSCAN | 8192 | fit | 15.976 | 16.47 | 0.970× | 70.948 | Metal |
| AgglomerativeClustering | 8192 | fit | 78.579 | 78.121 | 1.006× | 116.17 | Metal |
| KMeans | 65536 | fit | 3.399 | 2.0953 | 1.622× | 3.9518 | Metal |
| KMeans | 65536 | predict | 0.40192 | 0.23175 | 1.734× | 0.36204 | Metal |
