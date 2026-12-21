# Forced Metal performance since v0.1.3

Metal beat scikit-learn in 51 of 68 comparisons in the new run. Of the 21 previous misses, 13 ran faster than before and 6 beat scikit-learn. 2 earlier wins became misses.

The median speedup among the previous misses was 1.05×. 36 of 36 Metal quality scores matched the earlier run exactly.

Speedup divides the earlier Metal time by the new Metal time. A win compares with scikit-learn in the same run. These are separate runs on synthetic data. Timing variation can change the winner, especially for short operations.

[Previous measurements](https://github.com/QsingularityAi/pyrust-ml-python/blob/v0.1.3/benchmarks/results.json) · [New measurements](results.json) · [Method](RESULTS.md#method)

## Previous misses

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | predict | 0.17729 | 0.25446 | 0.697× | 0.045458 | sklearn |
| LogisticRegression | 1024 | predict | 0.16654 | 0.199 | 0.837× | 0.075084 | sklearn |
| LinearSVC | 1024 | predict | 0.14246 | 0.15221 | 0.936× | 0.072958 | sklearn |
| GaussianNB | 1024 | predict | 0.26679 | 0.15717 | 1.698× | 0.0695 | sklearn |
| KNeighborsClassifier | 1024 | fit | 0.48971 | 0.15029 | 3.258× | 0.42296 | Metal |
| KNeighborsRegressor | 1024 | fit | 0.51671 | 0.14012 | 3.687× | 0.25338 | Metal |
| DecisionTreeClassifier | 1024 | predict | 0.15704 | 0.16721 | 0.939× | 0.079875 | sklearn |
| DecisionTreeRegressor | 1024 | predict | 0.48425 | 0.16262 | 2.978× | 0.071583 | sklearn |
| GradientBoostingRegressor | 1024 | predict | 0.57737 | 0.20913 | 2.761× | 0.21588 | Metal |
| PCA | 1024 | fit | 0.16042 | 0.165 | 0.972× | 0.15404 | sklearn |
| PCA | 1024 | transform | 0.14075 | 0.11608 | 1.212× | 0.047958 | sklearn |
| StandardScaler | 1024 | fit | 0.46708 | 0.47571 | 0.982× | 0.19629 | sklearn |
| StandardScaler | 1024 | transform | 0.13329 | 0.45196 | 0.295× | 0.04875 | sklearn |
| KMeans | 1024 | predict | 0.13225 | 0.12571 | 1.052× | 0.14658 | Metal |
| LinearRegression | 65536 | predict | 0.19375 | 0.18517 | 1.046× | 0.11458 | sklearn |
| KNeighborsClassifier | 16384 | fit | 0.67754 | 0.27525 | 2.462× | 0.59671 | Metal |
| KNeighborsRegressor | 16384 | fit | 0.72467 | 0.62062 | 1.168× | 0.25162 | sklearn |
| PCA | 65536 | fit | 1.0842 | 1.0704 | 1.013× | 0.85679 | sklearn |
| PCA | 65536 | transform | 0.37458 | 0.28413 | 1.318× | 0.17933 | sklearn |
| StandardScaler | 65536 | transform | 0.41517 | 0.42625 | 0.974× | 0.30038 | sklearn |
| KMeans | 65536 | predict | 0.46375 | 0.22867 | 2.028× | 0.38725 | Metal |

## Previous wins

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | fit | 0.29917 | 0.20021 | 1.494× | 0.43971 | Metal |
| LogisticRegression | 1024 | fit | 1.0484 | 0.88162 | 1.189× | 1.1313 | Metal |
| LinearSVC | 1024 | fit | 0.41733 | 0.47521 | 0.878× | 0.58788 | Metal |
| GaussianNB | 1024 | fit | 0.19696 | 0.18088 | 1.089× | 0.32504 | Metal |
| KNeighborsClassifier | 1024 | predict | 0.87821 | 0.84996 | 1.033× | 1.2458 | Metal |
| KNeighborsRegressor | 1024 | predict | 0.73333 | 0.74842 | 0.980× | 0.91808 | Metal |
| NearestCentroid | 1024 | fit | 0.14208 | 0.17525 | 0.811× | 0.38892 | Metal |
| NearestCentroid | 1024 | predict | 0.1255 | 0.1385 | 0.906× | 0.44954 | Metal |
| DecisionTreeClassifier | 1024 | fit | 0.70146 | 0.80108 | 0.876× | 2.1291 | Metal |
| DecisionTreeRegressor | 1024 | fit | 1.9327 | 1.9963 | 0.968× | 2.2156 | Metal |
| GradientBoostingClassifier | 1024 | fit | 3.1663 | 2.6624 | 1.189× | 22.398 | Metal |
| GradientBoostingClassifier | 1024 | predict | 0.24667 | 0.64892 | 0.380× | 0.23933 | sklearn |
| GradientBoostingRegressor | 1024 | fit | 2.5428 | 3.052 | 0.833× | 20.864 | Metal |
| RandomForestClassifier | 1024 | fit | 8.551 | 8.5555 | 0.999× | 10.527 | Metal |
| RandomForestClassifier | 1024 | predict | 0.33167 | 0.38371 | 0.864× | 0.61758 | Metal |
| RandomForestRegressor | 1024 | fit | 19.672 | 20.262 | 0.971× | 21.256 | Metal |
| RandomForestRegressor | 1024 | predict | 0.60225 | 0.58004 | 1.038× | 0.78758 | Metal |
| DBSCAN | 512 | fit | 0.49767 | 0.31725 | 1.569× | 0.91833 | Metal |
| AgglomerativeClustering | 512 | fit | 0.37058 | 0.6235 | 0.594× | 0.85392 | Metal |
| KMeans | 1024 | fit | 0.30446 | 0.60337 | 0.505× | 0.64471 | Metal |
| LinearRegression | 65536 | fit | 1.4012 | 1.1837 | 1.184× | 8.4415 | Metal |
| LogisticRegression | 65536 | fit | 14.522 | 15.187 | 0.956× | 19.274 | Metal |
| LogisticRegression | 65536 | predict | 0.21025 | 0.25929 | 0.811× | 0.20488 | sklearn |
| LinearSVC | 65536 | fit | 11.14 | 9.3857 | 1.187× | 31.725 | Metal |
| LinearSVC | 65536 | predict | 0.21708 | 0.22875 | 0.949× | 0.43392 | Metal |
| GaussianNB | 65536 | fit | 1.0357 | 0.99392 | 1.042× | 4.3917 | Metal |
| GaussianNB | 65536 | predict | 0.26571 | 0.27354 | 0.971× | 0.88167 | Metal |
| KNeighborsClassifier | 16384 | predict | 7.6912 | 7.8396 | 0.981× | 11.755 | Metal |
| KNeighborsRegressor | 16384 | predict | 9.7378 | 9.1781 | 1.061× | 11.786 | Metal |
| NearestCentroid | 65536 | fit | 0.73475 | 0.71862 | 1.022× | 6.7993 | Metal |
| NearestCentroid | 65536 | predict | 0.16667 | 0.16104 | 1.035× | 1.0114 | Metal |
| DecisionTreeClassifier | 65536 | fit | 22.078 | 22.022 | 1.003× | 440.91 | Metal |
| DecisionTreeClassifier | 65536 | predict | 0.805 | 0.53221 | 1.513× | 0.82008 | Metal |
| DecisionTreeRegressor | 65536 | fit | 21.832 | 23.128 | 0.944× | 410.64 | Metal |
| DecisionTreeRegressor | 65536 | predict | 0.64612 | 0.62392 | 1.036× | 1.0648 | Metal |
| GradientBoostingClassifier | 65536 | fit | 123.63 | 125.33 | 0.986× | 3800.3 | Metal |
| GradientBoostingClassifier | 65536 | predict | 1.0693 | 0.87483 | 1.222× | 4.014 | Metal |
| GradientBoostingRegressor | 65536 | fit | 117.65 | 122.59 | 0.960× | 3797.5 | Metal |
| GradientBoostingRegressor | 65536 | predict | 0.99038 | 0.99496 | 0.995× | 3.8006 | Metal |
| RandomForestClassifier | 65536 | fit | 156.13 | 151.93 | 1.028× | 1193.2 | Metal |
| RandomForestClassifier | 65536 | predict | 3.099 | 3.0747 | 1.008× | 10.097 | Metal |
| RandomForestRegressor | 65536 | fit | 324.21 | 324.38 | 1.000× | 3902.9 | Metal |
| RandomForestRegressor | 65536 | predict | 1.0635 | 1.1482 | 0.926× | 13.688 | Metal |
| StandardScaler | 65536 | fit | 0.81246 | 0.38817 | 2.093× | 4.4398 | Metal |
| DBSCAN | 8192 | fit | 22.901 | 17.307 | 1.323× | 71.322 | Metal |
| AgglomerativeClustering | 8192 | fit | 99.731 | 84.089 | 1.186× | 118.15 | Metal |
| KMeans | 65536 | fit | 3.1098 | 2.2884 | 1.359× | 4.2387 | Metal |
