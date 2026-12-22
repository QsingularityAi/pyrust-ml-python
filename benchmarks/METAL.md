# Forced Metal performance since v0.2.3

Metal beat scikit-learn in 47 of 68 comparisons in the new run. Of the 21 previous misses, 15 ran faster than before and 3 beat scikit-learn. 3 earlier wins became misses.

The median speedup among the previous misses was 1.04×. 36 of 36 Metal quality scores matched the earlier run exactly.

Speedup divides the earlier Metal time by the new Metal time. A win compares with scikit-learn in the same run. These are separate runs on synthetic data. Timing variation can change the winner, especially for short operations.

[Previous measurements](https://github.com/QsingularityAi/pyrust-ml-python/blob/v0.2.3/benchmarks/results.json) · [New measurements](results.json) · [Method](RESULTS.md#method)

## Previous misses

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearRegression | 1024 | fit | 0.50479 | 0.48508 | 1.041× | 0.32438 | sklearn |
| LinearRegression | 1024 | predict | 0.42671 | 0.15692 | 2.719× | 0.04175 | sklearn |
| LogisticRegression | 1024 | fit | 0.91679 | 0.824 | 1.113× | 1.0055 | Metal |
| LogisticRegression | 1024 | predict | 0.45158 | 0.44208 | 1.021× | 0.067208 | sklearn |
| LinearSVC | 1024 | predict | 0.15533 | 0.14896 | 1.043× | 0.060958 | sklearn |
| GaussianNB | 1024 | predict | 0.17875 | 0.17133 | 1.043× | 0.070333 | sklearn |
| KNeighborsClassifier | 1024 | fit | 0.45042 | 0.47437 | 0.949× | 0.30029 | sklearn |
| DecisionTreeClassifier | 1024 | predict | 0.16896 | 0.15958 | 1.059× | 0.070625 | sklearn |
| DecisionTreeRegressor | 1024 | predict | 0.16612 | 0.15504 | 1.071× | 0.07275 | sklearn |
| GradientBoostingClassifier | 1024 | predict | 0.47758 | 0.48621 | 0.982× | 0.2265 | sklearn |
| GradientBoostingRegressor | 1024 | predict | 0.48154 | 0.52617 | 0.915× | 0.18946 | sklearn |
| PCA | 1024 | fit | 0.52021 | 0.49317 | 1.055× | 0.16021 | sklearn |
| PCA | 1024 | transform | 0.63917 | 0.45633 | 1.401× | 0.042875 | sklearn |
| StandardScaler | 1024 | transform | 0.1525 | 0.15679 | 0.973× | 0.045417 | sklearn |
| KMeans | 1024 | predict | 0.14267 | 0.15125 | 0.943× | 0.19312 | Metal |
| LinearRegression | 65536 | predict | 0.18592 | 0.42933 | 0.433× | 0.14192 | sklearn |
| KNeighborsClassifier | 16384 | fit | 0.65904 | 0.62008 | 1.063× | 0.47929 | sklearn |
| KNeighborsRegressor | 16384 | fit | 0.67896 | 0.61292 | 1.108× | 0.15746 | sklearn |
| PCA | 65536 | fit | 0.96746 | 0.899 | 1.076× | 0.73129 | sklearn |
| PCA | 65536 | transform | 0.47563 | 0.47092 | 1.010× | 0.17596 | sklearn |
| KMeans | 65536 | predict | 0.46742 | 0.16971 | 2.754× | 0.39837 | Metal |

## Previous wins

| Model | Training rows | Operation | Old Metal ms | New Metal ms | Speedup | New sklearn ms | New winner |
|---|---:|---|---:|---:|---:|---:|---|
| LinearSVC | 1024 | fit | 0.45404 | 0.68054 | 0.667× | 0.45067 | sklearn |
| GaussianNB | 1024 | fit | 0.20312 | 0.1995 | 1.018× | 0.31546 | Metal |
| KNeighborsClassifier | 1024 | predict | 0.79692 | 0.79933 | 0.997× | 1.0749 | Metal |
| KNeighborsRegressor | 1024 | fit | 0.13637 | 0.44125 | 0.309× | 0.21663 | sklearn |
| KNeighborsRegressor | 1024 | predict | 0.71742 | 0.69825 | 1.027× | 0.81633 | Metal |
| NearestCentroid | 1024 | fit | 0.16054 | 0.16296 | 0.985× | 0.30825 | Metal |
| NearestCentroid | 1024 | predict | 0.13221 | 0.135 | 0.979× | 0.38479 | Metal |
| DecisionTreeClassifier | 1024 | fit | 1.195 | 0.99913 | 1.196× | 2.1644 | Metal |
| DecisionTreeRegressor | 1024 | fit | 1.982 | 2.0027 | 0.990× | 2.2049 | Metal |
| GradientBoostingClassifier | 1024 | fit | 3.0243 | 3.0387 | 0.995× | 22.854 | Metal |
| GradientBoostingRegressor | 1024 | fit | 2.85 | 2.7312 | 1.043× | 20.426 | Metal |
| RandomForestClassifier | 1024 | fit | 8.393 | 8.1822 | 1.026× | 10.1 | Metal |
| RandomForestClassifier | 1024 | predict | 0.59971 | 0.54633 | 1.098× | 0.63896 | Metal |
| RandomForestRegressor | 1024 | fit | 20.281 | 19.323 | 1.050× | 20.607 | Metal |
| RandomForestRegressor | 1024 | predict | 0.62179 | 0.58204 | 1.068× | 0.74433 | Metal |
| StandardScaler | 1024 | fit | 0.16379 | 0.17346 | 0.944× | 0.18183 | Metal |
| DBSCAN | 512 | fit | 0.53287 | 0.203 | 2.625× | 0.78142 | Metal |
| AgglomerativeClustering | 512 | fit | 0.69379 | 0.36333 | 1.910× | 0.83746 | Metal |
| KMeans | 1024 | fit | 0.46887 | 0.33963 | 1.381× | 0.60304 | Metal |
| LinearRegression | 65536 | fit | 1.2461 | 1.2634 | 0.986× | 8.495 | Metal |
| LogisticRegression | 65536 | fit | 13.904 | 14.661 | 0.948× | 18.823 | Metal |
| LogisticRegression | 65536 | predict | 0.21417 | 0.17029 | 1.258× | 0.21429 | Metal |
| LinearSVC | 65536 | fit | 10.175 | 9.0083 | 1.129× | 29.584 | Metal |
| LinearSVC | 65536 | predict | 0.2085 | 0.19379 | 1.076× | 0.45054 | Metal |
| GaussianNB | 65536 | fit | 0.86008 | 0.96354 | 0.893× | 4.2466 | Metal |
| GaussianNB | 65536 | predict | 0.22167 | 0.24025 | 0.923× | 0.91912 | Metal |
| KNeighborsClassifier | 16384 | predict | 7.5195 | 6.6138 | 1.137× | 10.588 | Metal |
| KNeighborsRegressor | 16384 | predict | 7.8741 | 7.5846 | 1.038× | 11.12 | Metal |
| NearestCentroid | 65536 | fit | 0.71154 | 0.71771 | 0.991× | 6.5105 | Metal |
| NearestCentroid | 65536 | predict | 0.18033 | 0.16542 | 1.090× | 0.75754 | Metal |
| DecisionTreeClassifier | 65536 | fit | 21.896 | 21.312 | 1.027× | 434.98 | Metal |
| DecisionTreeClassifier | 65536 | predict | 0.71496 | 0.59858 | 1.194× | 0.80408 | Metal |
| DecisionTreeRegressor | 65536 | fit | 23.157 | 21.279 | 1.088× | 401.76 | Metal |
| DecisionTreeRegressor | 65536 | predict | 0.68808 | 0.66179 | 1.040× | 0.98604 | Metal |
| GradientBoostingClassifier | 65536 | fit | 125.12 | 116.36 | 1.075× | 3734.2 | Metal |
| GradientBoostingClassifier | 65536 | predict | 1.0046 | 1.1446 | 0.878× | 3.935 | Metal |
| GradientBoostingRegressor | 65536 | fit | 114.1 | 110.64 | 1.031× | 3725.1 | Metal |
| GradientBoostingRegressor | 65536 | predict | 1.025 | 0.9415 | 1.089× | 3.6363 | Metal |
| RandomForestClassifier | 65536 | fit | 157.07 | 149.68 | 1.049× | 1154.1 | Metal |
| RandomForestClassifier | 65536 | predict | 1.4675 | 1.3938 | 1.053× | 10.586 | Metal |
| RandomForestRegressor | 65536 | fit | 320.77 | 311.3 | 1.030× | 3821 | Metal |
| RandomForestRegressor | 65536 | predict | 1.2725 | 1.119 | 1.137× | 13.45 | Metal |
| StandardScaler | 65536 | fit | 0.71762 | 0.67067 | 1.070× | 3.6405 | Metal |
| StandardScaler | 65536 | transform | 0.18192 | 0.47958 | 0.379× | 0.20392 | sklearn |
| DBSCAN | 8192 | fit | 19.113 | 15.166 | 1.260× | 70.345 | Metal |
| AgglomerativeClustering | 8192 | fit | 91.112 | 89.399 | 1.019× | 116.36 | Metal |
| KMeans | 65536 | fit | 1.5358 | 1.5931 | 0.964× | 4.1955 | Metal |
