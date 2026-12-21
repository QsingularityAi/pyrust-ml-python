# Tabular benchmark

platform macOS-27.4-arm64-arm-64bit-Mach-O · python 3.13.12 · numpy 2.5.5 · sklearn 1.10.0 · pyrust 0.1.0 · cpu Apple M4 Pro

PyRust ML was faster in 36/36 fits and 32/32 predictions or transforms in this run.

Times are milliseconds, with PyRust ML first and scikit-learn second. Speedup divides scikit-learn time by PyRust ML time. Scores use the same order. Higher scores are better except for maximum absolute error, where zero is best.

One synthetic workload per size cannot predict performance on your table. Targets are noise-free linear functions or their signs. Clusters are well separated. The libraries use different solvers, tree splits, precision and parallelism. PyRust ML uses histogram splits, which can change validation scores. Small timing differences can reverse between runs.

## Small

Faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 1024 / 512 | 8 | 0.064542 / 0.23842 | 3.694× | 0.003875 / 0.040084 | 10.344× | R2 | 1 / 1 |
| LogisticRegression | 1024 / 512 | 8 | 0.45146 / 0.86317 | 1.912× | 0.006709 / 0.062 | 9.241× | accuracy | 0.9882812 / 0.9882812 |
| LinearSVC | 1024 / 512 | 8 | 0.32408 / 0.46396 | 1.432× | 0.006125 / 0.058375 | 9.531× | accuracy | 0.9921875 / 0.9921875 |
| GaussianNB | 1024 / 512 | 8 | 0.029208 / 0.28854 | 9.879× | 0.006375 / 0.071 | 11.137× | accuracy | 0.9140625 / 0.9140625 |
| KNeighborsClassifier | 1024 / 512 | 8 | 0.011209 / 0.28921 | 25.801× | 0.38988 / 1.1427 | 2.931× | accuracy | 0.8164062 / 0.8164062 |
| KNeighborsRegressor | 1024 / 512 | 8 | 0.010417 / 0.19421 | 18.643× | 0.31271 / 0.83837 | 2.681× | R2 | 0.7480872 / 0.7480872 |
| NearestCentroid | 1024 / 512 | 8 | 0.018291 / 0.32225 | 17.618× | 0.007625 / 0.25912 | 33.984× | accuracy | 0.9023438 / 0.9023438 |
| DecisionTreeClassifier | 1024 / 512 | 8 | 0.65375 / 2.0016 | 3.062× | 0.019667 / 0.058541 | 2.977× | accuracy | 0.9238281 / 0.9199219 |
| DecisionTreeRegressor | 1024 / 512 | 8 | 1.57 / 2.1094 | 1.344× | 0.020708 / 0.059459 | 2.871× | R2 | 0.9391262 / 0.9377215 |
| GradientBoostingClassifier | 1024 / 512 | 8 | 2.6696 / 22.135 | 8.292× | 0.075459 / 0.20563 | 2.725× | accuracy | 0.921875 / 0.9199219 |
| GradientBoostingRegressor | 1024 / 512 | 8 | 2.5487 / 20.615 | 8.089× | 0.067791 / 0.20225 | 2.983× | R2 | 0.9041527 / 0.9073031 |
| RandomForestClassifier | 1024 / 512 | 8 | 8.4079 / 10.188 | 1.212× | 0.44738 / 0.60092 | 1.343× | accuracy | 0.9335938 / 0.9394531 |
| RandomForestRegressor | 1024 / 512 | 8 | 20.637 / 21.807 | 1.057× | 0.23287 / 0.94167 | 4.044× | R2 | 0.972953 / 0.9754806 |
| PCA | 1024 / 512 | 8 | 0.034875 / 0.14821 | 4.250× | 0.005958 / 0.048083 | 8.070× | max abs error vs reference | 1.430511e-06 / 0 |
| StandardScaler | 1024 / 512 | 8 | 0.016375 / 0.21379 | 13.056× | 0.005708 / 0.058292 | 10.212× | max abs error vs reference | 2.384186e-07 / 0 |
| AgglomerativeClustering | 512 / 0 | 6 | 0.34783 / 0.78942 | 2.270× | — | — | adjusted Rand index | 1 / 1 |
| DBSCAN | 512 / 0 | 6 | 0.18067 / 0.87196 | 4.826× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 1024 / 512 | 8 | 0.08475 / 0.56817 | 6.704× | 0.00975 / 0.10875 | 11.154× | adjusted Rand index | 1 / 1 |

## Large

Faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 65536 / 16384 | 16 | 0.70025 / 8.4474 | 12.063× | 0.11546 / 0.16075 | 1.392× | R2 | 1 / 1 |
| LogisticRegression | 65536 / 16384 | 16 | 13.958 / 20.057 | 1.437× | 0.12854 / 0.23742 | 1.847× | accuracy | 0.9987793 / 0.9988403 |
| LinearSVC | 65536 / 16384 | 16 | 6.1317 / 34.298 | 5.594× | 0.11513 / 0.48596 | 4.221× | accuracy | 0.9989014 / 0.9989014 |
| GaussianNB | 65536 / 16384 | 16 | 0.94275 / 4.675 | 4.959× | 0.21008 / 1.0806 | 5.144× | accuracy | 0.9330444 / 0.9330444 |
| KNeighborsClassifier | 16384 / 2048 | 16 | 0.12746 / 0.60421 | 4.740× | 7.2289 / 11.142 | 1.541× | accuracy | 0.8432617 / 0.8432617 |
| KNeighborsRegressor | 16384 / 2048 | 16 | 0.13692 / 0.24058 | 1.757× | 7.35 / 11.193 | 1.523× | R2 | 0.7608911 / 0.7608911 |
| NearestCentroid | 65536 / 16384 | 16 | 0.38312 / 6.7652 | 17.658× | 0.14067 / 0.92421 | 6.570× | accuracy | 0.9919434 / 0.9919434 |
| DecisionTreeClassifier | 65536 / 16384 | 16 | 32.704 / 446.71 | 13.659× | 0.46042 / 0.86679 | 1.883× | accuracy | 0.9711914 / 0.9688721 |
| DecisionTreeRegressor | 65536 / 16384 | 16 | 32.517 / 409.15 | 12.583× | 0.20379 / 1.0549 | 5.176× | R2 | 0.9673468 / 0.9667228 |
| GradientBoostingClassifier | 65536 / 16384 | 16 | 130.63 / 3817.2 | 29.220× | 1.1108 / 4.0405 | 3.637× | accuracy | 0.9321289 / 0.9319458 |
| GradientBoostingRegressor | 65536 / 16384 | 16 | 131.11 / 3856.1 | 29.410× | 1.2555 / 3.9012 | 3.107× | R2 | 0.9072677 / 0.9073964 |
| RandomForestClassifier | 65536 / 16384 | 16 | 170.48 / 1236.8 | 7.255× | 4.0998 / 10.391 | 2.535× | accuracy | 0.9567261 / 0.9573364 |
| RandomForestRegressor | 65536 / 16384 | 16 | 335.24 / 3932.5 | 11.731× | 1.9419 / 13.377 | 6.889× | R2 | 0.9841271 / 0.9843334 |
| PCA | 65536 / 16384 | 16 | 0.37842 / 0.68688 | 1.815× | 0.052084 / 0.16787 | 3.223× | max abs error vs reference | 2.861023e-06 / 0 |
| StandardScaler | 65536 / 16384 | 16 | 0.60775 / 3.7895 | 6.235× | 0.089583 / 0.24242 | 2.706× | max abs error vs reference | 4.768372e-07 / 0 |
| AgglomerativeClustering | 8192 / 0 | 6 | 73.327 / 118.08 | 1.610× | — | — | adjusted Rand index | 1 / 1 |
| DBSCAN | 8192 / 0 | 6 | 21.253 / 71.117 | 3.346× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 65536 / 16384 | 16 | 1.5165 / 4.321 | 2.849× | 0.14683 / 0.49458 | 3.368× | adjusted Rand index | 1 / 1 |

## Method

Each pair uses the same contiguous float32 data and alternates execution order.
The median covers three measured trials after one warmup, with a fresh model
each time. Timers include fit and inference separately, including output
creation. They exclude data preparation, estimator construction and scoring.
Both libraries use their default thread settings.

Trees and 15-tree forests use depth 8. Boosting uses 20 trees of depth 3.
KMeans starts from the same eight centers. PCA uses two components, with
signs aligned before error measurement. Clustering scores compare against
planted labels. DBSCAN and single linkage only use training data.
Supervised scores use held-out rows.

Run these commands from the repository root in an environment with the
test dependencies installed. They replace the saved measurements and report.

```sh
python benchmarks/compare.py
python benchmarks/report.py
```

[Raw measurements](results.json) · [Benchmark implementation](compare.py)
