# Tabular benchmark

platform macOS-27.4-arm64-arm-64bit-Mach-O · cpu Apple M4 Pro · python 3.13.12 · numpy 2.5.5 · sklearn 1.10.0 · pyrust 0.1.3

Forced Metal was faster than scikit-learn in 29/36 fits and 18/32 predictions or transforms in this run.

Times are milliseconds, with PyRust ML auto first and scikit-learn second. Speedup divides scikit-learn time by PyRust ML time. Scores use the same order. Higher scores are better except for maximum absolute error, where zero is best.

One synthetic workload per size cannot predict performance on your table. Targets are noise-free linear functions or their signs. Clusters are well separated. The libraries use different solvers, tree splits, precision and parallelism. PyRust ML uses histogram splits, which can change validation scores. Small timing differences can reverse between runs.

| Mode | Faster fits vs sklearn | Faster inference vs sklearn | Largest output difference vs CPU |
|---|---:|---:|---:|
| Auto | 36/36 | 32/32 | 0 |
| CPU | 36/36 | 32/32 | 0 |
| Metal | 29/36 | 18/32 | 9.537e-07 |

Auto used Metal for 11 of the 68 operations. See the backend tables below for each selection.

## Small

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 1024 / 512 | 8 | 0.090625 / 0.33058 | 3.648× | 0.005125 / 0.039583 | 7.724× | R2 | 1 / 1 |
| LogisticRegression | 1024 / 512 | 8 | 0.45437 / 1.2727 | 2.801× | 0.006667 / 0.072041 | 10.806× | accuracy | 0.9882812 / 0.9882812 |
| LinearSVC | 1024 / 512 | 8 | 0.25521 / 0.44833 | 1.757× | 0.004875 / 0.060459 | 12.402× | accuracy | 0.9921875 / 0.9921875 |
| GaussianNB | 1024 / 512 | 8 | 0.024584 / 0.37562 | 15.279× | 0.004958 / 0.072792 | 14.682× | accuracy | 0.9140625 / 0.9140625 |
| KNeighborsClassifier | 1024 / 512 | 8 | 0.009333 / 0.43033 | 46.109× | 0.39837 / 1.2141 | 3.048× | accuracy | 0.8164062 / 0.8164062 |
| KNeighborsRegressor | 1024 / 512 | 8 | 0.006584 / 0.27046 | 41.078× | 0.2535 / 0.89821 | 3.543× | R2 | 0.7480872 / 0.7480872 |
| NearestCentroid | 1024 / 512 | 8 | 0.015709 / 0.451 | 28.710× | 0.006583 / 0.37938 | 57.630× | accuracy | 0.9023438 / 0.9023438 |
| DecisionTreeClassifier | 1024 / 512 | 8 | 0.62629 / 2.0938 | 3.343× | 0.022792 / 0.089666 | 3.934× | accuracy | 0.9238281 / 0.9199219 |
| DecisionTreeRegressor | 1024 / 512 | 8 | 1.6315 / 2.2524 | 1.381× | 0.024292 / 0.076584 | 3.153× | R2 | 0.9391262 / 0.9377215 |
| GradientBoostingClassifier | 1024 / 512 | 8 | 2.5935 / 22.961 | 8.853× | 0.075208 / 0.26446 | 3.516× | accuracy | 0.921875 / 0.9199219 |
| GradientBoostingRegressor | 1024 / 512 | 8 | 2.2283 / 21.351 | 9.582× | 0.0635 / 0.23429 | 3.690× | R2 | 0.9041527 / 0.9073031 |
| RandomForestClassifier | 1024 / 512 | 8 | 8.3386 / 10.793 | 1.294× | 0.42992 / 0.67221 | 1.564× | accuracy | 0.9335938 / 0.9394531 |
| RandomForestRegressor | 1024 / 512 | 8 | 19.713 / 21.144 | 1.073× | 0.22487 / 0.80533 | 3.581× | R2 | 0.972953 / 0.9754806 |
| PCA | 1024 / 512 | 8 | 0.028291 / 0.14379 | 5.083× | 0.004292 / 0.0455 | 10.601× | max abs error vs reference | 1.430511e-06 / 0 |
| StandardScaler | 1024 / 512 | 8 | 0.012875 / 0.18871 | 14.657× | 0.003792 / 0.052958 | 13.966× | max abs error vs reference | 2.384186e-07 / 0 |
| DBSCAN | 512 / 0 | 6 | 0.16679 / 0.88821 | 5.325× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 512 / 0 | 6 | 0.34963 / 0.80471 | 2.302× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 1024 / 512 | 8 | 0.052917 / 0.45821 | 8.659× | 0.008708 / 0.092541 | 10.627× | adjusted Rand index | 1 / 1 |

## Large

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 65536 / 16384 | 16 | 0.64221 / 8.2298 | 12.815× | 0.059416 / 0.14279 | 2.403× | R2 | 1 / 1 |
| LogisticRegression | 65536 / 16384 | 16 | 13.345 / 19.393 | 1.453× | 0.069167 / 0.21783 | 3.149× | accuracy | 0.9987793 / 0.9988403 |
| LinearSVC | 65536 / 16384 | 16 | 6.6948 / 32.559 | 4.863× | 0.061875 / 0.43442 | 7.021× | accuracy | 0.9989014 / 0.9989014 |
| GaussianNB | 65536 / 16384 | 16 | 0.8995 / 4.4615 | 4.960× | 0.19967 / 0.98296 | 4.923× | accuracy | 0.9330444 / 0.9330444 |
| KNeighborsClassifier | 16384 / 2048 | 16 | 0.10117 / 0.62033 | 6.132× | 6.987 / 11.074 | 1.585× | accuracy | 0.8432617 / 0.8432617 |
| KNeighborsRegressor | 16384 / 2048 | 16 | 0.064833 / 0.23788 | 3.669× | 7.1023 / 11.405 | 1.606× | R2 | 0.7608911 / 0.7608911 |
| NearestCentroid | 65536 / 16384 | 16 | 0.48158 / 7.2427 | 15.039× | 0.14354 / 1.2143 | 8.460× | accuracy | 0.9919434 / 0.9919434 |
| DecisionTreeClassifier | 65536 / 16384 | 16 | 22.386 / 448.62 | 20.041× | 0.2775 / 0.9395 | 3.386× | accuracy | 0.9711914 / 0.9688721 |
| DecisionTreeRegressor | 65536 / 16384 | 16 | 21.648 / 410.49 | 18.962× | 0.20638 / 1.1705 | 5.672× | R2 | 0.9673468 / 0.9667228 |
| GradientBoostingClassifier | 65536 / 16384 | 16 | 120.98 / 3832.6 | 31.680× | 1.25 / 3.913 | 3.130× | accuracy | 0.9321289 / 0.9319458 |
| GradientBoostingRegressor | 65536 / 16384 | 16 | 110.48 / 3818.7 | 34.565× | 0.89858 / 3.7256 | 4.146× | R2 | 0.9072677 / 0.9073964 |
| RandomForestClassifier | 65536 / 16384 | 16 | 154.7 / 1193.8 | 7.717× | 3.1418 / 10.363 | 3.298× | accuracy | 0.9567261 / 0.9573364 |
| RandomForestRegressor | 65536 / 16384 | 16 | 318.17 / 3969.9 | 12.477× | 1.1691 / 14.061 | 12.027× | R2 | 0.9841271 / 0.9843334 |
| PCA | 65536 / 16384 | 16 | 0.45229 / 0.9305 | 2.057× | 0.047792 / 0.17842 | 3.733× | max abs error vs reference | 2.861023e-06 / 0 |
| StandardScaler | 65536 / 16384 | 16 | 0.64267 / 4.8323 | 7.519× | 0.08 / 0.29858 | 3.732× | max abs error vs reference | 4.768372e-07 / 0 |
| DBSCAN | 8192 / 0 | 6 | 14.699 / 71.822 | 4.886× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 8192 / 0 | 6 | 76.755 / 121.93 | 1.589× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 65536 / 16384 | 16 | 0.99258 / 4.3604 | 4.393× | 0.14025 / 0.42379 | 3.022× | adjusted Rand index | 1 / 1 |

## Small backend comparison

Metal was faster than scikit-learn in 14/18 fits and 6/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.057458 / 0.29917 | 1.105× | 0.004208 / 0.17729 | 0.223× | 2.753e-14 |
| LogisticRegression | cpu / cpu | 0.4055 / 1.0484 | 1.214× | 0.005917 / 0.16654 | 0.433× | 0 |
| LinearSVC | cpu / cpu | 0.26817 / 0.41733 | 1.074× | 0.005083 / 0.14246 | 0.424× | 0 |
| GaussianNB | cpu / cpu | 0.030083 / 0.19696 | 1.907× | 0.006042 / 0.26679 | 0.273× | 0 |
| KNeighborsClassifier | cpu / cpu | 0.014042 / 0.48971 | 0.879× | 0.35408 / 0.87821 | 1.382× | 0 |
| KNeighborsRegressor | cpu / cpu | 0.009084 / 0.51671 | 0.523× | 0.2875 / 0.73333 | 1.225× | 0 |
| NearestCentroid | cpu / cpu | 0.026458 / 0.14208 | 3.174× | 0.010875 / 0.1255 | 3.023× | 0 |
| DecisionTreeClassifier | cpu / cpu | 0.63721 / 0.70146 | 2.985× | 0.021834 / 0.15704 | 0.571× | 0 |
| DecisionTreeRegressor | cpu / cpu | 1.5828 / 1.9327 | 1.165× | 0.023375 / 0.48425 | 0.158× | 0 |
| GradientBoostingClassifier | cpu / cpu | 2.6136 / 3.1663 | 7.252× | 0.07525 / 0.24667 | 1.072× | 0 |
| GradientBoostingRegressor | cpu / cpu | 2.4696 / 2.5428 | 8.397× | 0.069792 / 0.57737 | 0.406× | 0 |
| RandomForestClassifier | cpu / cpu | 7.7833 / 8.551 | 1.262× | 0.42462 / 0.33167 | 2.027× | 0 |
| RandomForestRegressor | cpu / cpu | 20.263 / 19.672 | 1.075× | 0.20187 / 0.60225 | 1.337× | 0 |
| PCA | cpu / cpu | 0.030583 / 0.16042 | 0.896× | 0.004708 / 0.14075 | 0.323× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.01425 / 0.46708 | 0.404× | 0.004125 / 0.13329 | 0.397× | 0 |
| DBSCAN | cpu / — | 0.17429 / 0.49767 | 1.785× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 0.35804 / 0.37058 | 2.171× | — | — | 0 |
| KMeans | cpu / cpu | 0.066625 / 0.30446 | 1.505× | 0.009791 / 0.13225 | 0.700× | 0 |

## Large backend comparison

Metal was faster than scikit-learn in 15/18 fits and 12/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.67167 / 1.4012 | 5.873× | 0.067541 / 0.19375 | 0.737× | 8.704e-14 |
| LogisticRegression | cpu / cpu | 12.519 / 14.522 | 1.335× | 0.06075 / 0.21025 | 1.036× | 0 |
| LinearSVC | cpu / cpu | 5.772 / 11.14 | 2.923× | 0.097375 / 0.21708 | 2.001× | 0 |
| GaussianNB | cpu / cpu | 0.91838 / 1.0357 | 4.308× | 0.20329 / 0.26571 | 3.699× | 0 |
| KNeighborsClassifier | cpu / metal | 0.09775 / 0.67754 | 0.916× | 6.82 / 7.6912 | 1.440× | 0 |
| KNeighborsRegressor | cpu / metal | 0.10121 / 0.72467 | 0.328× | 7.034 / 9.7378 | 1.171× | 0 |
| NearestCentroid | cpu / cpu | 0.38875 / 0.73475 | 9.857× | 0.19729 / 0.16667 | 7.286× | 0 |
| DecisionTreeClassifier | metal / cpu | 32.137 / 22.078 | 20.320× | 0.35737 / 0.805 | 1.167× | 0 |
| DecisionTreeRegressor | metal / cpu | 32.337 / 21.832 | 18.802× | 0.1935 / 0.64612 | 1.812× | 0 |
| GradientBoostingClassifier | metal / cpu | 130.17 / 123.63 | 31.000× | 1.0543 / 1.0693 | 3.659× | 0 |
| GradientBoostingRegressor | metal / cpu | 122.52 / 117.65 | 32.459× | 1.3045 / 0.99038 | 3.762× | 0 |
| RandomForestClassifier | metal / metal | 164.58 / 156.13 | 7.646× | 3.8468 / 3.099 | 3.344× | 0 |
| RandomForestRegressor | metal / metal | 335.05 / 324.21 | 12.245× | 1.864 / 1.0635 | 13.221× | 0 |
| PCA | cpu / cpu | 0.40983 / 1.0842 | 0.858× | 0.058583 / 0.37458 | 0.476× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.58829 / 0.81246 | 5.948× | 0.085916 / 0.41517 | 0.719× | 0 |
| DBSCAN | metal / — | 22.703 / 22.901 | 3.136× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 78.026 / 99.731 | 1.223× | — | — | 0 |
| KMeans | cpu / cpu | 1.1765 / 3.1098 | 1.402× | 0.15192 / 0.46375 | 0.914× | 0 |

## Method

Auto, scikit-learn, CPU and Metal use the same contiguous float32 data.
Execution order rotates each trial. Metal timings include host copies,
synchronization and CPU stages. First-use shader compilation and pipeline
creation occur before measured trials. No prediction results are reused.
The harness requires identical discrete labels and checks numeric predictions
and transforms against CPU with absolute tolerance 2e-6 and relative tolerance
1e-6. Scores in the main tables compare auto with scikit-learn. The raw data
includes separate scores for all four modes.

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
test dependencies installed and a visible Metal device. They replace the saved measurements and report.

```sh
python benchmarks/compare.py
python benchmarks/report.py
```

[Raw measurements](results.json) · [Benchmark implementation](compare.py)
