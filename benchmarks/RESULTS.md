# Tabular benchmark

platform macOS-27.4-arm64-arm-64bit-Mach-O · cpu Apple M4 Pro · python 3.13.12 · numpy 2.5.5 · sklearn 1.10.0 · pyrust 0.2.4

Forced Metal was faster than scikit-learn in 28/36 fits and 19/32 predictions or transforms in this run.

Times are milliseconds, with PyRust ML auto first and scikit-learn second. Speedup divides scikit-learn time by PyRust ML time. Scores use the same order. Higher scores are better except for maximum absolute error, where zero is best.

One synthetic workload per size cannot predict performance on your table. Targets are noise-free linear functions or their signs. Clusters are well separated. The libraries use different solvers, tree splits, precision and parallelism. PyRust ML uses histogram splits, which can change validation scores. Small timing differences can reverse between runs.

| Mode | Faster fits vs sklearn | Faster inference vs sklearn | Largest output difference vs CPU |
|---|---:|---:|---:|
| Auto | 36/36 | 32/32 | 0 |
| CPU | 36/36 | 32/32 | 0 |
| Metal | 28/36 | 19/32 | 9.537e-07 |

Auto used Metal for 11 of the 68 operations. See the backend tables below for each selection.

## Small

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 1024 / 512 | 8 | 0.037541 / 0.32438 | 8.641× | 0.003084 / 0.04175 | 13.538× | R2 | 1 / 1 |
| LogisticRegression | 1024 / 512 | 8 | 0.32733 / 1.0055 | 3.072× | 0.0055 / 0.067208 | 12.220× | accuracy | 0.9882812 / 0.9882812 |
| LinearSVC | 1024 / 512 | 8 | 0.19408 / 0.45067 | 2.322× | 0.004959 / 0.060958 | 12.292× | accuracy | 0.9921875 / 0.9921875 |
| GaussianNB | 1024 / 512 | 8 | 0.026375 / 0.31546 | 11.960× | 0.004834 / 0.070333 | 14.550× | accuracy | 0.9140625 / 0.9140625 |
| KNeighborsClassifier | 1024 / 512 | 8 | 0.006792 / 0.30029 | 44.212× | 0.36471 / 1.0749 | 2.947× | accuracy | 0.8164062 / 0.8164062 |
| KNeighborsRegressor | 1024 / 512 | 8 | 0.005584 / 0.21663 | 38.794× | 0.29133 / 0.81633 | 2.802× | R2 | 0.7480872 / 0.7480872 |
| NearestCentroid | 1024 / 512 | 8 | 0.01425 / 0.30825 | 21.632× | 0.006042 / 0.38479 | 63.686× | accuracy | 0.9023438 / 0.9023438 |
| DecisionTreeClassifier | 1024 / 512 | 8 | 0.65458 / 2.1644 | 3.306× | 0.025375 / 0.070625 | 2.783× | accuracy | 0.9238281 / 0.9199219 |
| DecisionTreeRegressor | 1024 / 512 | 8 | 1.5417 / 2.2049 | 1.430× | 0.022167 / 0.07275 | 3.282× | R2 | 0.9391262 / 0.9377215 |
| GradientBoostingClassifier | 1024 / 512 | 8 | 2.5244 / 22.854 | 9.053× | 0.073625 / 0.2265 | 3.076× | accuracy | 0.921875 / 0.9199219 |
| GradientBoostingRegressor | 1024 / 512 | 8 | 2.1553 / 20.426 | 9.477× | 0.067083 / 0.18946 | 2.824× | R2 | 0.9041527 / 0.9073031 |
| RandomForestClassifier | 1024 / 512 | 8 | 7.9267 / 10.1 | 1.274× | 0.41904 / 0.63896 | 1.525× | accuracy | 0.9335938 / 0.9394531 |
| RandomForestRegressor | 1024 / 512 | 8 | 18.812 / 20.607 | 1.095× | 0.19475 / 0.74433 | 3.822× | R2 | 0.972953 / 0.9754806 |
| PCA | 1024 / 512 | 8 | 0.032 / 0.16021 | 5.007× | 0.005083 / 0.042875 | 8.435× | max abs error vs reference | 1.430511e-06 / 0 |
| StandardScaler | 1024 / 512 | 8 | 0.011833 / 0.18183 | 15.367× | 0.003792 / 0.045417 | 11.977× | max abs error vs reference | 2.384186e-07 / 0 |
| DBSCAN | 512 / 0 | 6 | 0.09275 / 0.78142 | 8.425× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 512 / 0 | 6 | 0.33075 / 0.83746 | 2.532× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 1024 / 512 | 8 | 0.059083 / 0.60304 | 10.207× | 0.008958 / 0.19312 | 21.559× | adjusted Rand index | 1 / 1 |

## Large

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 65536 / 16384 | 16 | 0.62029 / 8.495 | 13.695× | 0.044416 / 0.14192 | 3.195× | R2 | 1 / 1 |
| LogisticRegression | 65536 / 16384 | 16 | 10.251 / 18.823 | 1.836× | 0.060417 / 0.21429 | 3.547× | accuracy | 0.9987793 / 0.9988403 |
| LinearSVC | 65536 / 16384 | 16 | 5.3845 / 29.584 | 5.494× | 0.053208 / 0.45054 | 8.468× | accuracy | 0.9989014 / 0.9989014 |
| GaussianNB | 65536 / 16384 | 16 | 0.80525 / 4.2466 | 5.274× | 0.13508 / 0.91912 | 6.804× | accuracy | 0.9330444 / 0.9330444 |
| KNeighborsClassifier | 16384 / 2048 | 16 | 0.075333 / 0.47929 | 6.362× | 6.996 / 10.588 | 1.513× | accuracy | 0.8432617 / 0.8432617 |
| KNeighborsRegressor | 16384 / 2048 | 16 | 0.08525 / 0.15746 | 1.847× | 7.9711 / 11.12 | 1.395× | R2 | 0.7608911 / 0.7608911 |
| NearestCentroid | 65536 / 16384 | 16 | 0.28679 / 6.5105 | 22.701× | 0.12062 / 0.75754 | 6.280× | accuracy | 0.9919434 / 0.9919434 |
| DecisionTreeClassifier | 65536 / 16384 | 16 | 20.96 / 434.98 | 20.753× | 0.25454 / 0.80408 | 3.159× | accuracy | 0.9711914 / 0.9688721 |
| DecisionTreeRegressor | 65536 / 16384 | 16 | 20.843 / 401.76 | 19.276× | 0.15742 / 0.98604 | 6.264× | R2 | 0.9673468 / 0.9667228 |
| GradientBoostingClassifier | 65536 / 16384 | 16 | 115.03 / 3734.2 | 32.463× | 1.1826 / 3.935 | 3.327× | accuracy | 0.9321289 / 0.9319458 |
| GradientBoostingRegressor | 65536 / 16384 | 16 | 108.94 / 3725.1 | 34.194× | 1.1518 / 3.6363 | 3.157× | R2 | 0.9072677 / 0.9073964 |
| RandomForestClassifier | 65536 / 16384 | 16 | 148.73 / 1154.1 | 7.759× | 1.3402 / 10.586 | 7.899× | accuracy | 0.9567261 / 0.9573364 |
| RandomForestRegressor | 65536 / 16384 | 16 | 310.81 / 3821 | 12.294× | 1.0681 / 13.45 | 12.593× | R2 | 0.9841271 / 0.9843334 |
| PCA | 65536 / 16384 | 16 | 0.31912 / 0.73129 | 2.292× | 0.054084 / 0.17596 | 3.253× | max abs error vs reference | 2.861023e-06 / 0 |
| StandardScaler | 65536 / 16384 | 16 | 0.50304 / 3.6405 | 7.237× | 0.086083 / 0.20392 | 2.369× | max abs error vs reference | 4.768372e-07 / 0 |
| DBSCAN | 8192 / 0 | 6 | 14.306 / 70.345 | 4.917× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 8192 / 0 | 6 | 73.295 / 116.36 | 1.588× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 65536 / 16384 | 16 | 0.953 / 4.1955 | 4.402× | 0.14638 / 0.39837 | 2.722× | adjusted Rand index | 1 / 1 |

## Small backend comparison

Metal was faster than scikit-learn in 13/18 fits and 6/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.045084 / 0.48508 | 0.669× | 0.003583 / 0.15692 | 0.266× | 2.753e-14 |
| LogisticRegression | cpu / cpu | 0.30825 / 0.824 | 1.220× | 0.005167 / 0.44208 | 0.152× | 0 |
| LinearSVC | cpu / cpu | 0.18375 / 0.68054 | 0.662× | 0.004833 / 0.14896 | 0.409× | 0 |
| GaussianNB | cpu / cpu | 0.026 / 0.1995 | 1.581× | 0.005208 / 0.17133 | 0.411× | 0 |
| KNeighborsClassifier | cpu / cpu | 0.008 / 0.47437 | 0.633× | 0.39813 / 0.79933 | 1.345× | 0 |
| KNeighborsRegressor | cpu / cpu | 0.005917 / 0.44125 | 0.491× | 0.32542 / 0.69825 | 1.169× | 0 |
| NearestCentroid | cpu / cpu | 0.021167 / 0.16296 | 1.892× | 0.008083 / 0.135 | 2.850× | 0 |
| DecisionTreeClassifier | cpu / cpu | 0.68233 / 0.99913 | 2.166× | 0.026042 / 0.15958 | 0.443× | 0 |
| DecisionTreeRegressor | cpu / cpu | 1.5282 / 2.0027 | 1.101× | 0.019792 / 0.15504 | 0.469× | 0 |
| GradientBoostingClassifier | cpu / cpu | 2.5892 / 3.0387 | 7.521× | 0.079 / 0.48621 | 0.466× | 0 |
| GradientBoostingRegressor | cpu / cpu | 2.2559 / 2.7312 | 7.479× | 0.062042 / 0.52617 | 0.360× | 0 |
| RandomForestClassifier | cpu / cpu | 7.7896 / 8.1822 | 1.234× | 0.40442 / 0.54633 | 1.170× | 0 |
| RandomForestRegressor | cpu / cpu | 19.28 / 19.323 | 1.066× | 0.21408 / 0.58204 | 1.279× | 0 |
| PCA | cpu / cpu | 0.029708 / 0.49317 | 0.325× | 0.004625 / 0.45633 | 0.094× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.012709 / 0.17346 | 1.048× | 0.004166 / 0.15679 | 0.290× | 0 |
| DBSCAN | cpu / — | 0.16079 / 0.203 | 3.849× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 0.33775 / 0.36333 | 2.305× | — | — | 0 |
| KMeans | cpu / cpu | 0.060667 / 0.33963 | 1.776× | 0.009125 / 0.15125 | 1.277× | 0 |

## Large backend comparison

Metal was faster than scikit-learn in 15/18 fits and 13/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.68554 / 1.2634 | 6.724× | 0.046542 / 0.42933 | 0.331× | 6.395e-14 |
| LogisticRegression | cpu / cpu | 11.873 / 14.661 | 1.284× | 0.082708 / 0.17029 | 1.258× | 0 |
| LinearSVC | cpu / cpu | 5.68 / 9.0083 | 3.284× | 0.062833 / 0.19379 | 2.325× | 0 |
| GaussianNB | cpu / cpu | 0.843 / 0.96354 | 4.407× | 0.13321 / 0.24025 | 3.826× | 0 |
| KNeighborsClassifier | cpu / metal | 0.082833 / 0.62008 | 0.773× | 7.0287 / 6.6138 | 1.601× | 0 |
| KNeighborsRegressor | cpu / metal | 0.090583 / 0.61292 | 0.257× | 6.613 / 7.5846 | 1.466× | 0 |
| NearestCentroid | cpu / cpu | 0.28833 / 0.71771 | 9.071× | 0.10125 / 0.16542 | 4.580× | 0 |
| DecisionTreeClassifier | metal / cpu | 30.785 / 21.312 | 20.411× | 0.27017 / 0.59858 | 1.343× | 0 |
| DecisionTreeRegressor | metal / cpu | 30.434 / 21.279 | 18.880× | 0.30462 / 0.66179 | 1.490× | 0 |
| GradientBoostingClassifier | metal / cpu | 124.67 / 116.36 | 32.092× | 0.93725 / 1.1446 | 3.438× | 0 |
| GradientBoostingRegressor | metal / cpu | 118.73 / 110.64 | 33.669× | 1.2336 / 0.9415 | 3.862× | 0 |
| RandomForestClassifier | metal / metal | 158.07 / 149.68 | 7.710× | 3.8741 / 1.3938 | 7.596× | 0 |
| RandomForestRegressor | metal / metal | 320.86 / 311.3 | 12.274× | 2.0409 / 1.119 | 12.020× | 0 |
| PCA | cpu / cpu | 0.31367 / 0.899 | 0.813× | 0.056 / 0.47092 | 0.374× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.521 / 0.67067 | 5.428× | 0.072875 / 0.47958 | 0.425× | 0 |
| DBSCAN | metal / — | 20.718 / 15.166 | 4.638× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 73.596 / 89.399 | 1.302× | — | — | 0 |
| KMeans | cpu / cpu | 0.95362 / 1.5931 | 2.634× | 0.15163 / 0.16971 | 2.347× | 0 |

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
