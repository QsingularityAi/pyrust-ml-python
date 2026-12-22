# Tabular benchmark

platform macOS-27.4-arm64-arm-64bit-Mach-O · cpu Apple M4 Pro · python 3.13.12 · numpy 2.5.5 · sklearn 1.10.0 · pyrust 0.2.3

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
| LinearRegression | 1024 / 512 | 8 | 0.043291 / 0.30808 | 7.117× | 0.00325 / 0.041833 | 12.872× | R2 | 1 / 1 |
| LogisticRegression | 1024 / 512 | 8 | 0.33658 / 0.897 | 2.665× | 0.004875 / 0.064 | 13.128× | accuracy | 0.9882812 / 0.9882812 |
| LinearSVC | 1024 / 512 | 8 | 0.23908 / 0.48462 | 2.027× | 0.005333 / 0.063834 | 11.970× | accuracy | 0.9921875 / 0.9921875 |
| GaussianNB | 1024 / 512 | 8 | 0.026792 / 0.29954 | 11.180× | 0.004917 / 0.066542 | 13.533× | accuracy | 0.9140625 / 0.9140625 |
| KNeighborsClassifier | 1024 / 512 | 8 | 0.007292 / 0.3235 | 44.364× | 0.42029 / 1.146 | 2.727× | accuracy | 0.8164062 / 0.8164062 |
| KNeighborsRegressor | 1024 / 512 | 8 | 0.00575 / 0.25517 | 44.377× | 0.29321 / 0.93233 | 3.180× | R2 | 0.7480872 / 0.7480872 |
| NearestCentroid | 1024 / 512 | 8 | 0.015 / 0.31817 | 21.211× | 0.006334 / 0.39329 | 62.092× | accuracy | 0.9023438 / 0.9023438 |
| DecisionTreeClassifier | 1024 / 512 | 8 | 0.69458 / 2.1209 | 3.053× | 0.027042 / 0.070625 | 2.612× | accuracy | 0.9238281 / 0.9199219 |
| DecisionTreeRegressor | 1024 / 512 | 8 | 1.6404 / 2.2643 | 1.380× | 0.024125 / 0.072459 | 3.003× | R2 | 0.9391262 / 0.9377215 |
| GradientBoostingClassifier | 1024 / 512 | 8 | 2.4771 / 22.693 | 9.161× | 0.074625 / 0.23287 | 3.121× | accuracy | 0.921875 / 0.9199219 |
| GradientBoostingRegressor | 1024 / 512 | 8 | 2.313 / 20.494 | 8.860× | 0.063667 / 0.20054 | 3.150× | R2 | 0.9041527 / 0.9073031 |
| RandomForestClassifier | 1024 / 512 | 8 | 7.9388 / 10.211 | 1.286× | 0.40592 / 0.63046 | 1.553× | accuracy | 0.9335938 / 0.9394531 |
| RandomForestRegressor | 1024 / 512 | 8 | 19.037 / 20.628 | 1.084× | 0.19546 / 0.75696 | 3.873× | R2 | 0.972953 / 0.9754806 |
| PCA | 1024 / 512 | 8 | 0.048041 / 0.1815 | 3.778× | 0.006625 / 0.043667 | 6.591× | max abs error vs reference | 1.430511e-06 / 0 |
| StandardScaler | 1024 / 512 | 8 | 0.014708 / 0.21792 | 14.816× | 0.004333 / 0.049916 | 11.520× | max abs error vs reference | 2.384186e-07 / 0 |
| DBSCAN | 512 / 0 | 6 | 0.17179 / 0.88075 | 5.127× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 512 / 0 | 6 | 0.35671 / 0.827 | 2.318× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 1024 / 512 | 8 | 0.052291 / 0.65996 | 12.621× | 0.0085 / 0.13396 | 15.760× | adjusted Rand index | 1 / 1 |

## Large

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 65536 / 16384 | 16 | 0.65325 / 8.4645 | 12.958× | 0.039208 / 0.14988 | 3.823× | R2 | 1 / 1 |
| LogisticRegression | 65536 / 16384 | 16 | 11.417 / 19.77 | 1.732× | 0.057208 / 0.21763 | 3.804× | accuracy | 0.9987793 / 0.9988403 |
| LinearSVC | 65536 / 16384 | 16 | 5.4312 / 32.422 | 5.970× | 0.0825 / 0.44675 | 5.415× | accuracy | 0.9989014 / 0.9989014 |
| GaussianNB | 65536 / 16384 | 16 | 0.81763 / 4.4227 | 5.409× | 0.20058 / 0.93429 | 4.658× | accuracy | 0.9330444 / 0.9330444 |
| KNeighborsClassifier | 16384 / 2048 | 16 | 0.098292 / 0.62017 | 6.309× | 7.8911 / 11.816 | 1.497× | accuracy | 0.8432617 / 0.8432617 |
| KNeighborsRegressor | 16384 / 2048 | 16 | 0.10938 / 0.24888 | 2.275× | 9.8817 / 10.712 | 1.084× | R2 | 0.7608911 / 0.7608911 |
| NearestCentroid | 65536 / 16384 | 16 | 0.33487 / 6.9975 | 20.896× | 0.11521 / 0.93525 | 8.118× | accuracy | 0.9919434 / 0.9919434 |
| DecisionTreeClassifier | 65536 / 16384 | 16 | 22.413 / 435.94 | 19.451× | 0.29042 / 0.83958 | 2.891× | accuracy | 0.9711914 / 0.9688721 |
| DecisionTreeRegressor | 65536 / 16384 | 16 | 22.042 / 414.52 | 18.806× | 0.23717 / 1.0668 | 4.498× | R2 | 0.9673468 / 0.9667228 |
| GradientBoostingClassifier | 65536 / 16384 | 16 | 120.56 / 3794.7 | 31.475× | 1.1823 / 3.9883 | 3.373× | accuracy | 0.9321289 / 0.9319458 |
| GradientBoostingRegressor | 65536 / 16384 | 16 | 113.35 / 3825.9 | 33.754× | 1.2232 / 3.7619 | 3.076× | R2 | 0.9072677 / 0.9073964 |
| RandomForestClassifier | 65536 / 16384 | 16 | 155.23 / 1165 | 7.505× | 1.1697 / 10.565 | 9.033× | accuracy | 0.9567261 / 0.9573364 |
| RandomForestRegressor | 65536 / 16384 | 16 | 315.72 / 3863.6 | 12.237× | 1.0605 / 13.872 | 13.081× | R2 | 0.9841271 / 0.9843334 |
| PCA | 65536 / 16384 | 16 | 0.42212 / 0.699 | 1.656× | 0.047458 / 0.16496 | 3.476× | max abs error vs reference | 2.861023e-06 / 0 |
| StandardScaler | 65536 / 16384 | 16 | 0.50846 / 3.9285 | 7.726× | 0.073458 / 0.25467 | 3.467× | max abs error vs reference | 4.768372e-07 / 0 |
| DBSCAN | 8192 / 0 | 6 | 14.259 / 70.45 | 4.941× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 8192 / 0 | 6 | 74.267 / 120.18 | 1.618× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 65536 / 16384 | 16 | 0.957 / 4.0792 | 4.262× | 0.13871 / 0.39771 | 2.867× | adjusted Rand index | 1 / 1 |

## Small backend comparison

Metal was faster than scikit-learn in 14/18 fits and 5/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.055208 / 0.50479 | 0.610× | 0.003 / 0.42671 | 0.098× | 2.753e-14 |
| LogisticRegression | cpu / cpu | 0.33367 / 0.91679 | 0.978× | 0.005083 / 0.45158 | 0.142× | 0 |
| LinearSVC | cpu / cpu | 0.21708 / 0.45404 | 1.067× | 0.005667 / 0.15533 | 0.411× | 0 |
| GaussianNB | cpu / cpu | 0.025125 / 0.20312 | 1.475× | 0.004541 / 0.17875 | 0.372× | 0 |
| KNeighborsClassifier | cpu / cpu | 0.009167 / 0.45042 | 0.718× | 0.40867 / 0.79692 | 1.438× | 0 |
| KNeighborsRegressor | cpu / cpu | 0.008708 / 0.13637 | 1.871× | 0.27308 / 0.71742 | 1.300× | 0 |
| NearestCentroid | cpu / cpu | 0.023375 / 0.16054 | 1.982× | 0.008625 / 0.13221 | 2.975× | 0 |
| DecisionTreeClassifier | cpu / cpu | 0.75083 / 1.195 | 1.775× | 0.028042 / 0.16896 | 0.418× | 0 |
| DecisionTreeRegressor | cpu / cpu | 1.5288 / 1.982 | 1.142× | 0.020833 / 0.16612 | 0.436× | 0 |
| GradientBoostingClassifier | cpu / cpu | 2.701 / 3.0243 | 7.504× | 0.074208 / 0.47758 | 0.488× | 0 |
| GradientBoostingRegressor | cpu / cpu | 2.4229 / 2.85 | 7.191× | 0.063417 / 0.48154 | 0.416× | 0 |
| RandomForestClassifier | cpu / cpu | 8.2654 / 8.393 | 1.217× | 0.42037 / 0.59971 | 1.051× | 0 |
| RandomForestRegressor | cpu / cpu | 19.754 / 20.281 | 1.017× | 0.20913 / 0.62179 | 1.217× | 0 |
| PCA | cpu / cpu | 0.034917 / 0.52021 | 0.349× | 0.004541 / 0.63917 | 0.068× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.01275 / 0.16379 | 1.330× | 0.004042 / 0.1525 | 0.327× | 0 |
| DBSCAN | cpu / — | 0.15837 / 0.53287 | 1.653× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 0.3295 / 0.69379 | 1.192× | — | — | 0 |
| KMeans | cpu / cpu | 0.085291 / 0.46887 | 1.408× | 0.009959 / 0.14267 | 0.939× | 0 |

## Large backend comparison

Metal was faster than scikit-learn in 15/18 fits and 13/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.61725 / 1.2461 | 6.793× | 0.044041 / 0.18592 | 0.806× | 6.395e-14 |
| LogisticRegression | cpu / cpu | 12.42 / 13.904 | 1.422× | 0.084917 / 0.21417 | 1.016× | 0 |
| LinearSVC | cpu / cpu | 5.3154 / 10.175 | 3.187× | 0.201 / 0.2085 | 2.143× | 0 |
| GaussianNB | cpu / cpu | 0.87458 / 0.86008 | 5.142× | 0.15338 / 0.22167 | 4.215× | 0 |
| KNeighborsClassifier | cpu / metal | 0.086917 / 0.65904 | 0.941× | 7.0025 / 7.5195 | 1.571× | 0 |
| KNeighborsRegressor | cpu / metal | 0.055458 / 0.67896 | 0.367× | 8.494 / 7.8741 | 1.360× | 0 |
| NearestCentroid | cpu / cpu | 0.29225 / 0.71154 | 9.834× | 0.12508 / 0.18033 | 5.186× | 0 |
| DecisionTreeClassifier | metal / cpu | 31.168 / 21.896 | 19.909× | 0.29075 / 0.71496 | 1.174× | 0 |
| DecisionTreeRegressor | metal / cpu | 32.216 / 23.157 | 17.900× | 0.18667 / 0.68808 | 1.550× | 0 |
| GradientBoostingClassifier | metal / cpu | 132.11 / 125.12 | 30.327× | 0.98971 / 1.0046 | 3.970× | 0 |
| GradientBoostingRegressor | metal / cpu | 125.86 / 114.1 | 33.530× | 1.0747 / 1.025 | 3.670× | 0 |
| RandomForestClassifier | metal / metal | 165.08 / 157.07 | 7.417× | 3.8464 / 1.4675 | 7.199× | 0 |
| RandomForestRegressor | metal / metal | 324.11 / 320.77 | 12.045× | 2.0466 / 1.2725 | 10.901× | 0 |
| PCA | cpu / cpu | 0.30242 / 0.96746 | 0.723× | 0.0575 / 0.47563 | 0.347× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.52412 / 0.71762 | 5.474× | 0.078542 / 0.18192 | 1.400× | 0 |
| DBSCAN | metal / — | 21.149 / 19.113 | 3.686× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 74.773 / 91.112 | 1.319× | — | — | 0 |
| KMeans | cpu / cpu | 0.95383 / 1.5358 | 2.656× | 0.12662 / 0.46742 | 0.851× | 0 |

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
