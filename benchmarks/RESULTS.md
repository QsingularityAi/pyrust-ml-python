# Tabular benchmark

platform macOS-27.4-arm64-arm-64bit-Mach-O · cpu Apple M4 Pro · python 3.13.12 · numpy 2.5.5 · sklearn 1.10.0 · pyrust 0.1.1

PyRust ML auto was faster in 36/36 fits and 32/32 predictions or transforms in this run.

Times are milliseconds, with PyRust ML auto first and scikit-learn second. Speedup divides scikit-learn time by PyRust ML time. Scores use the same order. Higher scores are better except for maximum absolute error, where zero is best.

One synthetic workload per size cannot predict performance on your table. Targets are noise-free linear functions or their signs. Clusters are well separated. The libraries use different solvers, tree splits, precision and parallelism. PyRust ML uses histogram splits, which can change validation scores. Small timing differences can reverse between runs.

| Mode | Faster fits vs sklearn | Faster inference vs sklearn | Largest output difference vs CPU |
|---|---:|---:|---:|
| Auto | 36/36 | 32/32 | 0 |
| CPU | 36/36 | 32/32 | 0 |
| Metal | 23/36 | 10/32 | 9.537e-07 |

Auto used Metal for 11 of the 68 operations. See the backend tables below for each selection.

## Small

Faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 1024 / 512 | 8 | 0.0485 / 0.30617 | 6.313× | 0.004583 / 0.044209 | 9.646× | R2 | 1 / 1 |
| LogisticRegression | 1024 / 512 | 8 | 0.50967 / 1.2158 | 2.386× | 0.008875 / 0.084917 | 9.568× | accuracy | 0.9882812 / 0.9882812 |
| LinearSVC | 1024 / 512 | 8 | 0.38404 / 0.63575 | 1.655× | 0.009542 / 0.07975 | 8.358× | accuracy | 0.9921875 / 0.9921875 |
| GaussianNB | 1024 / 512 | 8 | 0.032917 / 0.38642 | 11.739× | 0.008042 / 0.083042 | 10.326× | accuracy | 0.9140625 / 0.9140625 |
| KNeighborsClassifier | 1024 / 512 | 8 | 0.013208 / 0.38117 | 28.859× | 0.42483 / 1.3498 | 3.177× | accuracy | 0.8164062 / 0.8164062 |
| KNeighborsRegressor | 1024 / 512 | 8 | 0.011459 / 0.25683 | 22.413× | 0.32183 / 0.99479 | 3.091× | R2 | 0.7480872 / 0.7480872 |
| NearestCentroid | 1024 / 512 | 8 | 0.029417 / 0.41071 | 13.962× | 0.00875 / 0.45337 | 51.814× | accuracy | 0.9023438 / 0.9023438 |
| DecisionTreeClassifier | 1024 / 512 | 8 | 0.65904 / 2.0332 | 3.085× | 0.02425 / 0.068916 | 2.842× | accuracy | 0.9238281 / 0.9199219 |
| DecisionTreeRegressor | 1024 / 512 | 8 | 1.5437 / 2.2252 | 1.441× | 0.0215 / 0.07175 | 3.337× | R2 | 0.9391262 / 0.9377215 |
| GradientBoostingClassifier | 1024 / 512 | 8 | 2.4203 / 22.071 | 9.119× | 0.075875 / 0.20492 | 2.701× | accuracy | 0.921875 / 0.9199219 |
| GradientBoostingRegressor | 1024 / 512 | 8 | 2.0908 / 19.351 | 9.255× | 0.060833 / 0.18113 | 2.977× | R2 | 0.9041527 / 0.9073031 |
| RandomForestClassifier | 1024 / 512 | 8 | 7.7578 / 9.7096 | 1.252× | 0.39854 / 0.59488 | 1.493× | accuracy | 0.9335938 / 0.9394531 |
| RandomForestRegressor | 1024 / 512 | 8 | 18.782 / 19.979 | 1.064× | 0.20733 / 0.73242 | 3.533× | R2 | 0.972953 / 0.9754806 |
| PCA | 1024 / 512 | 8 | 0.032208 / 0.13875 | 4.308× | 0.005 / 0.044208 | 8.842× | max abs error vs reference | 1.430511e-06 / 0 |
| StandardScaler | 1024 / 512 | 8 | 0.012916 / 0.19717 | 15.265× | 0.004166 / 0.045666 | 10.962× | max abs error vs reference | 2.384186e-07 / 0 |
| DBSCAN | 512 / 0 | 6 | 0.1215 / 0.91287 | 7.513× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 512 / 0 | 6 | 0.31971 / 0.78258 | 2.448× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 1024 / 512 | 8 | 0.068541 / 0.42542 | 6.207× | 0.009167 / 0.079542 | 8.677× | adjusted Rand index | 1 / 1 |

## Large

Faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 65536 / 16384 | 16 | 0.61687 / 8.3085 | 13.469× | 0.046833 / 0.11071 | 2.364× | R2 | 1 / 1 |
| LogisticRegression | 65536 / 16384 | 16 | 11.415 / 18.344 | 1.607× | 0.067958 / 0.16887 | 2.485× | accuracy | 0.9987793 / 0.9988403 |
| LinearSVC | 65536 / 16384 | 16 | 5.6652 / 28.995 | 5.118× | 0.079125 / 0.40829 | 5.160× | accuracy | 0.9989014 / 0.9989014 |
| GaussianNB | 65536 / 16384 | 16 | 0.83892 / 4.092 | 4.878× | 0.14967 / 0.80112 | 5.353× | accuracy | 0.9330444 / 0.9330444 |
| KNeighborsClassifier | 16384 / 2048 | 16 | 0.10521 / 0.50738 | 4.823× | 7.4787 / 10.851 | 1.451× | accuracy | 0.8432617 / 0.8432617 |
| KNeighborsRegressor | 16384 / 2048 | 16 | 0.12458 / 0.22221 | 1.784× | 10.743 / 11.04 | 1.028× | R2 | 0.7608911 / 0.7608911 |
| NearestCentroid | 65536 / 16384 | 16 | 0.40425 / 6.8293 | 16.894× | 0.13025 / 0.83225 | 6.390× | accuracy | 0.9919434 / 0.9919434 |
| DecisionTreeClassifier | 65536 / 16384 | 16 | 21.396 / 427.75 | 19.992× | 0.32717 / 0.81046 | 2.477× | accuracy | 0.9711914 / 0.9688721 |
| DecisionTreeRegressor | 65536 / 16384 | 16 | 21.67 / 393.17 | 18.143× | 0.18371 / 0.95992 | 5.225× | R2 | 0.9673468 / 0.9667228 |
| GradientBoostingClassifier | 65536 / 16384 | 16 | 116.82 / 3654.3 | 31.282× | 1.2583 / 3.84 | 3.052× | accuracy | 0.9321289 / 0.9319458 |
| GradientBoostingRegressor | 65536 / 16384 | 16 | 110.98 / 3665.3 | 33.027× | 1.0468 / 3.6202 | 3.459× | R2 | 0.9072677 / 0.9073964 |
| RandomForestClassifier | 65536 / 16384 | 16 | 144.87 / 1130.2 | 7.801× | 3.225 / 9.875 | 3.062× | accuracy | 0.9567261 / 0.9573364 |
| RandomForestRegressor | 65536 / 16384 | 16 | 308.5 / 3800.1 | 12.318× | 1.8104 / 13.252 | 7.320× | R2 | 0.9841271 / 0.9843334 |
| PCA | 65536 / 16384 | 16 | 0.37279 / 0.69771 | 1.872× | 0.056666 / 0.16496 | 2.911× | max abs error vs reference | 2.861023e-06 / 0 |
| StandardScaler | 65536 / 16384 | 16 | 0.54492 / 3.713 | 6.814× | 0.10108 / 0.21229 | 2.100× | max abs error vs reference | 4.768372e-07 / 0 |
| DBSCAN | 8192 / 0 | 6 | 15.667 / 69.451 | 4.433× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 8192 / 0 | 6 | 73.356 / 114.96 | 1.567× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 65536 / 16384 | 16 | 1.3897 / 4.1506 | 2.987× | 0.34475 / 0.41529 | 1.205× | adjusted Rand index | 1 / 1 |

## Small backend comparison

Each time pair lists CPU then Metal in milliseconds. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Inference ms | Max absolute difference |
|---|---|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.057875 / 0.73033 | 0.004708 / 0.43754 | 4.619e-14 |
| LogisticRegression | cpu / cpu | 0.50354 / 4.2457 | 0.008833 / 0.23904 | 0 |
| LinearSVC | cpu / cpu | 0.35596 / 4.7534 | 0.008125 / 0.22871 | 0 |
| GaussianNB | cpu / cpu | 0.03275 / 0.69167 | 0.007167 / 0.25488 | 0 |
| KNeighborsClassifier | cpu / cpu | 0.013666 / 0.25575 | 0.41204 / 1.3388 | 0 |
| KNeighborsRegressor | cpu / cpu | 0.01075 / 0.50983 | 0.33467 / 1.2781 | 0 |
| NearestCentroid | cpu / cpu | 0.020542 / 0.3895 | 0.008041 / 0.22954 | 0 |
| DecisionTreeClassifier | cpu / cpu | 0.64504 / 1.057 | 0.0225 / 0.24817 | 0 |
| DecisionTreeRegressor | cpu / cpu | 1.6011 / 2.0144 | 0.019875 / 0.24008 | 0 |
| GradientBoostingClassifier | cpu / cpu | 2.4562 / 3.0143 | 0.074916 / 0.59133 | 0 |
| GradientBoostingRegressor | cpu / cpu | 2.1949 / 2.8544 | 0.0625 / 0.743 | 0 |
| RandomForestClassifier | cpu / cpu | 7.6703 / 8.3827 | 0.40471 / 0.69658 | 0 |
| RandomForestRegressor | cpu / cpu | 19.071 / 19.387 | 0.19725 / 0.76392 | 0 |
| PCA | cpu / cpu | 0.028833 / 0.7915 | 0.004792 / 0.46204 | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.01425 / 0.80592 | 0.004292 / 0.23967 | 0 |
| DBSCAN | cpu / — | 0.15875 / 0.378 | — | 0 |
| AgglomerativeClustering | cpu / — | 0.33554 / 0.82783 | — | 0 |
| KMeans | cpu / cpu | 0.074334 / 0.64863 | 0.0095 / 0.22129 | 0 |

## Large backend comparison

Each time pair lists CPU then Metal in milliseconds. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Inference ms | Max absolute difference |
|---|---|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.67317 / 4.0032 | 0.073166 / 0.43962 | 6.928e-14 |
| LogisticRegression | cpu / cpu | 11.707 / 26.436 | 0.070625 / 0.43104 | 0 |
| LinearSVC | cpu / cpu | 5.9355 / 25.543 | 0.055416 / 0.41487 | 0 |
| GaussianNB | cpu / cpu | 0.88862 / 2.5544 | 0.15175 / 0.85683 | 0 |
| KNeighborsClassifier | cpu / metal | 0.12742 / 0.81888 | 7.1788 / 7.5365 | 0 |
| KNeighborsRegressor | cpu / metal | 0.12237 / 0.80821 | 6.8885 / 10.746 | 0 |
| NearestCentroid | cpu / cpu | 0.37912 / 1.325 | 0.12571 / 0.39342 | 0 |
| DecisionTreeClassifier | metal / cpu | 31.215 / 21.908 | 0.36317 / 0.92454 | 0 |
| DecisionTreeRegressor | metal / cpu | 30.537 / 21.539 | 0.18854 / 1.1007 | 0 |
| GradientBoostingClassifier | metal / cpu | 126.42 / 117.35 | 0.97288 / 2.2672 | 0 |
| GradientBoostingRegressor | metal / cpu | 117.37 / 109.63 | 0.99525 / 2.0168 | 0 |
| RandomForestClassifier | metal / metal | 157.04 / 145.87 | 4.1407 / 3.4152 | 0 |
| RandomForestRegressor | metal / metal | 318.14 / 309.91 | 1.9837 / 2.1496 | 0 |
| PCA | cpu / cpu | 0.37396 / 3.7537 | 0.048875 / 0.63929 | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.57396 / 1.7062 | 0.089875 / 0.55671 | 0 |
| DBSCAN | metal / — | 20.762 / 15.976 | — | 0 |
| AgglomerativeClustering | cpu / — | 72.913 / 78.579 | — | 0 |
| KMeans | cpu / cpu | 1.2145 / 3.399 | 0.1535 / 0.40192 | 0 |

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
