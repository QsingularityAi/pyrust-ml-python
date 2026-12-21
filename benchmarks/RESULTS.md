# Tabular benchmark

platform macOS-27.4-arm64-arm-64bit-Mach-O · cpu Apple M4 Pro · python 3.13.12 · numpy 2.5.5 · sklearn 1.10.0 · pyrust 0.2.0

Forced Metal was faster than scikit-learn in 32/36 fits and 19/32 predictions or transforms in this run.

Times are milliseconds, with PyRust ML auto first and scikit-learn second. Speedup divides scikit-learn time by PyRust ML time. Scores use the same order. Higher scores are better except for maximum absolute error, where zero is best.

One synthetic workload per size cannot predict performance on your table. Targets are noise-free linear functions or their signs. Clusters are well separated. The libraries use different solvers, tree splits, precision and parallelism. PyRust ML uses histogram splits, which can change validation scores. Small timing differences can reverse between runs.

| Mode | Faster fits vs sklearn | Faster inference vs sklearn | Largest output difference vs CPU |
|---|---:|---:|---:|
| Auto | 36/36 | 32/32 | 0 |
| CPU | 36/36 | 32/32 | 0 |
| Metal | 32/36 | 19/32 | 9.537e-07 |

Auto used Metal for 11 of the 68 operations. See the backend tables below for each selection.

## Small

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 1024 / 512 | 8 | 0.043375 / 0.43971 | 10.137× | 0.004125 / 0.045458 | 11.020× | R2 | 1 / 1 |
| LogisticRegression | 1024 / 512 | 8 | 0.47196 / 1.1313 | 2.397× | 0.007666 / 0.075084 | 9.794× | accuracy | 0.9882812 / 0.9882812 |
| LinearSVC | 1024 / 512 | 8 | 0.29387 / 0.58788 | 2.000× | 0.005792 / 0.072958 | 12.596× | accuracy | 0.9921875 / 0.9921875 |
| GaussianNB | 1024 / 512 | 8 | 0.026542 / 0.32504 | 12.246× | 0.0055 / 0.0695 | 12.636× | accuracy | 0.9140625 / 0.9140625 |
| KNeighborsClassifier | 1024 / 512 | 8 | 0.014667 / 0.42296 | 28.837× | 0.33717 / 1.2458 | 3.695× | accuracy | 0.8164062 / 0.8164062 |
| KNeighborsRegressor | 1024 / 512 | 8 | 0.008833 / 0.25338 | 28.685× | 0.29413 / 0.91808 | 3.121× | R2 | 0.7480872 / 0.7480872 |
| NearestCentroid | 1024 / 512 | 8 | 0.015917 / 0.38892 | 24.434× | 0.006666 / 0.44954 | 67.438× | accuracy | 0.9023438 / 0.9023438 |
| DecisionTreeClassifier | 1024 / 512 | 8 | 0.65229 / 2.1291 | 3.264× | 0.025709 / 0.079875 | 3.107× | accuracy | 0.9238281 / 0.9199219 |
| DecisionTreeRegressor | 1024 / 512 | 8 | 1.6015 / 2.2156 | 1.383× | 0.021792 / 0.071583 | 3.285× | R2 | 0.9391262 / 0.9377215 |
| GradientBoostingClassifier | 1024 / 512 | 8 | 2.563 / 22.398 | 8.739× | 0.07825 / 0.23933 | 3.059× | accuracy | 0.921875 / 0.9199219 |
| GradientBoostingRegressor | 1024 / 512 | 8 | 2.3933 / 20.864 | 8.718× | 0.062417 / 0.21588 | 3.459× | R2 | 0.9041527 / 0.9073031 |
| RandomForestClassifier | 1024 / 512 | 8 | 8.3917 / 10.527 | 1.255× | 0.46592 / 0.61758 | 1.326× | accuracy | 0.9335938 / 0.9394531 |
| RandomForestRegressor | 1024 / 512 | 8 | 19.636 / 21.256 | 1.082× | 0.21563 / 0.78758 | 3.653× | R2 | 0.972953 / 0.9754806 |
| PCA | 1024 / 512 | 8 | 0.029875 / 0.15404 | 5.156× | 0.005417 / 0.047958 | 8.853× | max abs error vs reference | 1.430511e-06 / 0 |
| StandardScaler | 1024 / 512 | 8 | 0.018083 / 0.19629 | 10.855× | 0.004334 / 0.04875 | 11.248× | max abs error vs reference | 2.384186e-07 / 0 |
| DBSCAN | 512 / 0 | 6 | 0.13667 / 0.91833 | 6.720× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 512 / 0 | 6 | 0.352 / 0.85392 | 2.426× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 1024 / 512 | 8 | 0.052208 / 0.64471 | 12.349× | 0.008834 / 0.14658 | 16.593× | adjusted Rand index | 1 / 1 |

## Large

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 65536 / 16384 | 16 | 0.59929 / 8.4415 | 14.086× | 0.071792 / 0.11458 | 1.596× | R2 | 1 / 1 |
| LogisticRegression | 65536 / 16384 | 16 | 13.262 / 19.274 | 1.453× | 0.06 / 0.20488 | 3.415× | accuracy | 0.9987793 / 0.9988403 |
| LinearSVC | 65536 / 16384 | 16 | 5.586 / 31.725 | 5.679× | 0.17087 / 0.43392 | 2.539× | accuracy | 0.9989014 / 0.9989014 |
| GaussianNB | 65536 / 16384 | 16 | 0.89829 / 4.3917 | 4.889× | 0.19987 / 0.88167 | 4.411× | accuracy | 0.9330444 / 0.9330444 |
| KNeighborsClassifier | 16384 / 2048 | 16 | 0.095708 / 0.59671 | 6.235× | 8.219 / 11.755 | 1.430× | accuracy | 0.8432617 / 0.8432617 |
| KNeighborsRegressor | 16384 / 2048 | 16 | 0.11033 / 0.25162 | 2.281× | 7.5216 / 11.786 | 1.567× | R2 | 0.7608911 / 0.7608911 |
| NearestCentroid | 65536 / 16384 | 16 | 0.37796 / 6.7993 | 17.990× | 0.13279 / 1.0114 | 7.617× | accuracy | 0.9919434 / 0.9919434 |
| DecisionTreeClassifier | 65536 / 16384 | 16 | 22.201 / 440.91 | 19.860× | 0.26854 / 0.82008 | 3.054× | accuracy | 0.9711914 / 0.9688721 |
| DecisionTreeRegressor | 65536 / 16384 | 16 | 22.841 / 410.64 | 17.978× | 0.18229 / 1.0648 | 5.841× | R2 | 0.9673468 / 0.9667228 |
| GradientBoostingClassifier | 65536 / 16384 | 16 | 125.56 / 3800.3 | 30.268× | 0.94208 / 4.014 | 4.261× | accuracy | 0.9321289 / 0.9319458 |
| GradientBoostingRegressor | 65536 / 16384 | 16 | 116.17 / 3797.5 | 32.689× | 1.1184 / 3.8006 | 3.398× | R2 | 0.9072677 / 0.9073964 |
| RandomForestClassifier | 65536 / 16384 | 16 | 151.89 / 1193.2 | 7.856× | 3.026 / 10.097 | 3.337× | accuracy | 0.9567261 / 0.9573364 |
| RandomForestRegressor | 65536 / 16384 | 16 | 320.67 / 3902.9 | 12.171× | 0.70671 / 13.688 | 19.369× | R2 | 0.9841271 / 0.9843334 |
| PCA | 65536 / 16384 | 16 | 0.35167 / 0.85679 | 2.436× | 0.061958 / 0.17933 | 2.894× | max abs error vs reference | 2.861023e-06 / 0 |
| StandardScaler | 65536 / 16384 | 16 | 0.56988 / 4.4398 | 7.791× | 0.06725 / 0.30038 | 4.467× | max abs error vs reference | 4.768372e-07 / 0 |
| DBSCAN | 8192 / 0 | 6 | 14.221 / 71.322 | 5.015× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 8192 / 0 | 6 | 73.698 / 118.15 | 1.603× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 65536 / 16384 | 16 | 1.0123 / 4.2387 | 4.187× | 0.16187 / 0.38725 | 2.392× | adjusted Rand index | 1 / 1 |

## Small backend comparison

Metal was faster than scikit-learn in 16/18 fits and 7/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.0635 / 0.20021 | 2.196× | 0.004417 / 0.25446 | 0.179× | 2.753e-14 |
| LogisticRegression | cpu / cpu | 0.45821 / 0.88162 | 1.283× | 0.006625 / 0.199 | 0.377× | 0 |
| LinearSVC | cpu / cpu | 0.27779 / 0.47521 | 1.237× | 0.006584 / 0.15221 | 0.479× | 0 |
| GaussianNB | cpu / cpu | 0.025417 / 0.18088 | 1.797× | 0.005083 / 0.15717 | 0.442× | 0 |
| KNeighborsClassifier | cpu / cpu | 0.010333 / 0.15029 | 2.814× | 0.37338 / 0.84996 | 1.466× | 0 |
| KNeighborsRegressor | cpu / cpu | 0.009375 / 0.14012 | 1.808× | 0.29354 / 0.74842 | 1.227× | 0 |
| NearestCentroid | cpu / cpu | 0.028875 / 0.17525 | 2.219× | 0.012542 / 0.1385 | 3.246× | 0 |
| DecisionTreeClassifier | cpu / cpu | 0.65867 / 0.80108 | 2.658× | 0.024625 / 0.16721 | 0.478× | 0 |
| DecisionTreeRegressor | cpu / cpu | 1.5842 / 1.9963 | 1.110× | 0.022125 / 0.16262 | 0.440× | 0 |
| GradientBoostingClassifier | cpu / cpu | 2.8504 / 2.6624 | 8.413× | 0.083459 / 0.64892 | 0.369× | 0 |
| GradientBoostingRegressor | cpu / cpu | 2.5256 / 3.052 | 6.836× | 0.066208 / 0.20913 | 1.032× | 0 |
| RandomForestClassifier | cpu / cpu | 8.2304 / 8.5555 | 1.230× | 0.4345 / 0.38371 | 1.610× | 0 |
| RandomForestRegressor | cpu / cpu | 20.403 / 20.262 | 1.049× | 0.2155 / 0.58004 | 1.358× | 0 |
| PCA | cpu / cpu | 0.02925 / 0.165 | 0.934× | 0.004333 / 0.11608 | 0.413× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.014125 / 0.47571 | 0.413× | 0.004334 / 0.45196 | 0.108× | 0 |
| DBSCAN | cpu / — | 0.16408 / 0.31725 | 2.895× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 0.35075 / 0.6235 | 1.370× | — | — | 0 |
| KMeans | cpu / cpu | 0.064875 / 0.60337 | 1.069× | 0.01075 / 0.12571 | 1.166× | 0 |

## Large backend comparison

Metal was faster than scikit-learn in 16/18 fits and 12/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.69679 / 1.1837 | 7.132× | 0.06375 / 0.18517 | 0.619× | 8.704e-14 |
| LogisticRegression | cpu / cpu | 13.4 / 15.187 | 1.269× | 0.066875 / 0.25929 | 0.790× | 0 |
| LinearSVC | cpu / cpu | 5.5325 / 9.3857 | 3.380× | 0.058125 / 0.22875 | 1.897× | 0 |
| GaussianNB | cpu / cpu | 0.92775 / 0.99392 | 4.419× | 0.18488 / 0.27354 | 3.223× | 0 |
| KNeighborsClassifier | cpu / metal | 0.13329 / 0.27525 | 2.168× | 6.9167 / 7.8396 | 1.499× | 0 |
| KNeighborsRegressor | cpu / metal | 0.12254 / 0.62062 | 0.405× | 6.8847 / 9.1781 | 1.284× | 0 |
| NearestCentroid | cpu / cpu | 0.45437 / 0.71862 | 9.462× | 0.13121 / 0.16104 | 6.280× | 0 |
| DecisionTreeClassifier | metal / cpu | 32.277 / 22.022 | 20.021× | 0.33004 / 0.53221 | 1.541× | 0 |
| DecisionTreeRegressor | metal / cpu | 32.853 / 23.128 | 17.755× | 0.20354 / 0.62392 | 1.707× | 0 |
| GradientBoostingClassifier | metal / cpu | 134.06 / 125.33 | 30.322× | 0.94567 / 0.87483 | 4.588× | 0 |
| GradientBoostingRegressor | metal / cpu | 129.02 / 122.59 | 30.977× | 1.0283 / 0.99496 | 3.820× | 0 |
| RandomForestClassifier | metal / metal | 159.97 / 151.93 | 7.854× | 3.7434 / 3.0747 | 3.284× | 0 |
| RandomForestRegressor | metal / metal | 332.8 / 324.38 | 12.032× | 1.486 / 1.1482 | 11.921× | 0 |
| PCA | cpu / cpu | 0.35975 / 1.0704 | 0.800× | 0.055875 / 0.28413 | 0.631× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.62729 / 0.38817 | 11.438× | 0.09975 / 0.42625 | 0.705× | 0 |
| DBSCAN | metal / — | 20.732 / 17.307 | 4.121× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 74.506 / 84.089 | 1.405× | — | — | 0 |
| KMeans | cpu / cpu | 1.0766 / 2.2884 | 1.852× | 0.14529 / 0.22867 | 1.694× | 0 |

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
