# Tabular benchmark

platform macOS-27.4-arm64-arm-64bit-Mach-O · cpu Apple M4 Pro · python 3.13.12 · numpy 2.5.5 · sklearn 1.10.0 · pyrust 0.1.2

Forced Metal was faster than scikit-learn in 28/36 fits and 18/32 predictions or transforms in this run.

Times are milliseconds, with PyRust ML auto first and scikit-learn second. Speedup divides scikit-learn time by PyRust ML time. Scores use the same order. Higher scores are better except for maximum absolute error, where zero is best.

One synthetic workload per size cannot predict performance on your table. Targets are noise-free linear functions or their signs. Clusters are well separated. The libraries use different solvers, tree splits, precision and parallelism. PyRust ML uses histogram splits, which can change validation scores. Small timing differences can reverse between runs.

| Mode | Faster fits vs sklearn | Faster inference vs sklearn | Largest output difference vs CPU |
|---|---:|---:|---:|
| Auto | 36/36 | 32/32 | 0 |
| CPU | 36/36 | 32/32 | 0 |
| Metal | 28/36 | 18/32 | 9.537e-07 |

Auto used Metal for 11 of the 68 operations. See the backend tables below for each selection.

## Small

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 1024 / 512 | 8 | 0.048333 / 0.36979 | 7.651× | 0.00475 / 0.042875 | 9.026× | R2 | 1 / 1 |
| LogisticRegression | 1024 / 512 | 8 | 0.49204 / 1.0892 | 2.214× | 0.008042 / 0.073958 | 9.196× | accuracy | 0.9882812 / 0.9882812 |
| LinearSVC | 1024 / 512 | 8 | 0.35704 / 0.46887 | 1.313× | 0.005542 / 0.06425 | 11.593× | accuracy | 0.9921875 / 0.9921875 |
| GaussianNB | 1024 / 512 | 8 | 0.027583 / 0.32142 | 11.653× | 0.006042 / 0.069209 | 11.455× | accuracy | 0.9140625 / 0.9140625 |
| KNeighborsClassifier | 1024 / 512 | 8 | 0.011167 / 0.36967 | 33.104× | 0.39742 / 1.2236 | 3.079× | accuracy | 0.8164062 / 0.8164062 |
| KNeighborsRegressor | 1024 / 512 | 8 | 0.012 / 0.34654 | 28.879× | 0.30575 / 1.0612 | 3.471× | R2 | 0.7480872 / 0.7480872 |
| NearestCentroid | 1024 / 512 | 8 | 0.01475 / 0.31696 | 21.489× | 0.006791 / 0.25808 | 38.004× | accuracy | 0.9023438 / 0.9023438 |
| DecisionTreeClassifier | 1024 / 512 | 8 | 0.6395 / 2.082 | 3.256× | 0.0215 / 0.068041 | 3.165× | accuracy | 0.9238281 / 0.9199219 |
| DecisionTreeRegressor | 1024 / 512 | 8 | 1.4938 / 2.2011 | 1.473× | 0.021333 / 0.0735 | 3.445× | R2 | 0.9391262 / 0.9377215 |
| GradientBoostingClassifier | 1024 / 512 | 8 | 2.6918 / 22.691 | 8.430× | 0.076625 / 0.26054 | 3.400× | accuracy | 0.921875 / 0.9199219 |
| GradientBoostingRegressor | 1024 / 512 | 8 | 2.2571 / 20.04 | 8.878× | 0.064542 / 0.19754 | 3.061× | R2 | 0.9041527 / 0.9073031 |
| RandomForestClassifier | 1024 / 512 | 8 | 8.2379 / 10.627 | 1.290× | 0.41492 / 0.63833 | 1.538× | accuracy | 0.9335938 / 0.9394531 |
| RandomForestRegressor | 1024 / 512 | 8 | 19.026 / 20.257 | 1.065× | 0.20963 / 0.75613 | 3.607× | R2 | 0.972953 / 0.9754806 |
| PCA | 1024 / 512 | 8 | 0.030416 / 0.14325 | 4.710× | 0.004958 / 0.046833 | 9.446× | max abs error vs reference | 1.430511e-06 / 0 |
| StandardScaler | 1024 / 512 | 8 | 0.017666 / 0.19062 | 10.791× | 0.004417 / 0.049541 | 11.216× | max abs error vs reference | 2.384186e-07 / 0 |
| DBSCAN | 512 / 0 | 6 | 0.16671 / 0.85825 | 5.148× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 512 / 0 | 6 | 0.31462 / 0.78542 | 2.496× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 1024 / 512 | 8 | 0.057417 / 0.48121 | 8.381× | 0.009458 / 0.083584 | 8.837× | adjusted Rand index | 1 / 1 |

## Large

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 65536 / 16384 | 16 | 0.62421 / 8.395 | 13.449× | 0.07375 / 0.133 | 1.803× | R2 | 1 / 1 |
| LogisticRegression | 65536 / 16384 | 16 | 11.759 / 19.022 | 1.618× | 0.0675 / 0.2345 | 3.474× | accuracy | 0.9987793 / 0.9988403 |
| LinearSVC | 65536 / 16384 | 16 | 5.786 / 30.148 | 5.210× | 0.05525 / 0.44158 | 7.992× | accuracy | 0.9989014 / 0.9989014 |
| GaussianNB | 65536 / 16384 | 16 | 0.85767 / 4.2058 | 4.904× | 0.15958 / 0.91879 | 5.757× | accuracy | 0.9330444 / 0.9330444 |
| KNeighborsClassifier | 16384 / 2048 | 16 | 0.10462 / 0.59004 | 5.640× | 8.3205 / 11.743 | 1.411× | accuracy | 0.8432617 / 0.8432617 |
| KNeighborsRegressor | 16384 / 2048 | 16 | 0.078458 / 0.19733 | 2.515× | 11.998 / 12.547 | 1.046× | R2 | 0.7608911 / 0.7608911 |
| NearestCentroid | 65536 / 16384 | 16 | 0.37167 / 6.9739 | 18.764× | 0.12879 / 1.0476 | 8.134× | accuracy | 0.9919434 / 0.9919434 |
| DecisionTreeClassifier | 65536 / 16384 | 16 | 22.679 / 437.01 | 19.269× | 0.27654 / 0.84562 | 3.058× | accuracy | 0.9711914 / 0.9688721 |
| DecisionTreeRegressor | 65536 / 16384 | 16 | 21.672 / 396.59 | 18.299× | 0.18133 / 0.97342 | 5.368× | R2 | 0.9673468 / 0.9667228 |
| GradientBoostingClassifier | 65536 / 16384 | 16 | 122.39 / 3711.3 | 30.324× | 1.1643 / 3.9783 | 3.417× | accuracy | 0.9321289 / 0.9319458 |
| GradientBoostingRegressor | 65536 / 16384 | 16 | 114.55 / 3723.7 | 32.507× | 1.3308 / 3.7449 | 2.814× | R2 | 0.9072677 / 0.9073964 |
| RandomForestClassifier | 65536 / 16384 | 16 | 149.81 / 1151.1 | 7.684× | 3.063 / 9.9407 | 3.245× | accuracy | 0.9567261 / 0.9573364 |
| RandomForestRegressor | 65536 / 16384 | 16 | 312.6 / 3812.8 | 12.197× | 1.5251 / 13.318 | 8.733× | R2 | 0.9841271 / 0.9843334 |
| PCA | 65536 / 16384 | 16 | 0.36254 / 0.68575 | 1.892× | 0.057 / 0.16492 | 2.893× | max abs error vs reference | 2.861023e-06 / 0 |
| StandardScaler | 65536 / 16384 | 16 | 0.56525 / 3.6315 | 6.425× | 0.089708 / 0.24296 | 2.708× | max abs error vs reference | 4.768372e-07 / 0 |
| DBSCAN | 8192 / 0 | 6 | 16.861 / 70.948 | 4.208× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 8192 / 0 | 6 | 73.258 / 116.17 | 1.586× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 65536 / 16384 | 16 | 0.99517 / 3.9518 | 3.971× | 0.20087 / 0.36204 | 1.802× | adjusted Rand index | 1 / 1 |

## Small backend comparison

Metal was faster than scikit-learn in 13/18 fits and 6/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.06225 / 0.94783 | 0.390× | 0.00425 / 0.31162 | 0.138× | 3.73e-14 |
| LogisticRegression | cpu / cpu | 0.44562 / 0.9095 | 1.198× | 0.006458 / 0.14992 | 0.493× | 0 |
| LinearSVC | cpu / cpu | 0.32675 / 0.498 | 0.942× | 0.005708 / 0.13196 | 0.487× | 0 |
| GaussianNB | cpu / cpu | 0.026583 / 0.1735 | 1.853× | 0.005834 / 0.17071 | 0.405× | 0 |
| KNeighborsClassifier | cpu / cpu | 0.01475 / 0.167 | 2.214× | 0.48058 / 0.92483 | 1.323× | 0 |
| KNeighborsRegressor | cpu / cpu | 0.016917 / 0.48171 | 0.719× | 0.32562 / 0.96783 | 1.096× | 0 |
| NearestCentroid | cpu / cpu | 0.016666 / 0.16296 | 1.945× | 0.007167 / 0.11175 | 2.309× | 0 |
| DecisionTreeClassifier | cpu / cpu | 0.75658 / 0.98175 | 2.121× | 0.029125 / 0.18238 | 0.373× | 0 |
| DecisionTreeRegressor | cpu / cpu | 1.615 / 1.8723 | 1.176× | 0.022209 / 0.14383 | 0.511× | 0 |
| GradientBoostingClassifier | cpu / cpu | 2.7124 / 2.6687 | 8.503× | 0.079 / 0.23875 | 1.091× | 0 |
| GradientBoostingRegressor | cpu / cpu | 2.342 / 2.5953 | 7.722× | 0.072333 / 0.23804 | 0.830× | 0 |
| RandomForestClassifier | cpu / cpu | 8.2317 / 8.4098 | 1.264× | 0.45871 / 0.6 | 1.064× | 0 |
| RandomForestRegressor | cpu / cpu | 19.424 / 19.539 | 1.037× | 0.20388 / 0.57796 | 1.308× | 0 |
| PCA | cpu / cpu | 0.032584 / 0.37658 | 0.380× | 0.005416 / 0.14046 | 0.333× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.015334 / 0.17379 | 1.097× | 0.004833 / 0.15142 | 0.327× | 0 |
| DBSCAN | cpu / — | 0.18929 / 0.34533 | 2.485× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 0.31771 / 0.68096 | 1.153× | — | — | 0 |
| KMeans | cpu / cpu | 0.06275 / 0.614 | 0.784× | 0.009625 / 0.13679 | 0.611× | 0 |

## Large backend comparison

Metal was faster than scikit-learn in 15/18 fits and 12/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.63487 / 2.2667 | 3.704× | 0.059542 / 0.23012 | 0.578× | 6.928e-14 |
| LogisticRegression | cpu / cpu | 13.24 / 16.053 | 1.185× | 0.066709 / 0.31233 | 0.751× | 0 |
| LinearSVC | cpu / cpu | 5.7459 / 9.6571 | 3.122× | 0.092958 / 0.25738 | 1.716× | 0 |
| GaussianNB | cpu / cpu | 0.92637 / 1.0738 | 3.917× | 0.19283 / 0.28229 | 3.255× | 0 |
| KNeighborsClassifier | cpu / metal | 0.11033 / 0.69292 | 0.852× | 6.6994 / 7.4101 | 1.585× | 0 |
| KNeighborsRegressor | cpu / metal | 0.084958 / 0.42075 | 0.469× | 6.981 / 12.046 | 1.042× | 0 |
| NearestCentroid | cpu / cpu | 0.42538 / 0.95621 | 7.293× | 0.14463 / 0.2345 | 4.467× | 0 |
| DecisionTreeClassifier | metal / cpu | 31.883 / 21.946 | 19.913× | 0.48925 / 0.60533 | 1.397× | 0 |
| DecisionTreeRegressor | metal / cpu | 30.655 / 22.337 | 17.754× | 0.21046 / 0.70237 | 1.386× | 0 |
| GradientBoostingClassifier | metal / cpu | 132.02 / 129.05 | 28.758× | 1.0715 / 1.5895 | 2.503× | 0 |
| GradientBoostingRegressor | metal / cpu | 124.93 / 119.1 | 31.266× | 1.1996 / 1.5974 | 2.344× | 0 |
| RandomForestClassifier | metal / metal | 153.61 / 148.57 | 7.748× | 4.0542 / 3.0353 | 3.275× | 0 |
| RandomForestRegressor | metal / metal | 320.81 / 312.83 | 12.188× | 2.2443 / 1.5919 | 8.366× | 0 |
| PCA | cpu / cpu | 0.33763 / 2.0959 | 0.327× | 0.063166 / 0.524 | 0.315× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.5865 / 0.89767 | 4.046× | 0.05175 / 0.2705 | 0.898× | 0 |
| DBSCAN | metal / — | 20.675 / 16.47 | 4.308× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 73.453 / 78.121 | 1.487× | — | — | 0 |
| KMeans | cpu / cpu | 0.98875 / 2.0953 | 1.886× | 0.14529 / 0.23175 | 1.562× | 0 |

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
