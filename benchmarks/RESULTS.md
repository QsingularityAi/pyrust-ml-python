# Tabular benchmark

platform macOS-27.4-arm64-arm-64bit-Mach-O · cpu Apple M4 Pro · python 3.13.12 · numpy 2.5.5 · sklearn 1.10.0 · pyrust 0.2.1

Forced Metal was faster than scikit-learn in 31/36 fits and 15/32 predictions or transforms in this run.

Times are milliseconds, with PyRust ML auto first and scikit-learn second. Speedup divides scikit-learn time by PyRust ML time. Scores use the same order. Higher scores are better except for maximum absolute error, where zero is best.

One synthetic workload per size cannot predict performance on your table. Targets are noise-free linear functions or their signs. Clusters are well separated. The libraries use different solvers, tree splits, precision and parallelism. PyRust ML uses histogram splits, which can change validation scores. Small timing differences can reverse between runs.

| Mode | Faster fits vs sklearn | Faster inference vs sklearn | Largest output difference vs CPU |
|---|---:|---:|---:|
| Auto | 36/36 | 32/32 | 0 |
| CPU | 36/36 | 32/32 | 0 |
| Metal | 31/36 | 15/32 | 9.537e-07 |

Auto used Metal for 11 of the 68 operations. See the backend tables below for each selection.

## Small

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 1024 / 512 | 8 | 0.042792 / 0.28033 | 6.551× | 0.003 / 0.038833 | 12.944× | R2 | 1 / 1 |
| LogisticRegression | 1024 / 512 | 8 | 0.40137 / 0.90533 | 2.256× | 0.005375 / 0.067959 | 12.644× | accuracy | 0.9882812 / 0.9882812 |
| LinearSVC | 1024 / 512 | 8 | 0.276 / 0.46879 | 1.699× | 0.004708 / 0.06 | 12.744× | accuracy | 0.9921875 / 0.9921875 |
| GaussianNB | 1024 / 512 | 8 | 0.025833 / 0.29996 | 11.611× | 0.005417 / 0.066959 | 12.361× | accuracy | 0.9140625 / 0.9140625 |
| KNeighborsClassifier | 1024 / 512 | 8 | 0.00825 / 0.32979 | 39.975× | 0.36929 / 1.0548 | 2.856× | accuracy | 0.8164062 / 0.8164062 |
| KNeighborsRegressor | 1024 / 512 | 8 | 0.005584 / 0.20567 | 36.831× | 0.24063 / 0.82733 | 3.438× | R2 | 0.7480872 / 0.7480872 |
| NearestCentroid | 1024 / 512 | 8 | 0.014542 / 0.41321 | 28.415× | 0.006291 / 0.30075 | 47.806× | accuracy | 0.9023438 / 0.9023438 |
| DecisionTreeClassifier | 1024 / 512 | 8 | 0.63938 / 2.0714 | 3.240× | 0.01675 / 0.064875 | 3.873× | accuracy | 0.9238281 / 0.9199219 |
| DecisionTreeRegressor | 1024 / 512 | 8 | 1.5574 / 2.1912 | 1.407× | 0.019792 / 0.072875 | 3.682× | R2 | 0.9391262 / 0.9377215 |
| GradientBoostingClassifier | 1024 / 512 | 8 | 2.4468 / 22.462 | 9.180× | 0.07625 / 0.22529 | 2.955× | accuracy | 0.921875 / 0.9199219 |
| GradientBoostingRegressor | 1024 / 512 | 8 | 2.178 / 20.821 | 9.560× | 0.067417 / 0.19746 | 2.929× | R2 | 0.9041527 / 0.9073031 |
| RandomForestClassifier | 1024 / 512 | 8 | 8.0122 / 10.125 | 1.264× | 0.40971 / 0.60121 | 1.467× | accuracy | 0.9335938 / 0.9394531 |
| RandomForestRegressor | 1024 / 512 | 8 | 19.302 / 21.403 | 1.109× | 0.218 / 0.78579 | 3.605× | R2 | 0.972953 / 0.9754806 |
| PCA | 1024 / 512 | 8 | 0.033375 / 0.16162 | 4.843× | 0.004416 / 0.049667 | 11.247× | max abs error vs reference | 1.430511e-06 / 0 |
| StandardScaler | 1024 / 512 | 8 | 0.014125 / 0.24421 | 17.289× | 0.004584 / 0.050208 | 10.953× | max abs error vs reference | 2.384186e-07 / 0 |
| DBSCAN | 512 / 0 | 6 | 0.15354 / 0.88454 | 5.761× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 512 / 0 | 6 | 0.32525 / 0.851 | 2.616× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 1024 / 512 | 8 | 0.053666 / 0.59075 | 11.008× | 0.009 / 0.13662 | 15.181× | adjusted Rand index | 1 / 1 |

## Large

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 65536 / 16384 | 16 | 0.61567 / 8.4383 | 13.706× | 0.051541 / 0.14688 | 2.850× | R2 | 1 / 1 |
| LogisticRegression | 65536 / 16384 | 16 | 12.954 / 19.373 | 1.496× | 0.072834 / 0.2095 | 2.876× | accuracy | 0.9987793 / 0.9988403 |
| LinearSVC | 65536 / 16384 | 16 | 5.203 / 31.148 | 5.987× | 0.05575 / 0.43588 | 7.818× | accuracy | 0.9989014 / 0.9989014 |
| GaussianNB | 65536 / 16384 | 16 | 0.82321 / 4.3904 | 5.333× | 0.16392 / 0.94571 | 5.769× | accuracy | 0.9330444 / 0.9330444 |
| KNeighborsClassifier | 16384 / 2048 | 16 | 0.078417 / 0.58637 | 7.478× | 7.1787 / 10.961 | 1.527× | accuracy | 0.8432617 / 0.8432617 |
| KNeighborsRegressor | 16384 / 2048 | 16 | 0.089208 / 0.22971 | 2.575× | 7.8217 / 11.238 | 1.437× | R2 | 0.7608911 / 0.7608911 |
| NearestCentroid | 65536 / 16384 | 16 | 0.29596 / 6.469 | 21.858× | 0.11467 / 0.75796 | 6.610× | accuracy | 0.9919434 / 0.9919434 |
| DecisionTreeClassifier | 65536 / 16384 | 16 | 21.148 / 444.87 | 21.036× | 0.2295 / 0.84237 | 3.670× | accuracy | 0.9711914 / 0.9688721 |
| DecisionTreeRegressor | 65536 / 16384 | 16 | 22.356 / 412.06 | 18.431× | 0.17979 / 1.0645 | 5.920× | R2 | 0.9673468 / 0.9667228 |
| GradientBoostingClassifier | 65536 / 16384 | 16 | 119.05 / 3828 | 32.153× | 0.8645 / 4.1118 | 4.756× | accuracy | 0.9321289 / 0.9319458 |
| GradientBoostingRegressor | 65536 / 16384 | 16 | 110.05 / 3814.4 | 34.662× | 0.99825 / 3.7576 | 3.764× | R2 | 0.9072677 / 0.9073964 |
| RandomForestClassifier | 65536 / 16384 | 16 | 153.11 / 1175.7 | 7.679× | 3.0519 / 10.158 | 3.328× | accuracy | 0.9567261 / 0.9573364 |
| RandomForestRegressor | 65536 / 16384 | 16 | 315.6 / 3914 | 12.402× | 1.0267 / 13.158 | 12.816× | R2 | 0.9841271 / 0.9843334 |
| PCA | 65536 / 16384 | 16 | 0.31833 / 0.67825 | 2.131× | 0.057417 / 0.17096 | 2.977× | max abs error vs reference | 2.861023e-06 / 0 |
| StandardScaler | 65536 / 16384 | 16 | 0.50887 / 3.9203 | 7.704× | 0.065875 / 0.26683 | 4.051× | max abs error vs reference | 4.768372e-07 / 0 |
| DBSCAN | 8192 / 0 | 6 | 13.706 / 71.733 | 5.234× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 8192 / 0 | 6 | 73.894 / 118.32 | 1.601× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 65536 / 16384 | 16 | 1.0647 / 4.2366 | 3.979× | 0.12933 / 0.37367 | 2.889× | adjusted Rand index | 1 / 1 |

## Small backend comparison

Metal was faster than scikit-learn in 16/18 fits and 4/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.055708 / 0.2035 | 1.378× | 0.002792 / 0.14746 | 0.263× | 2.753e-14 |
| LogisticRegression | cpu / cpu | 0.40908 / 0.88396 | 1.024× | 0.005792 / 0.32542 | 0.209× | 0 |
| LinearSVC | cpu / cpu | 0.28779 / 0.43504 | 1.078× | 0.005375 / 0.15267 | 0.393× | 0 |
| GaussianNB | cpu / cpu | 0.024917 / 0.18163 | 1.652× | 0.004958 / 0.16446 | 0.407× | 0 |
| KNeighborsClassifier | cpu / cpu | 0.009167 / 0.44046 | 0.749× | 0.324 / 0.81 | 1.302× | 0 |
| KNeighborsRegressor | cpu / cpu | 0.006708 / 0.13471 | 1.527× | 0.25267 / 0.70813 | 1.168× | 0 |
| NearestCentroid | cpu / cpu | 0.020458 / 0.16796 | 2.460× | 0.008 / 0.13042 | 2.306× | 0 |
| DecisionTreeClassifier | cpu / cpu | 0.64838 / 1.0344 | 2.003× | 0.015791 / 0.15625 | 0.415× | 0 |
| DecisionTreeRegressor | cpu / cpu | 1.5034 / 1.9666 | 1.114× | 0.019583 / 0.15079 | 0.483× | 0 |
| GradientBoostingClassifier | cpu / cpu | 2.5774 / 2.7688 | 8.112× | 0.072584 / 0.52225 | 0.431× | 0 |
| GradientBoostingRegressor | cpu / cpu | 2.2834 / 2.7605 | 7.542× | 0.067583 / 0.46842 | 0.422× | 0 |
| RandomForestClassifier | cpu / cpu | 7.718 / 8.2615 | 1.226× | 0.43138 / 0.66054 | 0.910× | 0 |
| RandomForestRegressor | cpu / cpu | 20.2 / 20.208 | 1.059× | 0.22879 / 0.66129 | 1.188× | 0 |
| PCA | cpu / cpu | 0.028833 / 0.19162 | 0.843× | 0.004917 / 0.14658 | 0.339× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.014708 / 0.19142 | 1.276× | 0.004667 / 0.13775 | 0.364× | 0 |
| DBSCAN | cpu / — | 0.17579 / 0.2325 | 3.804× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 0.3505 / 0.74971 | 1.135× | — | — | 0 |
| KMeans | cpu / cpu | 0.077042 / 0.49721 | 1.188× | 0.010667 / 0.14467 | 0.944× | 0 |

## Large backend comparison

Metal was faster than scikit-learn in 15/18 fits and 11/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.67038 / 1.0685 | 7.897× | 0.040041 / 0.55708 | 0.264× | 6.395e-14 |
| LogisticRegression | cpu / cpu | 13.145 / 14.465 | 1.339× | 0.058042 / 0.288 | 0.727× | 0 |
| LinearSVC | cpu / cpu | 5.3721 / 8.7531 | 3.559× | 0.057542 / 0.21496 | 2.028× | 0 |
| GaussianNB | cpu / cpu | 0.85246 / 0.87838 | 4.998× | 0.18642 / 0.24117 | 3.921× | 0 |
| KNeighborsClassifier | cpu / metal | 0.094458 / 0.62792 | 0.934× | 7.1549 / 7.1213 | 1.539× | 0 |
| KNeighborsRegressor | cpu / metal | 0.086833 / 0.58662 | 0.392× | 6.7263 / 8.6543 | 1.299× | 0 |
| NearestCentroid | cpu / cpu | 0.29458 / 0.67204 | 9.626× | 0.24179 / 0.17904 | 4.233× | 0 |
| DecisionTreeClassifier | metal / cpu | 32.147 / 21.575 | 20.620× | 0.24596 / 0.67054 | 1.256× | 0 |
| DecisionTreeRegressor | metal / cpu | 32.034 / 22.458 | 18.348× | 0.1845 / 0.66242 | 1.607× | 0 |
| GradientBoostingClassifier | metal / cpu | 129.53 / 120.35 | 31.808× | 0.80542 / 1.1049 | 3.721× | 0 |
| GradientBoostingRegressor | metal / cpu | 122.76 / 112.71 | 33.842× | 1.1178 / 1.0583 | 3.550× | 0 |
| RandomForestClassifier | metal / metal | 162.14 / 152.23 | 7.724× | 3.6822 / 2.9574 | 3.435× | 0 |
| RandomForestRegressor | metal / metal | 325.82 / 322.33 | 12.143× | 1.5683 / 1.0817 | 12.164× | 0 |
| PCA | cpu / cpu | 0.30129 / 0.91167 | 0.744× | 0.057042 / 0.20187 | 0.847× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.54983 / 0.66317 | 5.911× | 0.085292 / 0.27737 | 0.962× | 0 |
| DBSCAN | metal / — | 20.662 / 16.99 | 4.222× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 74.915 / 83.503 | 1.417× | — | — | 0 |
| KMeans | cpu / cpu | 0.91217 / 2.427 | 1.746× | 0.12892 / 0.51692 | 0.723× | 0 |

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
