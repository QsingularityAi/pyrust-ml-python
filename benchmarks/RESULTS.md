# Tabular benchmark

platform macOS-27.4-arm64-arm-64bit-Mach-O · cpu Apple M4 Pro · python 3.13.12 · numpy 2.5.5 · sklearn 1.10.0 · pyrust 0.2.2

Forced Metal was faster than scikit-learn in 30/36 fits and 18/32 predictions or transforms in this run.

Times are milliseconds, with PyRust ML auto first and scikit-learn second. Speedup divides scikit-learn time by PyRust ML time. Scores use the same order. Higher scores are better except for maximum absolute error, where zero is best.

One synthetic workload per size cannot predict performance on your table. Targets are noise-free linear functions or their signs. Clusters are well separated. The libraries use different solvers, tree splits, precision and parallelism. PyRust ML uses histogram splits, which can change validation scores. Small timing differences can reverse between runs.

| Mode | Faster fits vs sklearn | Faster inference vs sklearn | Largest output difference vs CPU |
|---|---:|---:|---:|
| Auto | 36/36 | 32/32 | 0 |
| CPU | 36/36 | 32/32 | 0 |
| Metal | 30/36 | 18/32 | 9.537e-07 |

Auto used Metal for 11 of the 68 operations. See the backend tables below for each selection.

## Small

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 1024 / 512 | 8 | 0.043416 / 0.27471 | 6.327× | 0.003209 / 0.03825 | 11.920× | R2 | 1 / 1 |
| LogisticRegression | 1024 / 512 | 8 | 0.42658 / 0.90217 | 2.115× | 0.004875 / 0.06275 | 12.872× | accuracy | 0.9882812 / 0.9882812 |
| LinearSVC | 1024 / 512 | 8 | 0.30042 / 0.46208 | 1.538× | 0.005291 / 0.062625 | 11.836× | accuracy | 0.9921875 / 0.9921875 |
| GaussianNB | 1024 / 512 | 8 | 0.025834 / 0.30008 | 11.616× | 0.005125 / 0.067834 | 13.236× | accuracy | 0.9140625 / 0.9140625 |
| KNeighborsClassifier | 1024 / 512 | 8 | 0.00725 / 0.3145 | 43.379× | 0.38296 / 1.0823 | 2.826× | accuracy | 0.8164062 / 0.8164062 |
| KNeighborsRegressor | 1024 / 512 | 8 | 0.005917 / 0.22854 | 38.624× | 0.33933 / 0.85013 | 2.505× | R2 | 0.7480872 / 0.7480872 |
| NearestCentroid | 1024 / 512 | 8 | 0.016584 / 0.37221 | 22.444× | 0.007416 / 0.34083 | 45.959× | accuracy | 0.9023438 / 0.9023438 |
| DecisionTreeClassifier | 1024 / 512 | 8 | 0.61971 / 2.0741 | 3.347× | 0.021708 / 0.072458 | 3.338× | accuracy | 0.9238281 / 0.9199219 |
| DecisionTreeRegressor | 1024 / 512 | 8 | 1.5149 / 2.1811 | 1.440× | 0.019917 / 0.068458 | 3.437× | R2 | 0.9391262 / 0.9377215 |
| GradientBoostingClassifier | 1024 / 512 | 8 | 2.5659 / 22.294 | 8.689× | 0.070583 / 0.21779 | 3.086× | accuracy | 0.921875 / 0.9199219 |
| GradientBoostingRegressor | 1024 / 512 | 8 | 2.2553 / 19.552 | 8.669× | 0.060333 / 0.18604 | 3.084× | R2 | 0.9041527 / 0.9073031 |
| RandomForestClassifier | 1024 / 512 | 8 | 7.6532 / 9.6197 | 1.257× | 0.39583 / 0.59146 | 1.494× | accuracy | 0.9335938 / 0.9394531 |
| RandomForestRegressor | 1024 / 512 | 8 | 18.831 / 20.288 | 1.077× | 0.19221 / 0.75971 | 3.953× | R2 | 0.972953 / 0.9754806 |
| PCA | 1024 / 512 | 8 | 0.032583 / 0.14483 | 4.445× | 0.004875 / 0.047208 | 9.684× | max abs error vs reference | 1.430511e-06 / 0 |
| StandardScaler | 1024 / 512 | 8 | 0.012292 / 0.1925 | 15.661× | 0.003583 / 0.049833 | 13.908× | max abs error vs reference | 2.384186e-07 / 0 |
| DBSCAN | 512 / 0 | 6 | 0.15488 / 0.86117 | 5.560× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 512 / 0 | 6 | 0.34263 / 0.84133 | 2.456× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 1024 / 512 | 8 | 0.061084 / 0.58242 | 9.535× | 0.010708 / 0.18642 | 17.409× | adjusted Rand index | 1 / 1 |

## Large

Auto was faster in 18/18 fits and 16/16 inference calls.

| Model | Train / test rows | Features | Fit ms | Speedup | Inference ms | Speedup | Metric | Scores |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| LinearRegression | 65536 / 16384 | 16 | 0.60537 / 8.3299 | 13.760× | 0.041333 / 0.11117 | 2.690× | R2 | 1 / 1 |
| LogisticRegression | 65536 / 16384 | 16 | 11.466 / 18.219 | 1.589× | 0.091084 / 0.17554 | 1.927× | accuracy | 0.9987793 / 0.9988403 |
| LinearSVC | 65536 / 16384 | 16 | 5.2326 / 29.132 | 5.567× | 0.06825 / 0.39646 | 5.809× | accuracy | 0.9989014 / 0.9989014 |
| GaussianNB | 65536 / 16384 | 16 | 0.75904 / 4.1804 | 5.507× | 0.22271 / 0.89021 | 3.997× | accuracy | 0.9330444 / 0.9330444 |
| KNeighborsClassifier | 16384 / 2048 | 16 | 0.073 / 0.49092 | 6.725× | 6.7987 / 11.604 | 1.707× | accuracy | 0.8432617 / 0.8432617 |
| KNeighborsRegressor | 16384 / 2048 | 16 | 0.093125 / 0.15821 | 1.699× | 7.6621 / 10.645 | 1.389× | R2 | 0.7608911 / 0.7608911 |
| NearestCentroid | 65536 / 16384 | 16 | 0.35637 / 6.684 | 18.756× | 0.11433 / 0.78096 | 6.831× | accuracy | 0.9919434 / 0.9919434 |
| DecisionTreeClassifier | 65536 / 16384 | 16 | 20.466 / 429.36 | 20.979× | 0.28987 / 0.80083 | 2.763× | accuracy | 0.9711914 / 0.9688721 |
| DecisionTreeRegressor | 65536 / 16384 | 16 | 21.631 / 397.9 | 18.395× | 0.16479 / 0.99071 | 6.012× | R2 | 0.9673468 / 0.9667228 |
| GradientBoostingClassifier | 65536 / 16384 | 16 | 113.36 / 3691.8 | 32.568× | 0.99662 / 3.9421 | 3.955× | accuracy | 0.9321289 / 0.9319458 |
| GradientBoostingRegressor | 65536 / 16384 | 16 | 107.75 / 3701.6 | 34.355× | 1.1062 / 3.634 | 3.285× | R2 | 0.9072677 / 0.9073964 |
| RandomForestClassifier | 65536 / 16384 | 16 | 146.09 / 1130.9 | 7.741× | 1.3773 / 9.7644 | 7.090× | accuracy | 0.9567261 / 0.9573364 |
| RandomForestRegressor | 65536 / 16384 | 16 | 307.85 / 3814.6 | 12.391× | 1.0272 / 13.359 | 13.005× | R2 | 0.9841271 / 0.9843334 |
| PCA | 65536 / 16384 | 16 | 0.34275 / 0.70237 | 2.049× | 0.052208 / 0.15592 | 2.986× | max abs error vs reference | 2.861023e-06 / 0 |
| StandardScaler | 65536 / 16384 | 16 | 0.4975 / 3.6037 | 7.244× | 0.083667 / 0.20529 | 2.454× | max abs error vs reference | 4.768372e-07 / 0 |
| DBSCAN | 8192 / 0 | 6 | 13.705 / 70.533 | 5.147× | — | — | adjusted Rand index | 1 / 1 |
| AgglomerativeClustering | 8192 / 0 | 6 | 73.062 / 115.94 | 1.587× | — | — | adjusted Rand index | 1 / 1 |
| KMeans | 65536 / 16384 | 16 | 0.99604 / 4.1407 | 4.157× | 0.13383 / 0.39892 | 2.981× | adjusted Rand index | 1 / 1 |

## Small backend comparison

Metal was faster than scikit-learn in 14/18 fits and 6/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.055334 / 0.19683 | 1.396× | 0.003 / 0.1385 | 0.276× | 2.753e-14 |
| LogisticRegression | cpu / cpu | 0.40171 / 0.59933 | 1.505× | 0.005083 / 0.14838 | 0.423× | 0 |
| LinearSVC | cpu / cpu | 0.27525 / 0.45167 | 1.023× | 0.005 / 0.14904 | 0.420× | 0 |
| GaussianNB | cpu / cpu | 0.024625 / 0.18887 | 1.589× | 0.005042 / 0.22612 | 0.300× | 0 |
| KNeighborsClassifier | cpu / cpu | 0.0085 / 0.43333 | 0.726× | 0.40858 / 0.79917 | 1.354× | 0 |
| KNeighborsRegressor | cpu / cpu | 0.00675 / 0.14025 | 1.630× | 0.30212 / 0.70883 | 1.199× | 0 |
| NearestCentroid | cpu / cpu | 0.015334 / 0.46308 | 0.804× | 0.007083 / 0.14383 | 2.370× | 0 |
| DecisionTreeClassifier | cpu / cpu | 0.61254 / 1.0146 | 2.044× | 0.020959 / 0.15067 | 0.481× | 0 |
| DecisionTreeRegressor | cpu / cpu | 1.5207 / 1.9171 | 1.138× | 0.019584 / 0.15321 | 0.447× | 0 |
| GradientBoostingClassifier | cpu / cpu | 2.7281 / 3.0251 | 7.370× | 0.072625 / 0.47463 | 0.459× | 0 |
| GradientBoostingRegressor | cpu / cpu | 2.3469 / 2.7868 | 7.016× | 0.066666 / 0.46987 | 0.396× | 0 |
| RandomForestClassifier | cpu / cpu | 7.7444 / 7.7943 | 1.234× | 0.40575 / 0.51692 | 1.144× | 0 |
| RandomForestRegressor | cpu / cpu | 19.457 / 19.745 | 1.028× | 0.20821 / 0.61487 | 1.236× | 0 |
| PCA | cpu / cpu | 0.031084 / 0.18646 | 0.777× | 0.004875 / 0.14817 | 0.319× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.013917 / 0.15879 | 1.212× | 0.004291 / 0.11954 | 0.417× | 0 |
| DBSCAN | cpu / — | 0.15921 / 0.51296 | 1.679× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 0.34758 / 0.71808 | 1.172× | — | — | 0 |
| KMeans | cpu / cpu | 0.081583 / 0.65771 | 0.886× | 0.012292 / 0.10954 | 1.702× | 0 |

## Large backend comparison

Metal was faster than scikit-learn in 16/18 fits and 12/16 inference calls.

Each time pair lists CPU then Metal in milliseconds. Speedup is scikit-learn time divided by forced Metal time. Values below 1 indicate a slower Metal call. The final column compares forced Metal with CPU on the same output elements.

| Model | Auto fit / inference | Fit ms | Metal speedup | Inference ms | Metal speedup | Max absolute difference |
|---|---|---:|---:|---:|---:|---:|
| LinearRegression | cpu / cpu | 0.62787 / 1.2184 | 6.837× | 0.038625 / 0.46171 | 0.241× | 6.395e-14 |
| LogisticRegression | cpu / cpu | 14.066 / 14.94 | 1.219× | 0.057083 / 0.22396 | 0.784× | 0 |
| LinearSVC | cpu / cpu | 5.5418 / 8.7327 | 3.336× | 0.094916 / 0.24058 | 1.648× | 0 |
| GaussianNB | cpu / cpu | 0.82812 / 1.0537 | 3.967× | 0.17979 / 0.24621 | 3.616× | 0 |
| KNeighborsClassifier | cpu / metal | 0.0955 / 0.62175 | 0.790× | 7.1455 / 6.2713 | 1.850× | 0 |
| KNeighborsRegressor | cpu / metal | 0.0405 / 0.6305 | 0.251× | 6.3438 / 7.2009 | 1.478× | 0 |
| NearestCentroid | cpu / cpu | 0.29487 / 1.0685 | 6.256× | 0.12079 / 0.52404 | 1.490× | 0 |
| DecisionTreeClassifier | metal / cpu | 32.398 / 21.429 | 20.037× | 0.26583 / 0.68512 | 1.169× | 0 |
| DecisionTreeRegressor | metal / cpu | 31.011 / 21.826 | 18.231× | 0.16712 / 0.60571 | 1.636× | 0 |
| GradientBoostingClassifier | metal / cpu | 129.53 / 114.92 | 32.126× | 1.0337 / 1.2415 | 3.175× | 0 |
| GradientBoostingRegressor | metal / cpu | 119.38 / 107.66 | 34.381× | 1.0398 / 1.0987 | 3.307× | 0 |
| RandomForestClassifier | metal / metal | 153.6 / 147.28 | 7.679× | 3.851 / 1.4448 | 6.758× | 0 |
| RandomForestRegressor | metal / metal | 318.36 / 310.23 | 12.296× | 1.9486 / 1.1647 | 11.470× | 0 |
| PCA | cpu / cpu | 0.29912 / 0.59067 | 1.189× | 0.058875 / 0.16579 | 0.940× | 9.537e-07 |
| StandardScaler | cpu / cpu | 0.48942 / 0.65463 | 5.505× | 0.10204 / 0.21363 | 0.961× | 0 |
| DBSCAN | metal / — | 20.373 / 18.502 | 3.812× | — | — | 0 |
| AgglomerativeClustering | cpu / — | 72.61 / 84.158 | 1.378× | — | — | 0 |
| KMeans | cpu / cpu | 1.0247 / 2.3286 | 1.778× | 0.14071 / 0.19996 | 1.995× | 0 |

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
