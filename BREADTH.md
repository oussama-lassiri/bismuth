# How well does the speed carry over?

All comparisons use one Intel Core i9-14900KF with OpenBLAS 0.3.34. The [main comparison](DOMINANCE.md) covers a fixed set of sizes. Here we changed the sizes, the way matrices are stored and, for the last multiplication tests, which library ran first.

**On inputs set aside until the code was fixed, Bismuth won 44 of 64 multiplications in both timing orders and 54 of 78 other calculations.** The two groups have different timing protocols. A win counts one choice of operation, size, precision and core budget. The counts give each case equal weight. Actual applications can spend most of their time on just one of these operations.

## Previously unseen inputs

The test plan was fixed before these measurements. The case generator used a hash of the Rust library in [d168407](https://github.com/oussama-lassiri/bismuth/tree/d168407b9f62e3b6ab08caab2675d713f428e2c5). We kept every case. The multiplications cover 16 sets of dimensions, two precisions and one or 24 cores. The other calculations use orders 373, 1032, 1838 on one and 24 cores.

| Matrix multiplications | Bismuth faster both ways | OpenBLAS faster both ways | Winner switched | Any tie |
|---|---:|---:|---:|---:|
| All | 44/64 | 16/64 | 4 | 0 |
| 1 core | 23/32 | 9/32 | 0 | 0 |
| 24 cores | 21/32 | 7/32 | 4 | 0 |
| Rows stored together | 23/32 | 8/32 | 1 | 0 |
| Columns stored together | 21/32 | 8/32 | 3 | 0 |
| Square | 14/16 | 1/16 | 1 | 0 |
| Rectangular | 30/48 | 15/48 | 3 | 0 |

Across all 64 cases, Bismuth led **44/64** when OpenBLAS ran first and **48/64** when Bismuth ran first. Median speed ratios were 1.086× and 1.111×, respectively. The splits above describe the same 64 results from different angles.

For the other operations we kept the standard timing order. Each library’s reported time is the median of three runs. Above 1× favors Bismuth. “All three” counts wins repeated in every run. “Flagged” counts cases in which either library used fewer cores than expected in at least one run. They remain in the totals.

| Other calculations | Bismuth wins | All three | Ties | Median ratio | Geometric mean | Flagged |
|---|---:|---:|---:|---:|---:|---:|
| All | 54/78 | 54/78 | 0 | 1.067× | 1.060× | 24 |
| 1 core | 29/39 | 29/39 | 0 | 1.065× | 1.051× | 0 |
| 24 cores | 25/39 | 25/39 | 0 | 1.095× | 1.069× | 24 |
| Complex multiplication | 11/12 | 11/12 | 0 | 1.273× | 1.302× | 0 |
| Triangular solve | 8/12 | 8/12 | 0 | 1.062× | 1.011× | 3 |
| Symmetric product | 12/12 | 12/12 | 0 | 1.331× | 1.349× | 2 |
| Real LU factorization | 4/6 | 4/6 | 0 | 1.039× | 0.908× | 3 |
| Cholesky factorization | 2/6 | 2/6 | 0 | 0.958× | 0.845× | 3 |
| Cholesky inverse | 4/6 | 4/6 | 0 | 1.064× | 0.898× | 3 |
| Complex LU factorization | 2/6 | 2/6 | 0 | 0.939× | 0.926× | 2 |
| Complex inverse | 2/6 | 2/6 | 0 | 0.910× | 0.843× | 2 |
| Real solve | 4/6 | 4/6 | 0 | 1.039× | 0.935× | 3 |
| Real inverse | 5/6 | 5/6 | 0 | 1.191× | 1.347× | 3 |

## What changed on the first extra sizes?

The first set of extra tests ran on [8cc2264](https://github.com/oussama-lassiri/bismuth/tree/8cc2264153c4c40dac3a6e194959a0e95cdb17ff). Those results helped guide development. We repeated exactly those cases on [d168407](https://github.com/oussama-lassiri/bismuth/tree/d168407b9f62e3b6ab08caab2675d713f428e2c5). They show progress on known inputs. The earlier and later runs occurred at different times, so every ratio below uses the OpenBLAS result from its own run.

| Set | Bismuth wins | All three | Ties | Median ratio | Geometric mean | Flagged |
|---|---:|---:|---:|---:|---:|---:|
| Multiplication before | 29/54 | 27/54 | 0 | 1.020× | 0.876× | — |
| Multiplication after | 30/54 | 29/54 | 0 | 1.011× | 1.081× | — |
| Other calculations before | 51/78 | 50/78 | 0 | 1.070× | 1.017× | 26 |
| Other calculations after | 54/78 | 50/78 | 0 | 1.095× | 1.067× | 24 |

The 54 multiplication comparisons used five square and four rectangular shapes, two precisions and one, eight or 24 cores. The 78 other comparisons used orders 383, 1000, 1536. Their operations and core budgets match those above. A dash means that the multiplication benchmark does not record CPU use per case.

## Checks and interpretation

- For multiplication the ratio is Bismuth throughput divided by OpenBLAS throughput. For other calculations it is OpenBLAS time divided by Bismuth time. Each ratio uses the two separate medians. A displayed tie counts for neither library. Ratios in the tables are rounded after counting.
- Different numerical checks apply to different operations. We compared multiplication outputs separately against OpenBLAS, including padded storage. The first run had 324 output checks, worst error 1.86% of the limit. The retest had 324 output checks, worst error 1.86% of the limit. The unseen inputs had 128 output checks, worst error 1.33% of the limit. The timed operation checks and their error limits are the same as in the main report.
- The original test and its retest used the standard order. In that protocol the second library starts its warmup on the first library’s output buffer. For the fresh products, each library starts its warmup with the same initial values. We alternate which goes first over six runs. We report the three runs in each order separately. The reset is outside the timer.
- For the fresh output checks, the largest errors were 1.33% of the allowed error in single precision and 0.218% in double precision. We required finite outputs from both libraries.
- The full set of 110 standard operations includes jobs and methods absent from this test. The additional tests omit mixed precision, adaptive solvers, batches, competing callers and special pivot searches. A higher or lower count here can reflect both the sizes and the mix of operations.
- These results describe one CPU and library build. They do not predict performance on another processor, sparse matrices or a workload with different proportions of each calculation.
- The case seed was `a952975974930fd6409d8427dc3db3907020df852a75b1e3a684b67e6273d813`. The following tables list every extra result, including ties and losses. The input order in multiplication is rows × columns × length of each dot product. The two letters specify whether the left and right inputs were used as stored (N) or transposed (T).

<details>
<summary>All 64 new multiplication comparisons, both timer orders</summary>

For each timer order, the two rates are OpenBLAS and Bismuth in GFLOP/s. The scale pair multiplies the product and the previous output, respectively.

| Size | Storage | Inputs | Scale | Cores | Type | OpenBLAS first, rates | Ratio | Bismuth first, rates | Ratio |
|---|---|---|---|---:|---|---:|---:|---:|---:|
| 381×381×381 | Column | NN | 1, 0 | 1 | f64 | 68.56 / 80.44 | 1.173× | 68.65 / 80.58 | 1.174× |
| 381×381×381 | Column | NN | 1, 0 | 1 | f32 | 145.33 / 166.39 | 1.145× | 145.37 / 166.45 | 1.145× |
| 359×95×188 | Column | NT | -1.25, 0.5 | 1 | f64 | 63.31 / 68.62 | 1.084× | 63.41 / 68.68 | 1.083× |
| 359×95×188 | Column | NT | -1.25, 0.5 | 1 | f32 | 125.80 / 129.00 | 1.025× | 125.79 / 129.05 | 1.026× |
| 53×176×202 | Column | TN | -1.25, 0.5 | 1 | f64 | 60.67 / 60.37 | 0.995× | 60.65 / 60.38 | 0.996× |
| 53×176×202 | Column | TN | -1.25, 0.5 | 1 | f32 | 111.22 / 98.26 | 0.883× | 111.23 / 98.21 | 0.883× |
| 194×213×76 | Column | TT | 1, 0 | 1 | f64 | 67.10 / 66.55 | 0.992× | 67.02 / 66.49 | 0.992× |
| 194×213×76 | Column | TT | 1, 0 | 1 | f32 | 133.45 / 123.44 | 0.925× | 133.46 / 123.46 | 0.925× |
| 104×298×249 | Row | NN | 1, 0 | 1 | f64 | 70.06 / 77.73 | 1.109× | 70.11 / 77.60 | 1.107× |
| 104×298×249 | Row | NN | 1, 0 | 1 | f32 | 140.41 / 151.35 | 1.078× | 140.41 / 151.34 | 1.078× |
| 273×221×21 | Row | NT | -1.25, 0.5 | 1 | f64 | 59.35 / 54.49 | 0.918× | 59.36 / 54.71 | 0.922× |
| 273×221×21 | Row | NT | -1.25, 0.5 | 1 | f32 | 115.21 / 94.14 | 0.817× | 115.27 / 94.03 | 0.816× |
| 183×183×183 | Row | TN | -1.25, 0.5 | 1 | f64 | 66.00 / 68.28 | 1.035× | 65.93 / 68.32 | 1.036× |
| 183×183×183 | Row | TN | -1.25, 0.5 | 1 | f32 | 131.41 / 125.84 | 0.958× | 131.40 / 125.92 | 0.958× |
| 393×137×339 | Row | TT | 1, 0 | 1 | f64 | 69.90 / 75.88 | 1.086× | 69.87 / 75.94 | 1.087× |
| 393×137×339 | Row | TT | 1, 0 | 1 | f32 | 159.08 / 149.58 | 0.940× | 159.11 / 149.56 | 0.940× |
| 381×381×381 | Column | NN | 1, 0 | 24 | f64 | 439.06 / 522.70 | 1.190× | 451.07 / 524.39 | 1.163× |
| 381×381×381 | Column | NN | 1, 0 | 24 | f32 | 872.79 / 1054.47 | 1.208× | 878.68 / 1065.38 | 1.212× |
| 359×95×188 | Column | NT | -1.25, 0.5 | 24 | f64 | 177.63 / 209.29 | 1.178× | 175.94 / 209.22 | 1.189× |
| 359×95×188 | Column | NT | -1.25, 0.5 | 24 | f32 | 384.60 / 344.33 | 0.895× | 387.84 / 349.27 | 0.901× |
| 53×176×202 | Column | TN | -1.25, 0.5 | 24 | f64 | 255.14 / 64.04 | 0.251× | 261.02 / 64.03 | 0.245× |
| 53×176×202 | Column | TN | -1.25, 0.5 | 24 | f32 | 352.92 / 103.98 | 0.295× | 362.40 / 103.49 | 0.286× |
| 194×213×76 | Column | TT | 1, 0 | 24 | f64 | 221.28 / 194.65 | 0.880× | 192.21 / 192.41 | 1.001× |
| 194×213×76 | Column | TT | 1, 0 | 24 | f32 | 323.88 / 266.05 | 0.821× | 247.79 / 267.78 | 1.081× |
| 104×298×249 | Row | NN | 1, 0 | 24 | f64 | 209.10 / 217.37 | 1.040× | 191.39 / 212.65 | 1.111× |
| 104×298×249 | Row | NN | 1, 0 | 24 | f32 | 357.38 / 388.54 | 1.087× | 311.14 / 388.22 | 1.248× |
| 273×221×21 | Row | NT | -1.25, 0.5 | 24 | f64 | 87.96 / 128.56 | 1.462× | 87.87 / 125.30 | 1.426× |
| 273×221×21 | Row | NT | -1.25, 0.5 | 24 | f32 | 205.57 / 198.18 | 0.964× | 204.10 / 200.08 | 0.980× |
| 183×183×183 | Row | TN | -1.25, 0.5 | 24 | f64 | 225.65 / 244.60 | 1.084× | 195.76 / 244.66 | 1.250× |
| 183×183×183 | Row | TN | -1.25, 0.5 | 24 | f32 | 322.10 / 299.10 | 0.929× | 298.05 / 349.52 | 1.173× |
| 393×137×339 | Row | TT | 1, 0 | 24 | f64 | 279.80 / 215.84 | 0.771× | 339.92 / 206.61 | 0.608× |
| 393×137×339 | Row | TT | 1, 0 | 24 | f32 | 613.88 / 391.94 | 0.638× | 623.04 / 394.37 | 0.633× |
| 826×275×805 | Column | NN | -1.25, 0.5 | 1 | f64 | 70.05 / 71.99 | 1.028× | 70.08 / 71.88 | 1.026× |
| 826×275×805 | Column | NN | -1.25, 0.5 | 1 | f32 | 138.99 / 160.02 | 1.151× | 138.93 / 159.95 | 1.151× |
| 318×1135×1121 | Column | NT | 1, 0 | 1 | f64 | 71.92 / 81.30 | 1.130× | 71.92 / 81.26 | 1.130× |
| 318×1135×1121 | Column | NT | 1, 0 | 1 | f32 | 158.49 / 159.04 | 1.003× | 158.47 / 158.97 | 1.003× |
| 843×712×31 | Column | TN | 1, 0 | 1 | f64 | 48.12 / 64.12 | 1.333× | 48.10 / 64.14 | 1.333× |
| 843×712×31 | Column | TN | 1, 0 | 1 | f32 | 98.29 / 124.62 | 1.268× | 98.35 / 124.40 | 1.265× |
| 963×963×963 | Column | TT | -1.25, 0.5 | 1 | f64 | 73.61 / 80.55 | 1.094× | 73.54 / 80.55 | 1.095× |
| 963×963×963 | Column | TT | -1.25, 0.5 | 1 | f32 | 159.05 / 167.01 | 1.050× | 159.05 / 167.01 | 1.050× |
| 804×519×30 | Row | NN | -1.25, 0.5 | 1 | f64 | 47.64 / 55.78 | 1.171× | 47.47 / 55.71 | 1.174× |
| 804×519×30 | Row | NN | -1.25, 0.5 | 1 | f32 | 130.16 / 121.27 | 0.932× | 129.96 / 121.34 | 0.934× |
| 1497×1497×1497 | Row | NT | 1, 0 | 1 | f64 | 75.15 / 86.37 | 1.149× | 75.15 / 86.33 | 1.149× |
| 1497×1497×1497 | Row | NT | 1, 0 | 1 | f32 | 162.99 / 173.32 | 1.063× | 162.92 / 173.23 | 1.063× |
| 1209×400×1069 | Row | TN | 1, 0 | 1 | f64 | 73.45 / 83.26 | 1.134× | 73.48 / 83.19 | 1.132× |
| 1209×400×1069 | Row | TN | 1, 0 | 1 | f32 | 162.52 / 164.55 | 1.012× | 162.82 / 164.49 | 1.010× |
| 513×1398×1435 | Row | TT | -1.25, 0.5 | 1 | f64 | 73.79 / 84.33 | 1.143× | 73.72 / 84.30 | 1.144× |
| 513×1398×1435 | Row | TT | -1.25, 0.5 | 1 | f32 | 150.66 / 167.37 | 1.111× | 150.67 / 167.29 | 1.110× |
| 826×275×805 | Column | NN | -1.25, 0.5 | 24 | f64 | 337.90 / 615.27 | 1.821× | 334.88 / 622.66 | 1.859× |
| 826×275×805 | Column | NN | -1.25, 0.5 | 24 | f32 | 556.62 / 1109.18 | 1.993× | 864.53 / 1127.38 | 1.304× |
| 318×1135×1121 | Column | NT | 1, 0 | 24 | f64 | 483.05 / 709.37 | 1.469× | 389.94 / 699.35 | 1.793× |
| 318×1135×1121 | Column | NT | 1, 0 | 24 | f32 | 921.40 / 1377.71 | 1.495× | 918.85 / 1338.61 | 1.457× |
| 843×712×31 | Column | TN | 1, 0 | 24 | f64 | 224.08 / 222.54 | 0.993× | 220.15 / 222.89 | 1.012× |
| 843×712×31 | Column | TN | 1, 0 | 24 | f32 | 424.64 / 369.17 | 0.869× | 407.55 / 357.99 | 0.878× |
| 963×963×963 | Column | TT | -1.25, 0.5 | 24 | f64 | 526.27 / 784.80 | 1.491× | 512.82 / 787.51 | 1.536× |
| 963×963×963 | Column | TT | -1.25, 0.5 | 24 | f32 | 831.00 / 1176.74 | 1.416× | 1009.65 / 1164.51 | 1.153× |
| 804×519×30 | Row | NN | -1.25, 0.5 | 24 | f64 | 192.04 / 248.64 | 1.295× | 191.71 / 245.32 | 1.280× |
| 804×519×30 | Row | NN | -1.25, 0.5 | 24 | f32 | 467.51 / 583.29 | 1.248× | 461.63 / 573.48 | 1.242× |
| 1497×1497×1497 | Row | NT | 1, 0 | 24 | f64 | 545.88 / 844.66 | 1.547× | 544.48 / 841.29 | 1.545× |
| 1497×1497×1497 | Row | NT | 1, 0 | 24 | f32 | 1073.31 / 1728.60 | 1.611× | 1077.89 / 1730.83 | 1.606× |
| 1209×400×1069 | Row | TN | 1, 0 | 24 | f64 | 387.30 / 567.17 | 1.464× | 393.42 / 745.76 | 1.896× |
| 1209×400×1069 | Row | TN | 1, 0 | 24 | f32 | 983.26 / 1527.60 | 1.554× | 973.82 / 1500.20 | 1.541× |
| 513×1398×1435 | Row | TT | -1.25, 0.5 | 24 | f64 | 485.92 / 783.09 | 1.612× | 485.21 / 782.02 | 1.612× |
| 513×1398×1435 | Row | TT | -1.25, 0.5 | 24 | f32 | 1005.05 / 1513.57 | 1.506× | 1002.54 / 1512.60 | 1.509× |

</details>

<details>
<summary>All 78 new operation comparisons</summary>

Times are in milliseconds. Errors are the largest reported by Bismuth over the three runs.

| Operation | Size | Type | Cores | OpenBLAS | Bismuth | Ratio | Error | Flagged |
|---|---|---|---:|---:|---:|---:|---:|---|
| Complex multiplication | 373×373 | f64 | 1 | 4.853 | 4.156 | 1.168× | 3.1e-15 |  |
| Complex multiplication | 373×373 | f32 | 1 | 2.404 | 2.256 | 1.066× | 1.4e-06 |  |
| Complex multiplication | 1032×1032 | f64 | 1 | 103.959 | 81.345 | 1.278× | 1.6e-15 |  |
| Complex multiplication | 1032×1032 | f32 | 1 | 49.942 | 41.315 | 1.209× | 1e-06 |  |
| Complex multiplication | 1838×1838 | f64 | 1 | 620.389 | 446.178 | 1.390× | 1.8e-15 |  |
| Complex multiplication | 1838×1838 | f32 | 1 | 282.942 | 223.065 | 1.268× | 1.1e-06 |  |
| Triangular solve | 373×373 | f64 | 1 | 0.961 | 0.848 | 1.133× | 6.4e-16 |  |
| Triangular solve | 373×373 | f32 | 1 | 0.403 | 0.486 | 0.829× | 2.3e-07 |  |
| Triangular solve | 1032×1032 | f64 | 1 | 16.178 | 15.006 | 1.078× | 4.3e-16 |  |
| Triangular solve | 1032×1032 | f32 | 1 | 7.343 | 7.856 | 0.935× | 2.3e-07 |  |
| Triangular solve | 1838×1838 | f64 | 1 | 87.872 | 83.266 | 1.055× | 8.7e-16 |  |
| Triangular solve | 1838×1838 | f32 | 1 | 39.276 | 41.828 | 0.939× | 3.5e-07 |  |
| Symmetric product | 373×373 | f64 | 1 | 0.832 | 0.677 | 1.229× | 1.5e-15 |  |
| Symmetric product | 373×373 | f32 | 1 | 0.423 | 0.363 | 1.165× | 7.6e-07 |  |
| Symmetric product | 1032×1032 | f64 | 1 | 15.743 | 13.160 | 1.196× | 1.2e-15 |  |
| Symmetric product | 1032×1032 | f32 | 1 | 7.282 | 6.867 | 1.060× | 4.9e-07 |  |
| Symmetric product | 1838×1838 | f64 | 1 | 85.746 | 73.568 | 1.166× | 8.7e-16 |  |
| Symmetric product | 1838×1838 | f32 | 1 | 39.706 | 36.643 | 1.084× | 6.6e-07 |  |
| Real LU factorization | 373 | f64 | 1 | 0.745 | 0.797 | 0.935× | 4.66e-16 |  |
| Real LU factorization | 1032 | f64 | 1 | 11.957 | 11.293 | 1.059× | 4.68e-16 |  |
| Real LU factorization | 1838 | f64 | 1 | 61.423 | 59.313 | 1.036× | 6.22e-16 |  |
| Cholesky factorization | 373 | f64 | 1 | 0.338 | 0.503 | 0.672× | 3.22e-16 |  |
| Cholesky inverse | 373 | f64 | 1 | 0.995 | 1.012 | 0.983× | 1.24e-15 |  |
| Cholesky factorization | 1032 | f64 | 1 | 5.616 | 5.598 | 1.003× | 3.96e-16 |  |
| Cholesky inverse | 1032 | f64 | 1 | 13.386 | 12.572 | 1.065× | 1.42e-15 |  |
| Cholesky factorization | 1838 | f64 | 1 | 30.166 | 31.773 | 0.949× | 4.78e-16 |  |
| Cholesky inverse | 1838 | f64 | 1 | 65.341 | 60.384 | 1.082× | 1.52e-15 |  |
| Complex LU factorization | 373 | c64 | 1 | 2.421 | 3.009 | 0.805× | 1.11e-14 |  |
| Complex inverse | 373 | c64 | 1 | 4.983 | 6.840 | 0.729× | 2.07e-15 |  |
| Complex LU factorization | 1032 | c64 | 1 | 40.020 | 38.717 | 1.034× | 3.34e-14 |  |
| Complex inverse | 1032 | c64 | 1 | 88.153 | 83.708 | 1.053× | 4.26e-15 |  |
| Complex LU factorization | 1838 | c64 | 1 | 226.350 | 208.893 | 1.084× | 6.62e-14 |  |
| Complex inverse | 1838 | c64 | 1 | 474.233 | 423.492 | 1.120× | 2.75e-15 |  |
| Real solve | 373 | f64 | 1 | 0.761 | 0.824 | 0.924× | 2.58e-16 |  |
| Real inverse | 373 | f64 | 1 | 1.698 | 1.390 | 1.222× | 9.48e-16 |  |
| Real solve | 1032 | f64 | 1 | 12.075 | 11.404 | 1.059× | 3.1e-16 |  |
| Real inverse | 1032 | f64 | 1 | 25.673 | 22.136 | 1.160× | 8.77e-16 |  |
| Real solve | 1838 | f64 | 1 | 62.577 | 59.928 | 1.044× | 5.89e-16 |  |
| Real inverse | 1838 | f64 | 1 | 134.646 | 116.421 | 1.157× | 8.85e-16 |  |
| Complex multiplication | 373×373 | f64 | 24 | 0.773 | 0.699 | 1.106× | 3.1e-15 |  |
| Complex multiplication | 373×373 | f32 | 24 | 0.400 | 0.441 | 0.907× | 1.4e-06 |  |
| Complex multiplication | 1032×1032 | f64 | 24 | 14.964 | 10.212 | 1.465× | 1.6e-15 |  |
| Complex multiplication | 1032×1032 | f32 | 24 | 7.607 | 4.498 | 1.691× | 1.1e-06 |  |
| Complex multiplication | 1838×1838 | f64 | 24 | 85.196 | 51.526 | 1.653× | 1.8e-15 |  |
| Complex multiplication | 1838×1838 | f32 | 24 | 42.169 | 24.666 | 1.710× | 1.1e-06 |  |
| Triangular solve | 373×373 | f64 | 24 | 0.205 | 0.159 | 1.289× | 6.4e-16 |  |
| Triangular solve | 373×373 | f32 | 24 | 0.137 | 0.095 | 1.442× | 2.3e-07 |  |
| Triangular solve | 1032×1032 | f64 | 24 | 3.632 | 6.724 | 0.540× | 4.3e-16 | yes |
| Triangular solve | 1032×1032 | f32 | 24 | 1.469 | 1.418 | 1.036× | 2.3e-07 |  |
| Triangular solve | 1838×1838 | f64 | 24 | 13.886 | 12.646 | 1.098× | 8.7e-16 | yes |
| Triangular solve | 1838×1838 | f32 | 24 | 6.622 | 6.197 | 1.069× | 3.5e-07 | yes |
| Symmetric product | 373×373 | f64 | 24 | 0.172 | 0.116 | 1.483× | 1.5e-15 | yes |
| Symmetric product | 373×373 | f32 | 24 | 0.096 | 0.067 | 1.433× | 7.6e-07 | yes |
| Symmetric product | 1032×1032 | f64 | 24 | 2.438 | 1.441 | 1.692× | 1.2e-15 |  |
| Symmetric product | 1032×1032 | f32 | 24 | 1.238 | 0.746 | 1.660× | 4.9e-07 |  |
| Symmetric product | 1838×1838 | f64 | 24 | 12.331 | 7.626 | 1.617× | 8.7e-16 |  |
| Symmetric product | 1838×1838 | f32 | 24 | 6.018 | 3.674 | 1.638× | 6.6e-07 |  |
| Real LU factorization | 373 | f64 | 24 | 0.535 | 1.120 | 0.478× | 4.67e-16 | yes |
| Real LU factorization | 1032 | f64 | 24 | 3.758 | 3.604 | 1.043× | 4.67e-16 | yes |
| Real LU factorization | 1838 | f64 | 24 | 15.683 | 14.289 | 1.098× | 3.3e-16 | yes |
| Cholesky factorization | 373 | f64 | 24 | 0.287 | 0.534 | 0.537× | 3.22e-16 | yes |
| Cholesky inverse | 373 | f64 | 24 | 0.629 | 1.653 | 0.381× | 9.45e-16 | yes |
| Cholesky factorization | 1032 | f64 | 24 | 1.730 | 1.789 | 0.967× | 3.98e-16 | yes |
| Cholesky inverse | 1032 | f64 | 24 | 3.600 | 3.386 | 1.063× | 1.42e-15 | yes |
| Cholesky factorization | 1838 | f64 | 24 | 5.764 | 5.264 | 1.095× | 4.81e-16 | yes |
| Cholesky inverse | 1838 | f64 | 24 | 13.320 | 11.630 | 1.145× | 1.52e-15 | yes |
| Complex LU factorization | 373 | c64 | 24 | 1.812 | 2.038 | 0.889× | 1.2e-14 | yes |
| Complex inverse | 373 | c64 | 24 | 2.391 | 4.727 | 0.506× | 2.38e-15 | yes |
| Complex LU factorization | 1032 | c64 | 24 | 9.751 | 9.862 | 0.989× | 3.4e-14 |  |
| Complex inverse | 1032 | c64 | 24 | 17.922 | 21.105 | 0.849× | 4.03e-15 |  |
| Complex LU factorization | 1838 | c64 | 24 | 35.945 | 45.153 | 0.796× | 6.71e-14 | yes |
| Complex inverse | 1838 | c64 | 24 | 90.716 | 93.432 | 0.971× | 2.32e-15 | yes |
| Real solve | 373 | f64 | 24 | 0.599 | 1.139 | 0.526× | 2.58e-16 | yes |
| Real inverse | 373 | f64 | 24 | 1.014 | 1.337 | 0.758× | 9.48e-16 | yes |
| Real solve | 1032 | f64 | 24 | 3.850 | 3.195 | 1.205× | 3.13e-16 | yes |
| Real inverse | 1032 | f64 | 24 | 9.190 | 4.391 | 2.093× | 8.58e-16 | yes |
| Real solve | 1838 | f64 | 24 | 12.910 | 12.495 | 1.033× | 5.01e-16 | yes |
| Real inverse | 1838 | f64 | 24 | 38.718 | 16.824 | 2.301× | 1.05e-15 | yes |

</details>

<details>
<summary>All 132 earlier cases before and after the changes</summary>

Each pair is OpenBLAS / Bismuth in GFLOP/s for real matrix multiplication or milliseconds for the remaining operations.

| Operation | Size | Type | Cores | Before | Ratio | After | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| Matrix multiplication | 97×97×97 | f64 | 1 | 65.34 / 60.20 | 0.921× | 65.35 / 59.92 | 0.917× |
| Matrix multiplication | 97×97×97 | f32 | 1 | 146.68 / 103.15 | 0.703× | 146.68 / 101.60 | 0.693× |
| Matrix multiplication | 257×257×257 | f64 | 1 | 71.81 / 81.03 | 1.128× | 71.79 / 80.92 | 1.127× |
| Matrix multiplication | 257×257×257 | f32 | 1 | 164.33 / 137.44 | 0.836× | 164.26 / 155.75 | 0.948× |
| Matrix multiplication | 733×733×733 | f64 | 1 | 73.68 / 83.49 | 1.133× | 73.76 / 83.47 | 1.132× |
| Matrix multiplication | 733×733×733 | f32 | 1 | 168.05 / 167.03 | 0.994× | 168.07 / 166.62 | 0.991× |
| Matrix multiplication | 1000×1000×1000 | f64 | 1 | 75.50 / 85.35 | 1.130× | 75.54 / 85.38 | 1.130× |
| Matrix multiplication | 1000×1000×1000 | f32 | 1 | 173.07 / 170.07 | 0.983× | 173.23 / 170.04 | 0.982× |
| Matrix multiplication | 1536×1536×1536 | f64 | 1 | 76.28 / 86.70 | 1.137× | 76.14 / 86.54 | 1.137× |
| Matrix multiplication | 1536×1536×1536 | f32 | 1 | 175.25 / 174.49 | 0.996× | 175.29 / 174.48 | 0.995× |
| Matrix multiplication | 1987×251×509 | f64 | 1 | 71.37 / 73.21 | 1.026× | 71.45 / 71.59 | 1.002× |
| Matrix multiplication | 1987×251×509 | f32 | 1 | 144.95 / 161.24 | 1.112× | 145.68 / 160.80 | 1.104× |
| Matrix multiplication | 251×1987×509 | f64 | 1 | 69.97 / 71.36 | 1.020× | 70.07 / 70.43 | 1.005× |
| Matrix multiplication | 251×1987×509 | f32 | 1 | 157.04 / 160.10 | 1.019× | 156.98 / 159.59 | 1.017× |
| Matrix multiplication | 1976×1152×53 | f64 | 1 | 73.66 / 37.51 | 0.509× | 73.45 / 70.70 | 0.963× |
| Matrix multiplication | 1976×1152×53 | f32 | 1 | 165.11 / 140.51 | 0.851× | 165.40 / 140.14 | 0.847× |
| Matrix multiplication | 2048×8×777 | f64 | 1 | 30.05 / 47.16 | 1.569× | 30.18 / 47.22 | 1.565× |
| Matrix multiplication | 2048×8×777 | f32 | 1 | 58.48 / 94.41 | 1.614× | 59.04 / 94.27 | 1.597× |
| Matrix multiplication | 97×97×97 | f64 | 8 | 110.35 / 63.75 | 0.578× | 111.40 / 231.00 | 2.074× |
| Matrix multiplication | 97×97×97 | f32 | 8 | 232.67 / 108.96 | 0.468× | 231.75 / 354.61 | 1.530× |
| Matrix multiplication | 257×257×257 | f64 | 8 | 395.67 / 339.40 | 0.858× | 380.11 / 325.19 | 0.856× |
| Matrix multiplication | 257×257×257 | f32 | 8 | 548.31 / 523.25 | 0.954× | 865.53 / 565.63 | 0.654× |
| Matrix multiplication | 733×733×733 | f64 | 8 | 452.93 / 527.33 | 1.164× | 452.47 / 523.71 | 1.157× |
| Matrix multiplication | 733×733×733 | f32 | 8 | 1043.52 / 1050.09 | 1.006× | 1044.44 / 1020.31 | 0.977× |
| Matrix multiplication | 1000×1000×1000 | f64 | 8 | 503.78 / 552.26 | 1.096× | 505.22 / 557.08 | 1.103× |
| Matrix multiplication | 1000×1000×1000 | f32 | 8 | 1114.60 / 972.65 | 0.873× | 1108.94 / 1093.46 | 0.986× |
| Matrix multiplication | 1536×1536×1536 | f64 | 8 | 508.17 / 559.70 | 1.101× | 566.60 / 562.52 | 0.993× |
| Matrix multiplication | 1536×1536×1536 | f32 | 8 | 1191.51 / 1162.91 | 0.976× | 1036.83 / 1171.75 | 1.130× |
| Matrix multiplication | 1987×251×509 | f64 | 8 | 447.07 / 501.64 | 1.122× | 449.28 / 496.83 | 1.106× |
| Matrix multiplication | 1987×251×509 | f32 | 8 | 975.60 / 1008.77 | 1.034× | 975.41 / 980.61 | 1.005× |
| Matrix multiplication | 251×1987×509 | f64 | 8 | 499.24 / 417.65 | 0.837× | 497.80 / 462.40 | 0.929× |
| Matrix multiplication | 251×1987×509 | f32 | 8 | 936.49 / 988.31 | 1.055× | 1057.80 / 885.15 | 0.837× |
| Matrix multiplication | 1976×1152×53 | f64 | 8 | 510.25 / 38.41 | 0.075× | 514.77 / 449.49 | 0.873× |
| Matrix multiplication | 1976×1152×53 | f32 | 8 | 789.67 / 832.62 | 1.054× | 789.94 / 731.67 | 0.926× |
| Matrix multiplication | 2048×8×777 | f64 | 8 | 91.13 / 49.40 | 0.542× | 92.40 / 119.29 | 1.291× |
| Matrix multiplication | 2048×8×777 | f32 | 8 | 241.86 / 99.16 | 0.410× | 239.88 / 225.37 | 0.940× |
| Matrix multiplication | 97×97×97 | f64 | 24 | 110.54 / 63.74 | 0.577× | 112.80 / 95.57 | 0.847× |
| Matrix multiplication | 97×97×97 | f32 | 24 | 233.12 / 109.34 | 0.469× | 228.08 / 157.68 | 0.691× |
| Matrix multiplication | 257×257×257 | f64 | 24 | 296.64 / 274.06 | 0.924× | 298.10 / 265.46 | 0.891× |
| Matrix multiplication | 257×257×257 | f32 | 24 | 690.51 / 388.96 | 0.563× | 697.39 / 397.51 | 0.570× |
| Matrix multiplication | 733×733×733 | f64 | 24 | 536.91 / 755.01 | 1.406× | 533.82 / 727.25 | 1.362× |
| Matrix multiplication | 733×733×733 | f32 | 24 | 962.10 / 1469.19 | 1.527× | 967.54 / 1386.86 | 1.433× |
| Matrix multiplication | 1000×1000×1000 | f64 | 24 | 526.49 / 821.90 | 1.561× | 524.60 / 822.79 | 1.568× |
| Matrix multiplication | 1000×1000×1000 | f32 | 24 | 1066.96 / 1619.88 | 1.518× | 1070.72 / 1567.86 | 1.464× |
| Matrix multiplication | 1536×1536×1536 | f64 | 24 | 580.59 / 643.18 | 1.108× | 584.11 / 849.59 | 1.455× |
| Matrix multiplication | 1536×1536×1536 | f32 | 24 | 1138.57 / 1778.96 | 1.562× | 1143.33 / 1763.13 | 1.542× |
| Matrix multiplication | 1987×251×509 | f64 | 24 | 346.54 / 690.27 | 1.992× | 349.08 / 656.93 | 1.882× |
| Matrix multiplication | 1987×251×509 | f32 | 24 | 885.72 / 1302.64 | 1.471× | 873.26 / 1249.86 | 1.431× |
| Matrix multiplication | 251×1987×509 | f64 | 24 | 499.29 / 673.68 | 1.349× | 500.46 / 644.02 | 1.287× |
| Matrix multiplication | 251×1987×509 | f32 | 24 | 765.23 / 1068.02 | 1.396× | 916.92 / 1085.40 | 1.184× |
| Matrix multiplication | 1976×1152×53 | f64 | 24 | 411.14 / 38.38 | 0.093× | 407.21 / 476.66 | 1.171× |
| Matrix multiplication | 1976×1152×53 | f32 | 24 | 799.88 / 913.22 | 1.142× | 801.32 / 792.21 | 0.989× |
| Matrix multiplication | 2048×8×777 | f64 | 24 | 106.36 / 49.39 | 0.464× | 105.70 / 118.55 | 1.122× |
| Matrix multiplication | 2048×8×777 | f32 | 24 | 233.58 / 99.28 | 0.425× | 229.80 / 213.25 | 0.928× |
| Complex multiplication | 383×383 | f64 | 1 | 5.723 / 4.437 | 1.290× | 5.727 / 4.442 | 1.289× |
| Complex multiplication | 383×383 | f32 | 1 | 2.663 / 2.422 | 1.100× | 2.621 / 2.386 | 1.098× |
| Complex multiplication | 1000×1000 | f64 | 1 | 95.521 / 75.519 | 1.265× | 96.001 / 74.426 | 1.290× |
| Complex multiplication | 1000×1000 | f32 | 1 | 45.527 / 37.605 | 1.211× | 45.322 / 37.758 | 1.200× |
| Complex multiplication | 1536×1536 | f64 | 1 | 334.010 / 261.418 | 1.278× | 334.026 / 261.082 | 1.279× |
| Complex multiplication | 1536×1536 | f32 | 1 | 165.732 / 131.124 | 1.264× | 165.636 / 130.963 | 1.265× |
| Triangular solve | 383×383 | f64 | 1 | 1.048 / 0.973 | 1.077× | 1.054 / 0.888 | 1.187× |
| Triangular solve | 383×383 | f32 | 1 | 0.455 / 0.626 | 0.727× | 0.455 / 0.518 | 0.878× |
| Triangular solve | 1000×1000 | f64 | 1 | 14.914 / 13.880 | 1.074× | 14.802 / 13.851 | 1.069× |
| Triangular solve | 1000×1000 | f32 | 1 | 6.739 / 6.995 | 0.963× | 6.509 / 6.997 | 0.930× |
| Triangular solve | 1536×1536 | f64 | 1 | 52.559 / 47.710 | 1.102× | 52.341 / 47.910 | 1.092× |
| Triangular solve | 1536×1536 | f32 | 1 | 23.270 / 25.906 | 0.898× | 23.292 / 24.887 | 0.936× |
| Symmetric product | 383×383 | f64 | 1 | 0.940 / 0.765 | 1.229× | 0.846 / 0.728 | 1.162× |
| Symmetric product | 383×383 | f32 | 1 | 0.463 / 0.399 | 1.160× | 0.460 / 0.394 | 1.168× |
| Symmetric product | 1000×1000 | f64 | 1 | 14.378 / 11.883 | 1.210× | 14.469 / 11.879 | 1.218× |
| Symmetric product | 1000×1000 | f32 | 1 | 6.841 / 6.232 | 1.098× | 6.690 / 6.245 | 1.071× |
| Symmetric product | 1536×1536 | f64 | 1 | 50.892 / 42.963 | 1.185× | 50.867 / 43.087 | 1.181× |
| Symmetric product | 1536×1536 | f32 | 1 | 22.450 / 21.298 | 1.054× | 22.797 / 21.300 | 1.070× |
| Real LU factorization | 383 | f64 | 1 | 0.811 / 0.847 | 0.957× | 0.810 / 0.859 | 0.943× |
| Real LU factorization | 1000 | f64 | 1 | 10.876 / 10.393 | 1.046× | 10.890 / 10.438 | 1.043× |
| Real LU factorization | 1536 | f64 | 1 | 36.789 / 35.332 | 1.041× | 36.985 / 35.257 | 1.049× |
| Cholesky factorization | 383 | f64 | 1 | 0.371 / 0.533 | 0.696× | 0.372 / 0.545 | 0.683× |
| Cholesky inverse | 383 | f64 | 1 | 1.062 / 1.094 | 0.971× | 1.066 / 1.092 | 0.976× |
| Cholesky factorization | 1000 | f64 | 1 | 5.277 / 5.101 | 1.035× | 5.281 / 5.075 | 1.041× |
| Cholesky inverse | 1000 | f64 | 1 | 12.314 / 11.679 | 1.054× | 12.307 / 11.169 | 1.102× |
| Cholesky factorization | 1536 | f64 | 1 | 18.097 / 17.391 | 1.041× | 18.290 / 17.419 | 1.050× |
| Cholesky inverse | 1536 | f64 | 1 | 40.370 / 36.341 | 1.111× | 39.748 / 35.675 | 1.114× |
| Complex LU factorization | 383 | c64 | 1 | 2.583 / 3.412 | 0.757× | 2.587 / 3.192 | 0.810× |
| Complex inverse | 383 | c64 | 1 | 5.387 / 7.344 | 0.734× | 5.392 / 7.350 | 0.734× |
| Complex LU factorization | 1000 | c64 | 1 | 36.733 / 39.571 | 0.928× | 36.668 / 36.844 | 0.995× |
| Complex inverse | 1000 | c64 | 1 | 80.667 / 80.160 | 1.006× | 80.395 / 76.552 | 1.050× |
| Complex LU factorization | 1536 | c64 | 1 | 126.233 / 118.497 | 1.065× | 125.953 / 118.651 | 1.062× |
| Complex inverse | 1536 | c64 | 1 | 281.747 / 245.242 | 1.149× | 281.929 / 244.986 | 1.151× |
| Real solve | 383 | f64 | 1 | 0.829 / 0.875 | 0.947× | 0.831 / 0.881 | 0.943× |
| Real inverse | 383 | f64 | 1 | 1.846 / 1.493 | 1.236× | 1.839 / 1.512 | 1.216× |
| Real solve | 1000 | f64 | 1 | 11.008 / 10.510 | 1.047× | 11.012 / 10.496 | 1.049× |
| Real inverse | 1000 | f64 | 1 | 23.215 / 19.930 | 1.165× | 23.251 / 19.980 | 1.164× |
| Real solve | 1536 | f64 | 1 | 37.375 / 36.538 | 1.023× | 37.264 / 36.583 | 1.019× |
| Real inverse | 1536 | f64 | 1 | 80.323 / 69.246 | 1.160× | 80.113 / 69.350 | 1.155× |
| Complex multiplication | 383×383 | f64 | 24 | 0.813 / 0.743 | 1.094× | 0.815 / 0.740 | 1.101× |
| Complex multiplication | 383×383 | f32 | 24 | 0.423 / 0.453 | 0.934× | 0.423 / 0.444 | 0.953× |
| Complex multiplication | 1000×1000 | f64 | 24 | 13.639 / 9.301 | 1.466× | 13.605 / 9.258 | 1.470× |
| Complex multiplication | 1000×1000 | f32 | 24 | 6.804 / 4.127 | 1.649× | 6.784 / 4.131 | 1.642× |
| Complex multiplication | 1536×1536 | f64 | 24 | 49.283 / 31.495 | 1.565× | 49.190 / 30.797 | 1.597× |
| Complex multiplication | 1536×1536 | f32 | 24 | 30.267 / 15.606 | 1.939× | 24.650 / 14.722 | 1.674× |
| Triangular solve | 383×383 | f64 | 24 | 0.244 / 0.690 | 0.354× | 0.216 / 0.165 | 1.309× |
| Triangular solve | 383×383 | f32 | 24 | 0.105 / 0.398 | 0.264× | 0.116 / 0.100 | 1.160× |
| Triangular solve | 1000×1000 | f64 | 24 | 2.553 / 2.377 | 1.074× | 2.567 / 2.398 | 1.070× |
| Triangular solve | 1000×1000 | f32 | 24 | 1.272 / 1.287 | 0.988× | 1.272 / 1.312 | 0.970× |
| Triangular solve | 1536×1536 | f64 | 24 | 8.554 / 7.902 | 1.083× | 8.524 / 7.721 | 1.104× |
| Triangular solve | 1536×1536 | f32 | 24 | 3.989 / 3.878 | 1.029× | 3.891 / 3.737 | 1.041× |
| Symmetric product | 383×383 | f64 | 24 | 0.174 / 0.116 | 1.500× | 0.175 / 0.131 | 1.336× |
| Symmetric product | 383×383 | f32 | 24 | 0.097 / 0.067 | 1.448× | 0.100 / 0.083 | 1.205× |
| Symmetric product | 1000×1000 | f64 | 24 | 2.103 / 1.301 | 1.616× | 2.158 / 1.312 | 1.645× |
| Symmetric product | 1000×1000 | f32 | 24 | 1.063 / 0.674 | 1.577× | 1.082 / 0.688 | 1.573× |
| Symmetric product | 1536×1536 | f64 | 24 | 7.430 / 5.911 | 1.257× | 7.448 / 5.931 | 1.256× |
| Symmetric product | 1536×1536 | f32 | 24 | 4.447 / 2.908 | 1.529× | 3.653 / 2.915 | 1.253× |
| Real LU factorization | 383 | f64 | 24 | 0.584 / 1.022 | 0.571× | 0.594 / 1.058 | 0.561× |
| Real LU factorization | 1000 | f64 | 24 | 3.495 / 3.496 | 1.000× | 3.513 / 3.297 | 1.066× |
| Real LU factorization | 1536 | f64 | 24 | 8.608 / 6.377 | 1.350× | 8.837 / 6.480 | 1.364× |
| Cholesky factorization | 383 | f64 | 24 | 0.298 / 0.553 | 0.539× | 0.296 / 0.546 | 0.542× |
| Cholesky inverse | 383 | f64 | 24 | 0.643 / 1.191 | 0.540× | 0.650 / 1.517 | 0.428× |
| Cholesky factorization | 1000 | f64 | 24 | 1.604 / 1.716 | 0.935× | 1.707 / 1.771 | 0.964× |
| Cholesky inverse | 1000 | f64 | 24 | 3.405 / 3.734 | 0.912× | 3.406 / 3.649 | 0.933× |
| Cholesky factorization | 1536 | f64 | 24 | 3.868 / 3.084 | 1.254× | 3.829 / 3.312 | 1.156× |
| Cholesky inverse | 1536 | f64 | 24 | 8.840 / 7.556 | 1.170× | 8.814 / 7.364 | 1.197× |
| Complex LU factorization | 383 | c64 | 24 | 1.860 / 2.891 | 0.643× | 1.854 / 2.151 | 0.862× |
| Complex inverse | 383 | c64 | 24 | 2.004 / 6.153 | 0.326× | 1.961 / 5.449 | 0.360× |
| Complex LU factorization | 1000 | c64 | 24 | 9.018 / 11.787 | 0.765× | 9.281 / 11.608 | 0.800× |
| Complex inverse | 1000 | c64 | 24 | 17.137 / 21.266 | 0.806× | 16.228 / 21.202 | 0.765× |
| Complex LU factorization | 1536 | c64 | 24 | 23.572 / 29.340 | 0.803× | 23.191 / 25.116 | 0.923× |
| Complex inverse | 1536 | c64 | 24 | 48.407 / 48.184 | 1.005× | 48.301 / 48.795 | 0.990× |
| Real solve | 383 | f64 | 24 | 0.811 / 1.056 | 0.768× | 0.638 / 1.202 | 0.531× |
| Real inverse | 383 | f64 | 24 | 1.037 / 1.774 | 0.585× | 1.678 / 1.506 | 1.114× |
| Real solve | 1000 | f64 | 24 | 3.822 / 3.557 | 1.075× | 4.681 / 3.424 | 1.367× |
| Real inverse | 1000 | f64 | 24 | 9.192 / 5.362 | 1.714× | 8.170 / 4.269 | 1.914× |
| Real solve | 1536 | f64 | 24 | 9.020 / 7.119 | 1.267× | 8.971 / 7.302 | 1.229× |
| Real inverse | 1536 | f64 | 24 | 23.873 / 10.769 | 2.217× | 24.128 / 9.375 | 2.574× |

</details>
