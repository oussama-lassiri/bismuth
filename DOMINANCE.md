# Bismuth against OpenBLAS

**Bismuth was faster in 101 of 110 timed comparisons** on this Core i9-14900KF. OpenBLAS led in the remaining nine. The separate GEMM throughput suite gave Bismuth 23/26. This measures the Rust APIs in `5159eb7` with the matrices and backends below. It does not establish binary compatibility with BLAS, a universal ranking or results on other processors.

- Bismuth led in **43/49** on one core, **2/2** on eight P-cores and **56/59** on 24 physical cores.
- Removing the two unequal thread budgets and four rook versus complete-pivot comparisons leaves **96/104**. Excluding the eight mixed-precision comparisons as well leaves **92/96**.
- The three full runs gave 100, 101 and 101 wins. Bismuth led all three times on 97 rows. OpenBLAS led all three times on 6. The other seven changed order or tied at least once. Four median ratios were within 2% of parity.
- The earlier `93ac04b` implementation, tested once with the same worker-isolation protocol, won 44/110. Bismuth shortened 103 of its own 110 times. The geometric mean of old time divided by new time was 1.514× for Bismuth and 1.010× for the OpenBLAS control. Each row has equal weight. These are separate runs on a shared host.

## Choosing an operation

At 4096 on 24 cores, the pure f64 inverse from the original matrix took **228.539 ms** against 473.502 ms for OpenBLAS (2.07×, maximum residual 1.197e-15). If the LU factors already exist, the corresponding inversion step took 149.998 ms. Verified mixed inversion took 552.557 ms, with a maximum checked residual of 1.630e-15. The two full f64 matrix products used to verify an initial inverse and a correction are expensive. If verification is required, the [checked f64 inverse](#checking-an-inverse-from-the-original-matrix) beat the standard OpenBLAS inverse on all four 24-core inputs and trailed it on all four single-core inputs. For a single right-hand side, the [adaptive solve](#adaptive-solve-with-one-right-hand-side) avoids forming an inverse and won all 12 optional comparisons.

### Cases where Bismuth did not lead

- **1 core** · TRSM f32 (1024×1024, 2048×2048, 4096×4096), mixed inverse f64 (2048, 4096), complex LU c64 (1024).
- **24 cores** · mixed inverse f64 (2048, 4096), nested control f64 (16×256³).

## Head-to-head scoreboard

**Speedup = OpenBLAS time / Bismuth time.** Higher than 1 favors Bismuth. The times are separate medians across three runs. Ratios use the times shown. The error column retains the maximum checked value across those runs. A dagger marks a low-utilization warning in any run. 31 rows carried a warning. Bismuth led in 71/79 without warnings.

`IR` denotes iterative refinement. Full inversion starts from A. The other inverse rows start from factors already computed. Complex GEMM uses three real products with a range fallback, compared with standard `cblas_zgemm` and `cblas_cgemm`. Rook pivoting and LAPACK GETC2 both permit row and column swaps, but GETC2 searches the full remaining matrix. The nested control budgets OpenBLAS one thread per caller, while Bismuth can use the whole shared pool.

| Operation | Size | Type | Cores | OpenBLAS ms | Bismuth ms | Speedup | Max relative error or residual | CPU use OB / Bi |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| GEMM | 2048 | f64 | 1 | 226.220 | 199.732 | 1.1326× | 9.9e-16 | 1.0 / 1.0 |
| GEMM | 2048 | f32 | 1 | 103.924 | 98.465 | 1.0554× | 6.7e-7 | 1.0 / 1.0 |
| GEMM | 2048 | f64 | 8 | 29.580 | 29.257 | 1.0110× | 9.9e-16 | 8.0 / 8.0 |
| GEMM | 2048 | f32 | 8 | 14.324 | 14.167 | 1.0111× | 6.7e-7 | 8.0 / 8.1 |
| GEMM | 2048 | f64 | 24 | 30.104 | 20.119 | 1.4963× | 9.9e-16 | 23.9 / 23.9 |
| GEMM | 2048 | f32 | 24 | 15.501 | 9.502 | 1.6313× | 6.7e-7 | 24.0 / 24.0 |
| Batch | 4096×16³ | f64 | 24 | 1.149 | 0.097 | 11.8454× † | 0.0e0 | 1.0 / 23.3 |
| Batch | 4096×16³ | f32 | 24 | 0.584 | 0.091 | 6.4176× † | 2.1e-7 | 1.0 / 22.4 |
| Batch | 1024×32³ | f64 | 24 | 1.463 | 0.102 | 14.3431× † | 0.0e0 | 1.0 / 23.8 |
| Batch | 1024×32³ | f32 | 24 | 0.678 | 0.070 | 9.6857× † | 2.6e-7 | 1.0 / 23.1 |
| Batch | 256×64³ | f64 | 24 | 2.346 | 0.176 | 13.3295× † | 0.0e0 | 1.0 / 23.9 |
| Batch | 256×64³ | f32 | 24 | 1.072 | 0.089 | 12.0449× † | 4.3e-7 | 1.0 / 23.8 |
| Nested, OB 24 | 8×512³ | f64 | 24 | 15.982 | 3.950 | 4.0461× | 0.0e0 | 23.3 / 22.1 |
| Nested, OB 24 | 16×256³ | f64 | 24 | 10.126 | 1.641 | 6.1706× † | 0.0e0 | 22.9 / 12.3 |
| Nested, OB 1/caller | 8×512³ | f64 | 24 | 10.148 | 3.849 | 2.6365× † | 0.0e0 | 7.0 / 22.1 |
| Nested, OB 1/caller | 16×256³ | f64 | 24 | 1.679 | 1.765 | 0.9513× † | 0.0e0 | 11.9 / 10.9 |
| Complex GEMM | 512 | c64 | 1 | 13.875 | 11.768 | 1.1790× | 1.9e-15 | 1.0 / 1.0 |
| Complex GEMM | 512 | c32 | 1 | 6.216 | 5.294 | 1.1742× | 1.5e-6 | 1.0 / 1.0 |
| Complex GEMM | 1024 | c64 | 1 | 101.649 | 79.917 | 1.2719× | 1.7e-15 | 1.0 / 1.0 |
| Complex GEMM | 1024 | c32 | 1 | 49.360 | 40.015 | 1.2335× | 1.2e-6 | 1.0 / 1.0 |
| Complex GEMM | 2048 | c64 | 1 | 853.151 | 620.493 | 1.3750× | 1.4e-15 | 1.0 / 1.0 |
| Complex GEMM | 2048 | c32 | 1 | 393.083 | 307.065 | 1.2801× | 9.8e-7 | 1.0 / 1.0 |
| Complex GEMM | 512 | c64 | 24 | 1.871 | 1.279 | 1.4629× | 1.9e-15 | 23.9 / 24.1 |
| Complex GEMM | 512 | c32 | 24 | 0.967 | 0.712 | 1.3581× | 1.5e-6 | 24.0 / 23.8 |
| Complex GEMM | 1024 | c64 | 24 | 14.639 | 10.042 | 1.4578× | 1.7e-15 | 24.0 / 23.6 |
| Complex GEMM | 1024 | c32 | 24 | 7.368 | 4.410 | 1.6707× | 1.2e-6 | 24.1 / 24.0 |
| Complex GEMM | 2048 | c64 | 24 | 116.432 | 70.825 | 1.6439× | 1.4e-15 | 24.1 / 23.8 |
| Complex GEMM | 2048 | c32 | 24 | 57.140 | 33.673 | 1.6969× | 9.8e-7 | 23.9 / 23.8 |
| TRSM | 1024 | f64 | 1 | 16.171 | 15.406 | 1.0497× | 4.3e-16 | 1.0 / 1.0 |
| TRSM | 1024 | f32 | 1 | 7.217 | 7.575 | 0.9527× | 2.3e-7 | 1.0 / 1.0 |
| TRSM | 2048 | f64 | 1 | 121.393 | 115.053 | 1.0551× | 8.7e-16 | 1.0 / 1.0 |
| TRSM | 2048 | f32 | 1 | 53.627 | 55.132 | 0.9727× | 4.7e-7 | 1.0 / 1.0 |
| TRSM | 4096 | f64 | 1 | 943.347 | 894.071 | 1.0551× | 1.1e-15 | 1.0 / 1.0 |
| TRSM | 4096 | f32 | 1 | 413.521 | 425.424 | 0.9720× | 4.7e-7 | 1.0 / 1.0 |
| TRSM | 1024 | f64 | 24 | 3.197 | 2.479 | 1.2896× † | 4.3e-16 | 23.6 / 19.0 |
| TRSM | 1024 | f32 | 24 | 1.451 | 1.285 | 1.1292× | 2.3e-7 | 23.8 / 22.0 |
| TRSM | 2048 | f64 | 24 | 23.676 | 20.268 | 1.1681× † | 8.7e-16 | 23.9 / 17.3 |
| TRSM | 2048 | f32 | 24 | 11.186 | 10.118 | 1.1056× † | 4.7e-7 | 23.9 / 18.2 |
| TRSM | 4096 | f64 | 24 | 133.763 | 113.540 | 1.1781× † | 1.1e-15 | 23.8 / 18.4 |
| TRSM | 4096 | f32 | 24 | 65.055 | 55.050 | 1.1817× † | 4.7e-7 | 24.0 / 18.2 |
| SYRK | 1024 | f64 | 1 | 15.474 | 12.964 | 1.1936× | 1.1e-15 | 1.0 / 1.0 |
| SYRK | 1024 | f32 | 1 | 7.543 | 6.476 | 1.1648× | 7.4e-7 | 1.0 / 1.0 |
| SYRK | 2048 | f64 | 1 | 118.572 | 102.129 | 1.1610× | 7.8e-16 | 1.0 / 1.0 |
| SYRK | 2048 | f32 | 1 | 53.126 | 50.386 | 1.0544× | 6.7e-7 | 1.0 / 1.0 |
| SYRK | 4096 | f64 | 1 | 922.892 | 818.681 | 1.1273× | 9.5e-16 | 1.0 / 1.0 |
| SYRK | 4096 | f32 | 1 | 426.060 | 402.041 | 1.0597× | 5.1e-7 | 1.0 / 1.0 |
| SYRK | 1024 | f64 | 24 | 2.304 | 1.399 | 1.6469× | 1.1e-15 | 22.8 / 24.2 |
| SYRK | 1024 | f32 | 24 | 1.161 | 0.690 | 1.6826× | 7.4e-7 | 23.6 / 23.7 |
| SYRK | 2048 | f64 | 24 | 16.465 | 10.318 | 1.5958× | 7.8e-16 | 23.3 / 24.0 |
| SYRK | 2048 | f32 | 24 | 8.132 | 4.957 | 1.6405× | 6.7e-7 | 23.3 / 24.2 |
| SYRK | 4096 | f64 | 24 | 124.173 | 105.712 | 1.1746× | 9.5e-16 | 24.1 / 23.9 |
| SYRK | 4096 | f32 | 24 | 61.749 | 38.666 | 1.5970× | 5.1e-7 | 24.1 / 23.9 |
| LU | 1024 | f64 | 1 | 11.756 | 11.410 | 1.0303× | 4.718e-16 | 1.0 / 1.0 |
| LU | 2048 | f64 | 1 | 84.453 | 81.137 | 1.0409× | 4.773e-16 | 1.0 / 1.0 |
| LU | 4096 | f64 | 1 | 636.927 | 611.008 | 1.0424× | 7.817e-16 | 1.0 / 1.0 |
| LU | 1024 | f64 | 24 | 3.563 | 2.921 | 1.2198× † | 3.218e-16 | 25.9 / 20.2 |
| LU | 2048 | f64 | 24 | 16.861 | 12.374 | 1.3626× | 4.690e-16 | 23.7 / 22.1 |
| LU | 4096 | f64 | 24 | 101.692 | 76.759 | 1.3248× | 4.743e-16 | 24.0 / 22.0 |
| Solve | 1024 | f64 | 1 | 12.001 | 11.559 | 1.0382× | 3.088e-16 | 1.0 / 1.0 |
| Solve | 2048 | f64 | 1 | 85.198 | 81.994 | 1.0391× | 3.878e-16 | 1.0 / 1.0 |
| Solve IR | 2048 | f64 | 1 | 85.198 | 53.307 | 1.5983× | 7.320e-16 | 1.0 / 1.0 |
| Solve | 4096 | f64 | 1 | 646.585 | 631.427 | 1.0240× | 5.060e-16 | 1.0 / 1.0 |
| Solve IR | 4096 | f64 | 1 | 646.585 | 371.556 | 1.7402× | 7.513e-16 | 1.0 / 1.0 |
| Solve | 1024 | f64 | 24 | 3.889 | 3.163 | 1.2295× † | 3.285e-16 | 24.7 / 20.5 |
| Solve | 2048 | f64 | 24 | 16.683 | 13.432 | 1.2420× † | 3.881e-16 | 24.3 / 21.4 |
| Solve IR | 2048 | f64 | 24 | 16.683 | 10.832 | 1.5402× † | 6.534e-16 | 24.3 / 18.7 |
| Solve | 4096 | f64 | 24 | 114.110 | 82.751 | 1.3790× † | 4.989e-16 | 24.0 / 21.1 |
| Solve IR | 4096 | f64 | 24 | 114.110 | 54.164 | 2.1067× † | 7.081e-16 | 24.0 / 20.6 |
| Inverse of LU | 1024 | f64 | 1 | 25.460 | 22.469 | 1.1331× | 1.115e-15 | 1.0 / 1.0 |
| Inverse of LU | 2048 | f64 | 1 | 186.638 | 162.312 | 1.1499× | 8.745e-16 | 1.0 / 1.0 |
| Inverse of LU | 4096 | f64 | 1 | 1465.995 | 1261.311 | 1.1623× | 1.195e-15 | 1.0 / 1.0 |
| Inverse of LU | 1024 | f64 | 24 | 8.794 | 4.120 | 2.1345× † | 1.187e-15 | 24.5 / 19.0 |
| Inverse of LU | 2048 | f64 | 24 | 52.514 | 21.031 | 2.4970× † | 9.471e-16 | 24.1 / 20.9 |
| Inverse of LU | 4096 | f64 | 24 | 363.770 | 149.998 | 2.4252× † | 1.196e-15 | 24.0 / 20.5 |
| Full inverse | 2048 | f64 | 1 | 270.761 | 246.980 | 1.0963× | 9.048e-16 | 1.0 / 1.0 |
| Full inverse IR | 2048 | f64 | 1 | 270.761 | 672.407 | 0.4027× | 1.417e-15 | 1.0 / 1.0 |
| Full inverse | 4096 | f64 | 1 | 2091.005 | 1835.670 | 1.1391× | 1.128e-15 | 1.0 / 1.0 |
| Full inverse IR | 4096 | f64 | 1 | 2091.005 | 5140.031 | 0.4068× | 1.566e-15 | 1.0 / 1.0 |
| Full inverse | 2048 | f64 | 24 | 68.643 | 32.650 | 2.1024× | 8.718e-16 | 23.8 / 21.8 |
| Full inverse IR | 2048 | f64 | 24 | 68.643 | 93.971 | 0.7305× | 1.413e-15 | 23.8 / 21.9 |
| Full inverse | 4096 | f64 | 24 | 473.502 | 228.539 | 2.0719× † | 1.197e-15 | 24.0 / 20.9 |
| Full inverse IR | 4096 | f64 | 24 | 473.502 | 552.557 | 0.8569× | 1.630e-15 | 24.0 / 23.0 |
| Cholesky | 1024 | f64 | 1 | 5.671 | 5.592 | 1.0141× | 4.678e-16 | 1.0 / 1.0 |
| Cholesky | 2048 | f64 | 1 | 41.919 | 40.264 | 1.0411× | 4.780e-16 | 1.0 / 1.0 |
| Cholesky | 4096 | f64 | 1 | 318.231 | 317.103 | 1.0036× | 4.894e-16 | 1.0 / 1.0 |
| Cholesky | 1024 | f64 | 24 | 1.805 | 1.619 | 1.1149× † | 4.680e-16 | 17.6 / 19.4 |
| Cholesky | 2048 | f64 | 24 | 7.630 | 5.801 | 1.3153× | 4.788e-16 | 22.1 / 22.0 |
| Cholesky | 4096 | f64 | 24 | 47.333 | 35.023 | 1.3515× | 5.659e-16 | 24.1 / 22.5 |
| Inverse of Cholesky | 1024 | f64 | 1 | 13.462 | 12.606 | 1.0679× | 1.330e-15 | 1.0 / 1.0 |
| Inverse of Cholesky | 2048 | f64 | 1 | 90.304 | 87.937 | 1.0269× | 1.299e-15 | 1.0 / 1.0 |
| Inverse of Cholesky | 4096 | f64 | 1 | 673.551 | 619.351 | 1.0875× | 1.722e-15 | 1.0 / 1.0 |
| Inverse of Cholesky | 1024 | f64 | 24 | 3.643 | 3.423 | 1.0643× † | 1.330e-15 | 26.3 / 13.0 |
| Inverse of Cholesky | 2048 | f64 | 24 | 17.901 | 14.225 | 1.2584× † | 1.299e-15 | 24.1 / 17.6 |
| Inverse of Cholesky | 4096 | f64 | 24 | 108.751 | 96.498 | 1.1270× † | 1.830e-15 | 24.1 / 21.6 |
| Rook vs GETC2 | 1024 | f64 | 1 | 682.225 | 25.713 | 26.5323× | 5.333e-15 | 1.0 / 1.0 |
| Rook vs GETC2 | 2048 | f64 | 1 | 6640.659 | 152.784 | 43.4644× | 1.030e-14 | 1.0 / 1.0 |
| Rook vs GETC2 | 1024 | f64 | 24 | 791.124 | 20.729 | 38.1651× † | 5.333e-15 | 24.0 / 2.5 |
| Rook vs GETC2 | 2048 | f64 | 24 | 7090.293 | 89.914 | 78.8564× † | 1.030e-14 | 24.0 / 4.3 |
| Complex LU | 1024 | c64 | 1 | 39.452 | 42.107 | 0.9369× | 3.360e-14 | 1.0 / 1.0 |
| Complex LU | 2048 | c64 | 1 | 310.117 | 271.482 | 1.1423× | 7.523e-14 | 1.0 / 1.0 |
| Complex LU | 4096 | c64 | 1 | 2240.928 | 1987.040 | 1.1278× | 1.521e-13 | 1.0 / 1.0 |
| Complex LU | 1024 | c64 | 24 | 10.041 | 9.723 | 1.0327× † | 3.436e-14 | 24.7 / 22.6 |
| Complex LU | 2048 | c64 | 24 | 48.752 | 47.346 | 1.0297× | 7.444e-14 | 23.9 / 23.2 |
| Complex LU | 4096 | c64 | 24 | 346.014 | 295.698 | 1.1702× | 1.543e-13 | 24.0 / 22.9 |
| Inverse of complex LU | 1024 | c64 | 1 | 86.005 | 81.035 | 1.0613× | 3.150e-15 | 1.0 / 1.0 |
| Inverse of complex LU | 2048 | c64 | 1 | 652.911 | 548.218 | 1.1910× | 7.273e-15 | 1.0 / 1.0 |
| Inverse of complex LU | 4096 | c64 | 1 | 5086.495 | 3984.084 | 1.2767× | 4.361e-15 | 1.0 / 1.0 |
| Inverse of complex LU | 1024 | c64 | 24 | 18.893 | 15.612 | 1.2102× | 3.205e-15 | 23.8 / 22.2 |
| Inverse of complex LU | 2048 | c64 | 24 | 108.108 | 88.640 | 1.2196× | 7.250e-15 | 24.0 / 21.8 |
| Inverse of complex LU | 4096 | c64 | 24 | 796.447 | 563.436 | 1.4136× | 4.112e-15 | 24.0 / 23.1 |

## Adaptive solve with one right-hand side

These opt-in rows are separate from the 110. Bismuth’s adaptive solver beat OpenBLAS on 12 of 12 medians. Each line uses one system for all four methods. `solve_f64_auto` attempts Jacobi iteration after checking the row permutation and diagonal structure. It verifies the residual and, when needed, checks a shifted symmetric part before returning. It can fall back to the mixed solver, which itself can fall back to f64 LU. The general fixture is dense with a positive diagonal shift. A matrix without suitable structure can take a different path.

Times include the adaptive solver’s allocations and numerical checks. The destructive LAPACK and pure f64 solves receive a reset copy outside the timed interval. Each method’s residual is independently checked. The path shown is from the checked outputs.

| Cores | Family | n | OpenBLAS f64 | Bismuth f64 LU | Verified IR | Adaptive | Path | Adaptive vs OB |
|---:|:---|---:|---:|---:|---:|---:|:---|---:|
| 1 | dominant | 1024 | 11.925 ms, 6.812e-16 | 11.796 ms, 3.088e-16 | 8.277 ms, 6.868e-16 | 2.038 ms, 9.467e-16 | Jacobi × 9 | 5.85× |
| 1 | dominant | 2048 | 85.044 ms, 1.050e-15 | 82.126 ms, 3.878e-16 | 53.296 ms, 7.320e-16 | 9.568 ms, 1.025e-15 | Jacobi × 8 | 8.89× |
| 1 | dominant | 4096 | 639.405 ms, 1.496e-15 | 605.946 ms, 5.060e-16 | 365.448 ms, 7.513e-16 | 59.049 ms, 7.079e-16 | Jacobi × 8 | 10.83× |
| 1 | general | 1024 | 11.603 ms, 1.936e-16 | 11.376 ms, 9.434e-17 | 12.415 ms, 1.554e-16 | 8.481 ms, 1.113e-15 | Jacobi × 26 | 1.37× |
| 1 | general | 2048 | 83.849 ms, 2.010e-16 | 81.555 ms, 9.395e-17 | 79.885 ms, 8.070e-15 | 53.974 ms, 3.164e-16 | Jacobi × 27 | 1.55× |
| 1 | general | 4096 | 635.450 ms, 2.114e-16 | 604.109 ms, 5.524e-17 | 557.628 ms, 1.123e-16 | 361.373 ms, 2.242e-16 | Jacobi × 27 | 1.76× |
| 24 | dominant | 1024 | 3.860 ms, 6.771e-16 | 3.254 ms, 3.285e-16 † | 2.423 ms, 6.423e-16 † | 0.640 ms, 9.467e-16 † | Jacobi × 9 | 6.03× |
| 24 | dominant | 2048 | 17.155 ms, 1.050e-15 | 13.151 ms, 3.881e-16 † | 10.848 ms, 6.534e-16 † | 2.114 ms, 1.025e-15 † | Jacobi × 8 | 8.11× |
| 24 | dominant | 4096 | 106.382 ms, 1.526e-15 | 78.231 ms, 4.989e-16 † | 54.779 ms, 7.081e-16 † | 17.881 ms, 7.079e-16 | Jacobi × 8 | 5.95× |
| 24 | general | 1024 | 3.576 ms, 2.044e-16 | 3.601 ms, 1.101e-16 † | 4.286 ms, 6.871e-15 † | 2.767 ms, 1.113e-15 † | Jacobi × 26 | 1.29× |
| 24 | general | 2048 | 16.870 ms, 2.053e-16 | 16.293 ms, 9.568e-17 † | 19.147 ms, 9.154e-15 † | 11.487 ms, 3.164e-16 † | Jacobi × 27 | 1.47× |
| 24 | general | 4096 | 114.434 ms, 2.256e-16 | 92.415 ms, 6.189e-17 † | 95.296 ms, 1.042e-16 † | 85.067 ms, 2.242e-16 † | Jacobi × 27 | 1.35× |

## Checking an inverse from the original matrix

The opt-in `invert_f64_checked` comparison also sits outside the 110. Bismuth led in 0 of 4 on 1 CPU and 4 of 4 on 24 CPUs. The comparator is standard OpenBLAS DGETRF plus DGETRI. OpenBLAS resets its destructive input outside the timer. Independent post-run checks are outside both timers. Bismuth pays for copying the input, allocating its buffers, forming the full f64 residual and making any corrections. On these rows the order of the two inversion timings alternates by matrix family and dimension.

The first input has a cyclically permuted dominant diagonal. The second is a dense random matrix scaled by 1/√n and shifted by 2I. Each block below uses the same original matrix and right-hand side for all methods. GETRI alone starts with identical reference LU factors. The three full inversions use a common OpenBLAS denominator. The two error columns show the largest independently checked residuals across the three runs. An inverse returned by Bismuth’s checked API also has to pass the unscaled test ‖I − AX‖∞ < 1. This API can reject a finite input if an intermediate factor overflows.

1 CPU, 3 runs. Verified mixed outputs using the f64 fallback, 0 of 24.

| Matrix | n | Operation | OpenBLAS ms | Bismuth ms | Speedup | OB max residual | BI max residual |
|---|---:|:---|---:|---:|---:|---:|---:|
| Permuted dominant | 2048 | Solve f64 | 85.355 | 82.047 | 1.040× | 1.05e-15 | 3.878e-16 |
| Permuted dominant | 2048 | Solve mixed IR | 85.355 | 53.415 | 1.598× | 1.05e-15 | 7.32e-16 |
| Permuted dominant | 2048 | GETRI given LU | 186.659 | 160.400 | 1.164× | 8.624e-16 | 8.745e-16 |
| Permuted dominant | 2048 | Inverse f64 from A | 270.634 | 240.454 | 1.126× | 8.624e-16 | 9.048e-16 |
| Permuted dominant | 2048 | Inverse mixed IR from A | 270.634 | 670.649 | 0.404× | 8.624e-16 | 1.417e-15 |
| Permuted dominant | 2048 | Inverse checked f64 from A | 270.634 | 463.301 | 0.584× | 8.624e-16 | 9.048e-16 |
| Permuted dominant | 4096 | Solve f64 | 643.150 | 614.701 | 1.046× | 1.496e-15 | 5.06e-16 |
| Permuted dominant | 4096 | Solve mixed IR | 643.150 | 366.169 | 1.756× | 1.496e-15 | 7.513e-16 |
| Permuted dominant | 4096 | GETRI given LU | 1454.166 | 1230.206 | 1.182× | 1.156e-15 | 1.195e-15 |
| Permuted dominant | 4096 | Inverse f64 from A | 2096.130 | 1822.617 | 1.150× | 1.156e-15 | 1.128e-15 |
| Permuted dominant | 4096 | Inverse mixed IR from A | 2096.130 | 5136.609 | 0.408× | 1.156e-15 | 1.566e-15 |
| Permuted dominant | 4096 | Inverse checked f64 from A | 2096.130 | 3551.725 | 0.590× | 1.156e-15 | 1.128e-15 |
| General dense | 2048 | Solve f64 | 84.009 | 81.590 | 1.030× | 2.01e-16 | 9.395e-17 |
| General dense | 2048 | Solve mixed IR | 84.009 | 79.464 | 1.057× | 2.01e-16 | 8.07e-15 |
| General dense | 2048 | GETRI given LU | 184.793 | 158.267 | 1.168× | 8.663e-17 | 7.763e-17 |
| General dense | 2048 | Inverse f64 from A | 267.866 | 238.931 | 1.121× | 8.663e-17 | 7.808e-17 |
| General dense | 2048 | Inverse mixed IR from A | 267.866 | 674.553 | 0.397× | 8.663e-17 | 4.251e-15 |
| General dense | 2048 | Inverse checked f64 from A | 267.866 | 462.029 | 0.580× | 8.663e-17 | 7.808e-17 |
| General dense | 4096 | Solve f64 | 637.887 | 614.483 | 1.038× | 2.114e-16 | 5.524e-17 |
| General dense | 4096 | Solve mixed IR | 637.887 | 558.266 | 1.143× | 2.114e-16 | 1.123e-16 |
| General dense | 4096 | GETRI given LU | 1448.798 | 1256.255 | 1.153× | 6.453e-17 | 6.934e-17 |
| General dense | 4096 | Inverse f64 from A | 2076.827 | 1817.366 | 1.143× | 6.453e-17 | 6.219e-17 |
| General dense | 4096 | Inverse mixed IR from A | 2076.827 | 7699.882 | 0.270× | 6.453e-17 | 6.369e-17 |
| General dense | 4096 | Inverse checked f64 from A | 2076.827 | 3531.773 | 0.588× | 6.453e-17 | 6.219e-17 |

24 CPUs, 3 runs. Verified mixed outputs using the f64 fallback, 0 of 24. † marks low utilization in any repeat.

| Matrix | n | Operation | OpenBLAS ms | Bismuth ms | Speedup | OB max residual | BI max residual |
|---|---:|:---|---:|---:|---:|---:|---:|
| Permuted dominant | 2048 | Solve f64 † | 17.544 | 13.225 | 1.327× | 1.05e-15 | 3.881e-16 |
| Permuted dominant | 2048 | Solve mixed IR † | 17.544 | 10.598 | 1.655× | 1.05e-15 | 6.534e-16 |
| Permuted dominant | 2048 | GETRI given LU † | 52.700 | 20.588 | 2.560× | 9.579e-16 | 9.471e-16 |
| Permuted dominant | 2048 | Inverse f64 from A | 70.074 | 33.011 | 2.123× | 9.579e-16 | 8.718e-16 |
| Permuted dominant | 2048 | Inverse mixed IR from A | 70.074 | 94.058 | 0.745× | 9.579e-16 | 1.413e-15 |
| Permuted dominant | 2048 | Inverse checked f64 from A † | 70.074 | 61.649 | 1.137× | 9.579e-16 | 8.718e-16 |
| Permuted dominant | 4096 | Solve f64 † | 114.042 | 80.941 | 1.409× | 1.526e-15 | 4.989e-16 |
| Permuted dominant | 4096 | Solve mixed IR † | 114.042 | 55.072 | 2.071× | 1.526e-15 | 7.081e-16 |
| Permuted dominant | 4096 | GETRI given LU † | 435.344 | 149.964 | 2.903× | 1.172e-15 | 1.196e-15 |
| Permuted dominant | 4096 | Inverse f64 from A † | 467.187 | 226.642 | 2.061× | 1.172e-15 | 1.197e-15 |
| Permuted dominant | 4096 | Inverse mixed IR from A | 467.187 | 644.609 | 0.725× | 1.172e-15 | 1.63e-15 |
| Permuted dominant | 4096 | Inverse checked f64 from A | 467.187 | 402.558 | 1.161× | 1.172e-15 | 1.197e-15 |
| General dense | 2048 | Solve f64 † | 17.304 | 16.088 | 1.076× | 2.053e-16 | 9.568e-17 |
| General dense | 2048 | Solve mixed IR † | 17.304 | 18.930 | 0.914× | 2.053e-16 | 9.154e-15 |
| General dense | 2048 | GETRI given LU † | 48.214 | 20.959 | 2.300× | 1.308e-16 | 1.313e-16 |
| General dense | 2048 | Inverse f64 from A † | 66.401 | 34.563 | 1.921× | 1.308e-16 | 7.815e-17 |
| General dense | 2048 | Inverse mixed IR from A † | 66.401 | 94.338 | 0.704× | 1.308e-16 | 4.549e-15 |
| General dense | 2048 | Inverse checked f64 from A † | 66.401 | 61.664 | 1.077× | 1.308e-16 | 7.815e-17 |
| General dense | 4096 | Solve f64 † | 108.165 | 93.215 | 1.160× | 2.256e-16 | 6.189e-17 |
| General dense | 4096 | Solve mixed IR † | 108.165 | 112.118 | 0.965× | 2.256e-16 | 1.042e-16 |
| General dense | 4096 | GETRI given LU † | 356.451 | 177.763 | 2.005× | 1.347e-16 | 1.337e-16 |
| General dense | 4096 | Inverse f64 from A † | 459.428 | 233.650 | 1.966× | 1.347e-16 | 6.539e-17 |
| General dense | 4096 | Inverse mixed IR from A † | 459.428 | 886.519 | 0.518× | 1.347e-16 | 6.373e-17 |
| General dense | 4096 | Inverse checked f64 from A † | 459.428 | 408.989 | 1.123× | 1.347e-16 | 6.539e-17 |

## How to read the measurements

The machine is an Intel Core i9-14900KF with 8 performance cores and 16 efficiency cores. One core means CPU 4. Eight means one hardware thread per P-core. Twenty-four adds all 16 E-cores. Both libraries ran inside the same CPU mask in fresh suite processes. Each OpenBLAS instance was configured by environment and setter, then checked by readback. The nested control deliberately gives OpenBLAS one thread per external caller. Other rows share a thread limit equal to the CPU count.

BLAS used `~/.local/opt/openblas-0.3.34/lib/libopenblas.so.0` (HASWELL, NO_AFFINITY, MAX_THREADS=32). LAPACK used a separate LP64 OpenBLAS 0.3.34 HASWELL build with C-translated LAPACK at `~/.local/opt/openblas-0.3.34-lapack/lib/libopenblas.so`. The original BLAS is unchanged. The solver comparison applies to this build. A different LAPACK implementation, thread scheduler or power limit can change the ranking.

Within each run, each time is a median of three consecutive samples after warmup. Before switching libraries the benchmark waits for the worker set to be asleep with unchanged scheduler CPU time across two observations. These waits are outside the timer. BLAS samples run for at least 30 ms each. LAPACK samples time one destructive call apiece, restoring inputs outside the timer. Triangular solves include the RHS reset on both sides. Batched timings compare the strided API with a loop of OpenBLAS calls. Nested timings include creation of identical caller groups. Solver inputs are deterministic, with a permuted dominant diagonal for ordinary LU and an unstructured matrix for the pivot search. Inverse from LU and inverse from Cholesky start from identical reference factors. Full inversion includes factorization on both sides. IR includes conversion, all corrections, residual checks and any fallback.

The last column reports process CPU seconds divided by elapsed seconds. On multicore rows only, a dagger marks utilization below 90% of either configured budget. For OpenBLAS in the nested one-thread control the budget is the caller count. A serial loop, uneven work, waiting and unrelated host activity can all lower utilization. Spinning workers can raise it. These are elapsed times on a shared machine, with no attempt to discard slower samples.

The TRSM suite requests an explicit diagonal whose entries are all +1. Bismuth scans this diagonal before eliding division. The general non-unit case uses direct division. This input choice matters when interpreting small differences.

Clock and power limits can dominate close results. In a separate order-reversal diagnostic, 2048³ f64 on eight P-cores ran at 575 vs 485 GFLOP/s with OpenBLAS first, and 487 vs 565 with Bismuth first. Sampled frequencies dropped on the second library in both examples. This diagnostic is outside the scoreboard. No timing was discarded.

Across the three final full comparisons the Linux package-throttling counter on CPU 0 increased by 6.376, 5.218 and 4.388 seconds respectively. These are whole-run counter deltas. They cannot identify which library or operation was running at the time. The report keeps all outliers.

Six additional eight-core control runs of the same `9bca554` executable showed how close the f32 comparison was. At 1024³ the medians were 1,140.19 GFLOP/s for Bismuth and 1,148.16 for OpenBLAS. At 2048³ they were 1,188.94 and 1,194.79. Bismuth averaged about eight active CPUs in the sampled intervals at both sizes. For five of the six 2048³ Bismuth intervals the average package sensor reading rounded to 100 °C. These measurements describe this host and are separate from the final gate.

### Results sensitive to the run

These 24-core operations changed winners and had the widest speedup ranges among the matched non-IR rows. Each cell gives OpenBLAS / Bismuth in milliseconds. Use the individual runs when a latency outlier matters.

| Operation | Shape | Type | First | Second | Third |
|:---|:---|:---|---:|---:|---:|
| GEMM | 2048³ | f32 | 42.974 / 9.502 | 15.501 / 36.633 | 14.831 / 9.481 |
| syrk | 4096×4096 | f32 | 61.574 / 85.749 | 61.810 / 38.346 | 61.749 / 38.666 |

## Numerical checks

For BLAS the error is the largest absolute component difference divided by the largest absolute reference component, using absolute error if the reference is all zero. Complex GEMM uses interleaved components. The checks reject nonfinite output and verify the untouched triangle in SYRK. For solvers, both libraries must pass separate reconstruction or residual checks. The table shows Bismuth's result. The raw run prints both.

- LU checks the infinity norm of PA − LU, or PAQ − LU for rook pivoting, divided by the input norm. Cholesky checks A − LLᵀ the same way. The factorization limit is 50 n ε.
- Real solves and inverses check ‖AX − B‖∞ / (‖A‖∞ ‖X‖∞ + ‖B‖∞), with B = I for inverses. Complex inverse checks use ‖A‖∞ ‖X‖∞ in the denominator. The pure double limit is 10⁻¹² √n.
- Mixed precision uses a single-precision LU with up to five double-precision residual corrections. It targets 10⁻¹⁴ and must meet 10⁻¹³ √n or resort to double precision and verify again. IR inversion additionally requires the unscaled infinity norm of I − AX to be below 1. A small backward error does not guarantee small forward error for an ill-conditioned matrix.

In the eight mixed rows, the final timed output of each three-sample group was verified separately. Across three full runs, 0 of those 24 checked outputs used f64 fallback. The other timed samples do not individually report their path. Floating-point grouping can change last bits, and a residual bound is a backward-error test. Neither exact algebraic rank nor forward accuracy for an ill-conditioned system follows from that bound.

Right-side triangular solves and LU preserve the unsplit width when choosing the reduction order for each worker. In the previous code, a 192 × 256 triangular solve with finite f32 inputs produced 24,576 nonfinite entries with eight workers. The fix restored the finite answer. Both the original and transposed layouts, both real precisions, minimal padding and incomplete tiles were checked. The LU regression also exercises the wide and incomplete Schur updates. These tests cover the reported changes in grouping. They do not guarantee finite answers for every scale of input.

The scalar fallback still uses the reference GEMM. For outputs close to underflow or outside the finite range, it replays the affected dot product and fuses operations where separate rounding can matter. It uses the Cholesky accumulator for tiny cancellations and underflow across panel boundaries. Tests cover two contributions of half a subnormal unit on opposite sides of a 512-term boundary, a finite maximum after cancellation and the sign of a zero diagonal update.

### Accuracy on controlled spectra

Two Householder reflections surround a diagonal with geometrically spaced singular values. The checks use orders 64, 129 and 257, once on one CPU and once on eight. The solve has three right-hand sides. An independent compensated dot product evaluates the infinity-norm residual against the original input. Each cell gives the largest normalized residual over six runs. For the mixed solver, the count records how often it needed double-precision LU. These checks are untimed.

| Operation | Method | κ₂ ≈ 10² | κ₂ ≈ 10¹⁰ | f64 fallbacks at 10² / 10¹⁰ |
|:--|:--|--:|--:|--:|
| Solve | Pure f64 | 2.766e-17 | 2.737e-18 | — |
| Solve | Verified mixed IR | 2.217e-15 | 2.737e-18 | 4 of 6 / 6 of 6 |
| Inverse | Pure f64 | 5.175e-16 | 8.318e-17 | — |
| Inverse | Verified mixed IR | 5.655e-15 | 5.064e-18 | 0 of 6 / 6 of 6 |
| Checked inverse | Verified f64 | 5.175e-16 | 8.318e-17 | — |

All independently measured residuals were below 10⁻¹⁴. This is a backward-error check. Forward error can be much larger on ill-conditioned systems.

## Acceptance decisions

The independent GEMM gate measures throughput. At 2048³ on 24 cores, Bismuth vs OpenBLAS in GFLOP/s was f64 at 844.22 vs 569.60 and f32 at 1778.49 vs 1147.30. On one core it was f64 at 86.09 vs 76.26 and f32 at 174.87 vs 167.09. The throughput rows without a Bismuth lead were Large (8 P-cores) f32 1024×1024×1024, Large (8 P-cores) f64 2048×2048×2048, Large (8 P-cores) f32 2048×2048×2048. The clean-sweep tag was withheld.

The real LU routine checks proposed permutations on a compact panel when one strict maximum dominates each column and those maxima occupy distinct rows. It falls back to ordinary pivot search when the forecast or its validation fails. General dense matrices rarely qualify. Two previous lookahead variants increased 4096² factorization time from 138.935 ms to 150.090 and 173.032 ms in their original experiment. Neither shipped.

The one-core lower Cholesky path keeps up to 18 MiB of packed storage per thread. Writing each solved entry into that storage during substitution cut first-call latency from 7.050 to 6.828 ms at 1024 and from 45.886 to 44.907 ms at 2048. These medians come from three fresh processes per build. OpenBLAS took 6.972 and 43.085 ms alongside the new path. At 2048 it won all three first calls. The main scoreboard measures warmed calls.

## Kernel dispatch and PLEIADES

`src/blis.rs` selects the two entries of `ArchOps` once via `OnceLock`. The process must support AVX2 and FMA to select the accelerated real GEMM backend. The fallback uses the unmodified `reference::gemm` with 512-term partial sums and fixed scratch for up to 128 outputs. A range check skips recovery when zero or ordinary magnitudes make it redundant. Each table entry names one specialized driver so kernel constants can be propagated inside the hot loop. The BLIS algorithm and public interfaces stay independent of ISA selection.

The current four main and narrow entry signatures, in Rust pointer order, are

```rust
// Packed A and B, column-major C, 8 × 6 and 16 × 6.
unsafe fn(k: usize, a: *const f64, b: *const f64, c: *mut f64, ldc: usize, alpha: f64, beta: f64)
unsafe fn(k: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize, alpha: f32, beta: f32)
// Direct NN, strided A, B and C, 8 × 4 and 16 × 4.
unsafe fn(k: usize, a: *const f64, lda: usize, b: *const f64, ldb: usize, c: *mut f64, ldc: usize, alpha: f64, beta: f64)
unsafe fn(k: usize, a: *const f32, lda: usize, b: *const f32, ldb: usize, c: *mut f32, ldc: usize, alpha: f32, beta: f32)
```

The direct kernels additionally take a compile-time prefetch flag for width four. Six-column direct kernels use the same strided signatures. Packed A contains MR values per reduction step and packed B contains six. Strides count elements. Each kernel writes exactly its tile and must ignore incoming C for zero beta. Packed remainders go through scratch. The four-wide path is direct.

A future AVX-512 backend can keep the tile dimensions, supply these entries and the direct-six variants, then register two driver specializations with an exact CPU feature check. Keeping the current geometry avoids changing packing, the 96-element edge buffer or solver code. Larger tiles would require revisiting those limits. The optional f32 32 × 3 update, single-column products and specialized solver kernels have additional AVX2 checks. Retaining those paths requires AVX2 and FMA even on a wider CPU. A new backend can leave them on the general route. AVX-512 remains untested.

## Verification

All 77 release tests passed. The build without default features passed 71 tests. Compiler assembly and the final benchmark executable each contained 26 microkernel variants, with zero vector register spills. All four [README examples](README.md) ran without linking BLAS or LAPACK.

The separate [GEMM throughput table](BENCHLOG.md) covers small, large and skinny products with the gate's inputs and cache policy. The operation scoreboard uses its own harness and input policy. The [handoff](HANDOFF.md) records accepted work, outstanding gaps and the verification evidence.

The portable check forced feature detection off in a separate build on this AVX2 host. It passed the full release suite, 96 long or transposed reductions and 2,352 range and stride cases. This establishes fallback coverage on x86-64. A native non-x86 build and AVX-512 measurements remain open.

The AddressSanitizer run covered the Rust test suites, including the LU cases with the external LAPACK check disabled. The dynamic LAPACK loader uses `RTLD_DEEPBIND`, which conflicts with the sanitizer runtime. The ordinary release run included that external check.

## Reproduction on the audited host

The CPU masks in the harness are specific to this machine. Check numbering, physical cores and affinity before running elsewhere. The solver benchmark needs the LP64 C LAPACK build described above. These commands reproduce the workload order. On the shared test host I also checked for idle CPUs before each run and let the package cool between multi-core groups. Keep standard error for the utilization warnings.

```sh
set -e
export OPENBLAS_LIB_DIR="$HOME/.local/opt/openblas-0.3.34/lib"
export BISMUTH_LAPACK_LIB="$HOME/.local/opt/openblas-0.3.34-lapack/lib/libopenblas.so"
export OPENBLAS_NUM_THREADS=1
chmod 555 scripts/gate.sh scripts/gate_mt.sh
cargo test --release --locked --no-default-features
cargo test --release --locked
./scripts/gate_mt.sh
cargo build --release --locked --bin bench_dominance
for sample in 1 2 3
do
    target/release/bench_dominance > "score-$sample.log" 2> "score-$sample.err"
done
python3 scripts/score_dominance.py score-1.log score-2.log score-3.log
for category in auto checked
do
    for suite in 1t 24c
    do
        threads=1
        if [ "$suite" = 24c ]; then threads=24; fi
        for sample in 1 2 3
        do
            log="$category-$suite-$sample"
            OPENBLAS_NUM_THREADS=$threads target/release/bench_dominance --suite "$suite" "$category" > "$log.rows" 2> "$log.err"
        done
    done
done
```
