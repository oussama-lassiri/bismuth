# Bismuth against OpenBLAS

**11 December 2026 · code `7005bcf` · Intel Core i9-14900KF · OpenBLAS 0.3.34**

Bismuth was faster in **43 of 110** timed comparisons. All 110 passed numerical checks. The clearest wins were batches of small matrices and complex multiplication. OpenBLAS remained faster for all six ordinary LU factorizations, all six pure double solves and every Cholesky comparison.

- **Batched GEMM** won six of six by 5.83–15.08×. OpenBLAS used about one CPU looping over these small calls. Bismuth distributed the batch across workers.
- **Complex GEMM** won all twelve cases by 1.08–1.68×. At 2048² on 24 cores it took 72.866 ms in complex double and 34.142 ms in complex single.
- **Rook LU** was 24.20–30.87× faster than GETC2. This changes the pivot search. It is suitable when the caller can accept rook pivots.
- **Verified mixed precision** won the one-core solves by 1.299× and 1.467×. It lost both 24-core solves and all four inversions. At 4096² on 24 cores the fastest full Bismuth inverse starting from A used pure double precision, taking 425.895 ms against 483.328 ms for OpenBLAS. Inversion from existing LU factors took Bismuth 316.009 ms.
- **Real GEMM** led on 22 of 26 cases in the separate throughput run. Two repeated 24-core comparisons at 2048³ measured **1.48× f64 and 1.54× f32**. Four throughput cases remain behind.

## Head-to-head scoreboard

These are all rows of the single full `bench_dominance` invocation. Each row has equal weight in the win count. The suite spans different workloads, so counts do not predict the speedup of an application. Speedup is OpenBLAS time divided by Bismuth time, measured before rounding milliseconds. Above 1× favors Bismuth. A single size is the square matrix dimension. For batches and concurrent calls the first number is the matrix or caller count. Complex types use the bit width of one component. IR means iterative refinement.

**†** In 47 multicore cases at least one library used less than 90% of its CPU budget. Bismuth led on 27 of the other 63. **‡** The full run measured an unusually slow OpenBLAS time. See the repeats below.

| Operation | Size | Type | Cores | OpenBLAS ms | Bismuth ms | Speedup | Max relative error or residual | CPU use OB / Bi |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| GEMM | 2048 | f64 | 1 | 226.498 | 202.388 | 1.12× | 9.9e-16 | 1.0 / 1.0 |
| GEMM | 2048 | f32 | 1 | 103.355 | 100.117 | 1.03× | 6.7e-7 | 1.0 / 1.0 |
| GEMM | 2048 | f64 | 8 | 29.485 | 30.377 | 0.97× | 9.9e-16 | 8.0 / 7.9 |
| GEMM | 2048 | f32 | 8 | 14.319 | 14.670 | 0.98× | 6.7e-7 | 8.0 / 8.0 |
| GEMM | 2048 | f64 | 24 | 100.463 | 20.122 | 4.99× ‡ | 9.9e-16 | 23.9 / 24.4 |
| GEMM | 2048 | f32 | 24 | 14.853 | 9.659 | 1.54× | 6.7e-7 | 24.2 / 24.2 |
| Batch | 4096×16³ | f64 | 24 | 1.130 | 0.119 | 9.50× † | 0.0e0 | 1.0 / 23.5 |
| Batch | 4096×16³ | f32 | 24 | 0.597 | 0.102 | 5.83× † | 2.1e-7 | 1.0 / 22.7 |
| Batch | 1024×32³ | f64 | 24 | 1.498 | 0.099 | 15.08× † | 0.0e0 | 1.0 / 23.8 |
| Batch | 1024×32³ | f32 | 24 | 0.676 | 0.065 | 10.40× † | 2.6e-7 | 1.0 / 23.2 |
| Batch | 256×64³ | f64 | 24 | 2.316 | 0.170 | 13.64× † | 0.0e0 | 1.0 / 23.9 |
| Batch | 256×64³ | f32 | 24 | 1.071 | 0.087 | 12.30× † | 4.3e-7 | 1.0 / 23.8 |
| Nested, OB 24 | 8×512³ | f64 | 24 | 38.572 | 4.357 | 8.85× | 0.0e0 | 23.3 / 21.6 |
| Nested, OB 24 | 16×256³ | f64 | 24 | 17.584 | 2.288 | 7.69× † | 0.0e0 | 23.0 / 12.0 |
| Nested, OB 1/caller | 8×512³ | f64 | 24 | 10.025 | 4.060 | 2.47× † | 0.0e0 | 7.2 / 22.6 |
| Nested, OB 1/caller | 16×256³ | f64 | 24 | 1.661 | 2.669 | 0.62× † | 0.0e0 | 12.2 / 12.5 |
| Complex GEMM | 512 | c64 | 1 | 13.882 | 11.615 | 1.20× | 1.9e-15 | 1.0 / 1.0 |
| Complex GEMM | 512 | c32 | 1 | 6.133 | 5.674 | 1.08× | 1.5e-6 | 1.0 / 1.0 |
| Complex GEMM | 1024 | c64 | 1 | 101.248 | 81.476 | 1.24× | 1.7e-15 | 1.0 / 1.0 |
| Complex GEMM | 1024 | c32 | 1 | 49.226 | 41.537 | 1.19× | 1.2e-6 | 1.0 / 1.0 |
| Complex GEMM | 2048 | c64 | 1 | 849.169 | 627.903 | 1.35× | 1.4e-15 | 1.0 / 1.0 |
| Complex GEMM | 2048 | c32 | 1 | 392.754 | 315.063 | 1.25× | 9.8e-7 | 1.0 / 1.0 |
| Complex GEMM | 512 | c64 | 24 | 1.875 | 1.378 | 1.36× | 1.9e-15 | 24.1 / 23.8 |
| Complex GEMM | 512 | c32 | 24 | 0.984 | 0.751 | 1.31× | 1.5e-6 | 24.4 / 23.9 |
| Complex GEMM | 1024 | c64 | 24 | 14.646 | 10.110 | 1.45× | 1.7e-15 | 24.0 / 23.7 |
| Complex GEMM | 1024 | c32 | 24 | 7.375 | 4.521 | 1.63× | 1.2e-6 | 24.1 / 24.2 |
| Complex GEMM | 2048 | c64 | 24 | 116.546 | 72.866 | 1.60× | 1.4e-15 | 23.9 / 23.4 |
| Complex GEMM | 2048 | c32 | 24 | 57.463 | 34.142 | 1.68× | 9.8e-7 | 23.8 / 23.6 |
| TRSM | 1024 | f64 | 1 | 16.137 | 20.809 | 0.78× | 4.3e-16 | 1.0 / 1.0 |
| TRSM | 1024 | f32 | 1 | 7.219 | 13.440 | 0.54× | 2.3e-7 | 1.0 / 1.0 |
| TRSM | 2048 | f64 | 1 | 121.422 | 141.344 | 0.86× | 8.7e-16 | 1.0 / 1.0 |
| TRSM | 2048 | f32 | 1 | 53.757 | 78.861 | 0.68× | 4.7e-7 | 1.0 / 1.0 |
| TRSM | 4096 | f64 | 1 | 942.450 | 1210.473 | 0.78× | 1.1e-15 | 1.0 / 1.0 |
| TRSM | 4096 | f32 | 1 | 412.145 | 548.268 | 0.75× | 4.7e-7 | 1.0 / 1.0 |
| TRSM | 1024 | f64 | 24 | 2.934 | 3.711 | 0.79× † | 6.4e-16 | 23.8 / 15.6 |
| TRSM | 1024 | f32 | 24 | 1.442 | 2.008 | 0.72× † | 3.4e-7 | 24.5 / 18.2 |
| TRSM | 2048 | f64 | 24 | 19.277 | 18.913 | 1.02× † | 8.7e-16 | 24.3 / 17.2 |
| TRSM | 2048 | f32 | 24 | 9.092 | 9.358 | 0.97× † | 4.7e-7 | 24.4 / 19.7 |
| TRSM | 4096 | f64 | 24 | 165.745 | 120.443 | 1.38× † | 1.1e-15 | 23.2 / 18.7 |
| TRSM | 4096 | f32 | 24 | 65.417 | 62.243 | 1.05× † | 4.7e-7 | 23.8 / 18.4 |
| SYRK | 1024 | f64 | 1 | 15.567 | 14.780 | 1.05× | 1.1e-15 | 1.0 / 1.0 |
| SYRK | 1024 | f32 | 1 | 7.515 | 8.700 | 0.86× | 7.4e-7 | 1.0 / 1.0 |
| SYRK | 2048 | f64 | 1 | 119.268 | 116.562 | 1.02× | 7.8e-16 | 1.0 / 1.0 |
| SYRK | 2048 | f32 | 1 | 52.586 | 61.186 | 0.86× | 6.7e-7 | 1.0 / 1.0 |
| SYRK | 4096 | f64 | 1 | 922.059 | 871.445 | 1.06× | 9.5e-16 | 1.0 / 1.0 |
| SYRK | 4096 | f32 | 1 | 426.772 | 452.332 | 0.94× | 5.1e-7 | 1.0 / 1.0 |
| SYRK | 1024 | f64 | 24 | 2.374 | 3.447 | 0.69× † | 1.1e-15 | 23.1 / 14.1 |
| SYRK | 1024 | f32 | 24 | 1.197 | 1.875 | 0.64× † | 7.4e-7 | 22.9 / 14.4 |
| SYRK | 2048 | f64 | 24 | 16.115 | 17.446 | 0.92× † | 7.8e-16 | 23.5 / 20.3 |
| SYRK | 2048 | f32 | 24 | 8.059 | 8.525 | 0.95× † | 6.7e-7 | 22.8 / 21.5 |
| SYRK | 4096 | f64 | 24 | 123.933 | 124.192 | 1.00× | 9.5e-16 | 24.0 / 24.0 |
| SYRK | 4096 | f32 | 24 | 78.230 | 62.820 | 1.25× | 5.1e-7 | 23.9 / 23.7 |
| LU | 1024 | f64 | 1 | 11.692 | 13.254 | 0.882× | 3.218e-16 | 1.0 / 1.0 |
| LU | 2048 | f64 | 1 | 84.522 | 92.953 | 0.909× | 4.717e-16 | 1.0 / 1.0 |
| LU | 4096 | f64 | 1 | 636.811 | 679.239 | 0.938× | 6.318e-16 | 1.0 / 1.0 |
| LU | 1024 | f64 | 24 | 3.481 | 6.911 | 0.504× † | 3.225e-16 | 20.8 / 7.7 |
| LU | 2048 | f64 | 24 | 17.692 | 28.090 | 0.630× † | 4.715e-16 | 23.1 / 9.4 |
| LU | 4096 | f64 | 24 | 99.934 | 134.828 | 0.741× † | 6.320e-16 | 24.0 / 11.4 |
| Solve | 1024 | f64 | 1 | 11.952 | 14.105 | 0.847× | 3.285e-16 | 1.0 / 1.0 |
| Solve | 2048 | f64 | 1 | 85.082 | 93.887 | 0.906× | 4.436e-16 | 1.0 / 1.0 |
| Solve IR | 2048 | f64 | 1 | 85.082 | 65.503 | 1.299× | 6.435e-16 | 1.0 / 1.0 |
| Solve | 4096 | f64 | 1 | 645.576 | 756.764 | 0.853× | 4.567e-16 | 1.0 / 1.0 |
| Solve IR | 4096 | f64 | 1 | 645.576 | 440.018 | 1.467× | 7.081e-16 | 1.0 / 1.0 |
| Solve | 1024 | f64 | 24 | 4.746 | 8.540 | 0.556× † | 3.285e-16 | 25.2 / 6.8 |
| Solve | 2048 | f64 | 24 | 19.409 | 32.576 | 0.596× † | 4.436e-16 | 24.7 / 8.3 |
| Solve IR | 2048 | f64 | 24 | 19.409 | 33.203 | 0.585× † | 6.439e-16 | 24.7 / 6.0 |
| Solve | 4096 | f64 | 24 | 115.082 | 166.762 | 0.690× † | 4.567e-16 | 24.0 / 9.6 |
| Solve IR | 4096 | f64 | 24 | 115.082 | 120.855 | 0.952× † | 6.762e-16 | 24.0 / 9.8 |
| Inverse of LU | 1024 | f64 | 1 | 25.595 | 28.670 | 0.893× | 1.249e-15 | 1.0 / 1.0 |
| Inverse of LU | 2048 | f64 | 1 | 186.145 | 199.712 | 0.932× | 9.366e-16 | 1.0 / 1.0 |
| Inverse of LU | 4096 | f64 | 1 | 1468.036 | 1606.926 | 0.914× | 1.195e-15 | 1.0 / 1.0 |
| Inverse of LU | 1024 | f64 | 24 | 8.782 | 10.528 | 0.834× † | 1.250e-15 | 24.6 / 11.4 |
| Inverse of LU | 2048 | f64 | 24 | 53.051 | 49.661 | 1.068× † | 1.013e-15 | 24.0 / 12.7 |
| Inverse of LU | 4096 | f64 | 24 | 363.053 | 316.009 | 1.149× † | 1.195e-15 | 24.0 / 14.4 |
| Full inverse | 2048 | f64 | 1 | 270.529 | 290.107 | 0.933× | 9.371e-16 | 1.0 / 1.0 |
| Full inverse IR | 2048 | f64 | 1 | 270.529 | 1223.065 | 0.221× | 8.737e-16 | 1.0 / 1.0 |
| Full inverse | 4096 | f64 | 1 | 2085.955 | 2145.111 | 0.972× | 1.196e-15 | 1.0 / 1.0 |
| Full inverse IR | 4096 | f64 | 1 | 2085.955 | 9909.591 | 0.210× | 1.106e-15 | 1.0 / 1.0 |
| Full inverse | 2048 | f64 | 24 | 69.618 | 77.108 | 0.903× † | 9.375e-16 | 24.1 / 11.5 |
| Full inverse IR | 2048 | f64 | 24 | 69.618 | 271.404 | 0.257× † | 9.396e-16 | 24.1 / 13.0 |
| Full inverse | 4096 | f64 | 24 | 483.328 | 425.895 | 1.135× † | 1.196e-15 | 24.0 / 13.9 |
| Full inverse IR | 4096 | f64 | 24 | 483.328 | 1281.935 | 0.377× † | 1.107e-15 | 24.0 / 15.1 |
| Cholesky | 1024 | f64 | 1 | 5.679 | 7.732 | 0.735× | 3.955e-16 | 1.0 / 1.0 |
| Cholesky | 2048 | f64 | 1 | 41.835 | 49.125 | 0.852× | 4.740e-16 | 1.0 / 1.0 |
| Cholesky | 4096 | f64 | 1 | 317.511 | 345.442 | 0.919× | 6.298e-16 | 1.0 / 1.0 |
| Cholesky | 1024 | f64 | 24 | 1.632 | 7.233 | 0.226× † | 3.955e-16 | 10.2 / 18.4 |
| Cholesky | 2048 | f64 | 24 | 8.017 | 20.292 | 0.395× † | 4.741e-16 | 24.0 / 7.5 |
| Cholesky | 4096 | f64 | 24 | 47.696 | 97.731 | 0.488× † | 6.298e-16 | 24.1 / 9.9 |
| Inverse of Cholesky | 1024 | f64 | 1 | 13.167 | 25.562 | 0.515× | 1.330e-15 | 1.0 / 1.0 |
| Inverse of Cholesky | 2048 | f64 | 1 | 90.022 | 190.804 | 0.472× | 1.299e-15 | 1.0 / 1.0 |
| Inverse of Cholesky | 4096 | f64 | 1 | 672.993 | 1429.936 | 0.471× | 1.722e-15 | 1.0 / 1.0 |
| Inverse of Cholesky | 1024 | f64 | 24 | 3.772 | 9.900 | 0.381× † | 1.330e-15 | 25.4 / 11.7 |
| Inverse of Cholesky | 2048 | f64 | 24 | 17.841 | 42.939 | 0.416× † | 1.299e-15 | 24.2 / 16.7 |
| Inverse of Cholesky | 4096 | f64 | 24 | 110.698 | 292.308 | 0.379× | 1.722e-15 | 24.1 / 22.3 |
| Rook vs GETC2 | 1024 | f64 | 1 | 716.402 | 29.605 | 24.199× | 5.333e-15 | 1.0 / 1.0 |
| Rook vs GETC2 | 2048 | f64 | 1 | 6588.902 | 215.203 | 30.617× | 1.030e-14 | 1.0 / 1.0 |
| Rook vs GETC2 | 1024 | f64 | 24 | 803.807 | 31.166 | 25.791× † | 5.333e-15 | 24.0 / 7.2 |
| Rook vs GETC2 | 2048 | f64 | 24 | 6840.101 | 221.607 | 30.866× † | 1.030e-14 | 24.0 / 1.0 |
| Complex LU | 1024 | c64 | 1 | 39.356 | 48.033 | 0.819× | 3.360e-14 | 1.0 / 1.0 |
| Complex LU | 2048 | c64 | 1 | 310.438 | 310.323 | 1.000× | 7.523e-14 | 1.0 / 1.0 |
| Complex LU | 4096 | c64 | 1 | 2237.052 | 2224.360 | 1.006× | 1.521e-13 | 1.0 / 1.0 |
| Complex LU | 1024 | c64 | 24 | 12.162 | 30.133 | 0.404× † | 3.378e-14 | 23.7 / 3.6 |
| Complex LU | 2048 | c64 | 24 | 48.318 | 141.116 | 0.342× † | 7.541e-14 | 23.8 / 5.5 |
| Complex LU | 4096 | c64 | 24 | 342.782 | 777.220 | 0.441× † | 1.522e-13 | 24.0 / 7.0 |
| Inverse of complex LU | 1024 | c64 | 1 | 86.560 | 121.370 | 0.713× | 3.147e-15 | 1.0 / 1.0 |
| Inverse of complex LU | 2048 | c64 | 1 | 652.926 | 824.525 | 0.792× | 7.261e-15 | 1.0 / 1.0 |
| Inverse of complex LU | 4096 | c64 | 1 | 5086.936 | 6610.654 | 0.770× | 4.285e-15 | 1.0 / 1.0 |
| Inverse of complex LU | 1024 | c64 | 24 | 27.737 | 59.412 | 0.467× † | 3.022e-15 | 23.4 / 6.0 |
| Inverse of complex LU | 2048 | c64 | 24 | 107.902 | 313.230 | 0.344× † | 7.427e-15 | 24.0 / 10.6 |
| Inverse of complex LU | 4096 | c64 | 24 | 793.700 | 2444.029 | 0.325× † | 4.071e-15 | 24.0 / 11.1 |

### Variability and controls

The full run began and ended with zero logical CPUs above 50% busy in two-second samples. That does not exclude contention during a run. At 2048³ f64 on 24 cores, the full run measured 100.463 ms for OpenBLAS and 20.122 ms for Bismuth. Isolating GEMM gave 29.833 / 20.100 ms. Loading both libraries again gave 29.816 / 20.177 ms. Each repeat used three samples. Both support 1.48×. The table retains the original 4.99× observation.

The eight-core 1024³ f32 throughput varied from 941.87 to 1079.37 GFLOP/s in the final run. To check for a dispatch regression, three more runs compared the parent of the dispatch change (`fb4dce7`) with the final code on the eight- and 24-core suites. The corresponding medians were 1082.99 and 1081.86. At 24 cores, 1024³ f32 medians were 1627.15 and 1613.36. Individual samples fell near 1225 on both builds. Seven of the eight multi-core control medians changed by −0.8% to −0.1%. The last, 2048³ f32 on eight cores, rose 15.4% from a variable baseline. Timing alone does not establish a dispatch benefit or a cause for the swings.

For each of the eight mixed-precision cases, the benchmark reported the median of three timings and validated the third output. All eight final outputs passed and reported no fallback. The largest independently checked solve residual was 7.081 × 10⁻¹⁶ and the largest inverse residual was 1.107 × 10⁻¹⁵. Separate analytic tests near condition numbers 10² and 10¹⁰ both passed the 10⁻¹⁴ requirement, using the double fallback for the harder matrix. For a cost comparison with standalone DGETRI, the reference starts from LU. At 4096 on 24 cores that cost 363.053 ms, compared with 1281.935 ms for the full IR inverse starting from A. The paired full-inverse rows include the reference factorization.

## How to read the measurements

The machine is an Intel Core i9-14900KF with 8 performance cores and 16 efficiency cores. One core means CPU 4. Eight means one hardware thread per P-core. Twenty-four adds all 16 E-cores. Both libraries ran inside the same CPU mask in fresh suite processes. Each OpenBLAS instance was configured by environment and setter, then checked by readback. The nested control deliberately gives OpenBLAS one thread per external caller. Other rows share a thread limit equal to the CPU count.

BLAS used `~/.local/opt/openblas-0.3.34/lib/libopenblas.so.0` (HASWELL, NO_AFFINITY, MAX_THREADS=32). LAPACK used a separate LP64 OpenBLAS 0.3.34 HASWELL build with C-translated LAPACK at `~/.local/opt/openblas-0.3.34-lapack/lib/libopenblas.so`. The original BLAS is unchanged. The solver comparison applies to this build. A different LAPACK implementation, thread scheduler or power limit can change the ranking.

Each time is a median of three consecutive samples after warmup. BLAS samples run for at least 30 ms each. LAPACK samples time one destructive call apiece, restoring inputs outside the timer. Triangular solves include the RHS reset on both sides. Batched timings compare the strided API with a loop of OpenBLAS calls. Nested timings include creation of identical caller groups. Solver inputs are deterministic, with a permuted dominant diagonal for ordinary LU and an unstructured matrix for the pivot search. Inverse from LU and inverse from Cholesky start from identical reference factors. Full inversion includes factorization on both sides. IR includes conversion, all corrections, residual checks and any fallback.

The last column reports process CPU seconds divided by elapsed seconds. On multicore rows only, a dagger marks utilization below 90% of either configured budget. For OpenBLAS in the nested one-thread control the budget is the caller count. A serial loop, uneven work, waiting and unrelated host activity can all lower utilization. Spinning workers can raise it. These are elapsed times on a shared machine, with no attempt to discard slower samples.

## Numerical checks

For BLAS the error is the largest absolute component difference divided by the largest absolute reference component, using absolute error if the reference is all zero. Complex GEMM uses interleaved components. The checks reject nonfinite output and verify the untouched triangle in SYRK. For solvers, both libraries must pass separate reconstruction or residual checks. The table shows Bismuth's result. The raw run prints both.

- LU checks the infinity norm of PA − LU, or PAQ − LU for rook pivoting, divided by the input norm. Cholesky checks A − LLᵀ the same way. The factorization limit is 50 n ε.
- Real solves and inverses check ‖AX − B‖∞ / (‖A‖∞ ‖X‖∞ + ‖B‖∞), with B = I for inverses. Complex inverse checks use ‖A‖∞ ‖X‖∞ in the denominator. The pure double limit is 10⁻¹² √n.
- Mixed precision uses a single-precision LU with up to five double-precision residual corrections. It targets 10⁻¹⁴ and must meet 10⁻¹³ √n or resort to double precision and verify again. IR inversion additionally requires the unscaled infinity norm of I − AX to be below 1. A small backward error does not guarantee small forward error for an ill-conditioned matrix.

## Acceptance decisions

**GEMM** led in 22 of 26 throughput cases. At 2048³ on 24 physical cores, f64 reached 837.11 GFLOP/s against 573.03 and f32 reached 1750.49 against 1140.06. On one core those values were 84.97 against 76.25 and 172.38 against 166.99. The remaining losses were 512³ f32 on one core, both types at 1024³ on eight P-cores, and 2048³ f32 on eight P-cores. The eight-core f64 lead at 2048³ reversed in a separate control. No sweep tag was created. See the [complete throughput log](BENCHLOG.md#final-gemm-throughput-median-of-three-in-gflops).

**Level 3 and concurrency.** Batched work and triangular solves reuse the persistent pool. Symmetric rank updates divide the output triangle into column strips for moderate workloads. GEMM inside a pool job runs on the invoking thread. External products with 2²⁴ ≤ mnk < 2²⁶ fall back to caller-local packing if shared storage is busy. Larger concurrent calls can still queue. The earlier unconditional fallback made eight concurrent 512³ calls slower. Floating-point results can differ in their last bits when the number of columns per worker changes.

**Complex products.** Bismuth uses three real products (3M) to form the real and imaginary parts. The comparison uses the standard OpenBLAS cblas_zgemm and cblas_cgemm entry points. Macrotiles have at most 2048 entries per axis. The three planes per matrix use up to 288 MiB of logical f64 storage per calling thread, plus up to 64 MiB for a long reduction before scaling. Allocator capacity and real GEMM workspace are additional. Range-sensitive products use one continuous scalar sum. A 13-wide forced tiling check and 145 cases per precision across the actual boundary passed against OpenBLAS.

**Solvers.** The accepted LU and Cholesky paths use recursive factorization and blocked updates. Two attempts at overlapping panels for each routine missed the 3% threshold at 4096². LU took 150.090 and 173.032 ms against its 138.935 ms control. Cholesky took 94.946 and 94.670 ms against 96.358 ms. All four experiments were reverted, including the thread reservation helper. These are implementation costs. No hardware limit was established. Complex LU also uses recursive updates.

**Pivoting.** The public `getrf_full_piv` uses rook search and returns both row and column permutations. GETC2 searches the full remaining submatrix. Both are checked by reconstructing PAQ, but only the latter guarantees the global maximum at each step. The speed ratio measures the difference between these algorithms.

## Kernel dispatch and PLEIADES

`src/blis.rs` selects the two entries of `ArchOps` once via `OnceLock`. The process must support AVX2 and FMA to select the accelerated real GEMM backend. The fallback uses the unmodified `reference::gemm` with 512-term partial sums and one column of scratch for long reductions. Each table entry names one specialized driver so kernel constants can be propagated inside the hot loop. The BLIS algorithm and public interfaces stay independent of ISA selection.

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

A future AVX-512 backend can keep the tile dimensions, supply these entries and the direct-six variants, then register two driver specializations with an exact CPU feature check. Keeping the current geometry avoids changing packing, the 96-element edge buffer or solver code. Larger tiles would require revisiting those limits. No AVX-512 kernel or result is claimed here.

## Verification

The locked gate passed on the final code. All 28 default release tests and 22 no-default-feature tests passed. The six locked files and Cargo manifest match the Phase 0 snapshot, and the gate remains mode 555. A separately compiled no-default-feature consumer returned the expected result without a BLAS or LAPACK shared library.

The gate reported zero spills for all six kernel names. A second check covered eight compiled instances, including the two prefetch choices for both narrow kernels. Neither compiler assembly (`cargo asm`) nor final executable disassembly (`objdump`) showed YMM or ZMM transfers to the stack in those kernels. Forced scalar dispatch passed seven correctness and four direct tests plus 96 long-reduction cases. The forced check ran on the same x86-64 host.

## Reproduction on the audited host

The Rust library has no crate dependencies. The verification build uses the two local shared libraries above. Set `BISMUTH_LAPACK_LIB` to an ABI-compatible C LAPACK build if its path differs. The benchmark masks are specific to this machine. Check CPU numbering, affinity and available physical cores before attempting a run elsewhere.

```sh
export OPENBLAS_LIB_DIR="$HOME/.local/opt/openblas-0.3.34/lib"
export BISMUTH_LAPACK_LIB="$HOME/.local/opt/openblas-0.3.34-lapack/lib/libopenblas.so"
export OPENBLAS_NUM_THREADS=1
cargo test --release --locked
cargo test --release --locked --no-default-features
./scripts/gate.sh
cargo run --release --locked --bin bench_dominance
```

For the separate throughput check, run the gate once, retain its `target/gate/bench.log`, then execute `target/release/bench_openblas` twice more under the same conditions. Take each library's per-row median across the three runs. This is the procedure used by the coordinator's `gate_mt.sh`. The two suites use different input and cache policies. Their timings belong to separate comparisons.
