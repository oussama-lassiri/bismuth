# Bismuth against OpenBLAS

**Bismuth was faster in 100 of 110 timed comparisons** on this Core i9-14900KF. OpenBLAS led in 10 and 0 tied at the reported precision. The separate GEMM throughput suite gave Bismuth 23/26. This measures the Rust APIs in `d168407` with the matrices and backends below. It does not establish binary compatibility with BLAS, a universal ranking or results on other processors.

- Bismuth led in **43/49** on one core, **2/2** on eight P-cores and **55/59** on 24 physical cores.
- Removing the two unequal thread budgets and four rook versus complete-pivot comparisons leaves **94/104**. Excluding the eight mixed-precision comparisons as well leaves **90/96**.
- The three full runs gave 99, 99 and 98 wins. Bismuth led all three times on 91 rows. OpenBLAS led all three times on 7. Another 12 changed order or tied at least once. 6 median ratios were within 2% of parity.
- The earlier `93ac04b` implementation, tested once with the same worker-isolation protocol, won 44/110. Bismuth shortened 107 of its own 110 times. The geometric mean of old time divided by new time was 1.531× for Bismuth and 1.007× for the OpenBLAS control. Each row has equal weight. These are separate runs on a shared host.

The [broader comparison](BREADTH.md) separates development results from fresh inputs. On the first 132 extra tests, multiplication wins went from **29/54** to **30/54**. Other wins went from **51/78** to **54/78**. On the fresh tests, Bismuth led in **44/64** multiplications with either library timed first and in **54/78** other calculations. Counts describe the chosen tests on this CPU.

The size of a win matters if a program repeats the same calculation many times. Take two of the fresh double-precision multiplications on 24 cores. Bismuth processed 1.82–1.86 times as much work per second as OpenBLAS at 826 × 275 × 805. OpenBLAS processed 3.98–4.08 times as much as Bismuth at 53 × 176 × 202. These are each library’s strongest leads after taking the smaller of its two margins. The ranges show what happened when we switched the timing order. The examples also differ in how the first input is stored.

### How to interpret the earlier figures

Excluding the eight batch-versus-loop comparisons as well leaves **82 of 88** strict median wins. The batch comparison measured scheduling as well as multiplication. The rook and complete-pivot routines make different pivot choices. Neither ratio estimates a drop-in speedup for an equivalent algorithm.

These are historical records. The current throughput runner restores the original C before switching libraries. The destructive benchmark now rejects discrepancies between any measured output and the warmup before applying the existing residual checks. The adaptive runner also checks that the returned method agrees. Earlier logs establish only the checks in the version that produced them. The [separate comparison runner](comparisons/README.md) includes native batch calls, matched external scheduling and fresh per-sample checks.

### Size of the lead

The win counts include very small differences. The table counts a lead only if one library does at least 5% more work per second. For fresh multiplications it must do so with either library running first. The last column includes smaller differences, ties and changes of winner. The 5% cutoff illustrates the size of the gap. These tests do not establish statistical significance.

| Test group | Cases | Bismuth ahead by ≥5% | OpenBLAS ahead by ≥5% | Remaining cases |
|:--|--:|--:|--:|--:|
| Standard operations | 110 | 84 | 3 | 23 |
| Fresh multiplications | 64 | 38 | 12 | 14 |
| Other fresh calculations | 78 | 47 | 20 | 11 |

### Compared with the previous report

The [earlier measured version](https://github.com/oussama-lassiri/bismuth/tree/5159eb70fbb07148af81638bf7987d2f4086a774) led in 101 of the same 110 cases. Bismuth led in 98 cases in both reports. It gained 2 wins and lost 3. Each report uses three runs on this host. We used the same benchmark code and OpenBLAS build. Across the 110 cases, the geometric mean change in speed was +1.13% for Bismuth and -0.33% for OpenBLAS. These comparisons ran at different times, so processor speed and other activity can contribute to the changes. We [reran both saved versions](BENCHLOG.md#paired-recheck-of-the-slower-cases) for all categories containing a slowdown of at least 5%. That diagnostic is separate from the scores here.

**Two of the five slowdowns reached 5% again.** Both occurred on 24 cores. Bismuth still finished ahead of OpenBLAS in both cases. We ran each executable three times, varied the order and kept all 30 comparisons in the selected categories. Times below are medians in milliseconds. A dagger marks a result with lower than expected CPU use in at least one run.

| Calculation | Size | Previous Bismuth | Current Bismuth | Increase in time | OpenBLAS alongside current |
|:--|--:|--:|--:|--:|--:|
| Solve, f64 LU | 4096 | 81.350 † | 98.990 † | +21.68% | 114.750 |
| Cholesky | 2048 | 5.696 | 6.202 † | +8.88% | 7.873 |

## Choosing an operation

At 4096 on 24 cores, the pure f64 inverse from the original matrix took **231.391 ms** against 530.251 ms for OpenBLAS (2.29×, maximum residual 1.197e-15). If the LU factors already exist, the corresponding inversion step took 150.089 ms. Verified mixed inversion took 553.379 ms, with a maximum checked residual of 1.630e-15. The two full f64 matrix products used to verify an initial inverse and a correction are expensive. For one right-hand side, see the separate adaptive solver below.

### Cases where Bismuth did not lead

- **1 core** · TRSM f32 (1024×1024, 2048×2048, 4096×4096), mixed inverse f64 (2048, 4096), Cholesky f64 (4096).
- **24 cores** · TRSM f32 (4096×4096), mixed inverse f64 (2048, 4096), Cholesky f64 (1024).

## Head-to-head scoreboard

**Speedup = OpenBLAS time / Bismuth time.** Higher than 1 favors Bismuth. The times are separate medians across three runs. Ratios use the times shown. The error column gives the maximum across the three runs. For factorizations, solves and inverses, it reports Bismuth’s residual. We checked each library’s result separately. A dagger marks a low-utilization warning in any run. 33 rows carried a warning. Bismuth led in 69/77 without warnings.

`IR` denotes iterative refinement. Full inversion starts from A. The other inverse rows start from factors already computed. Complex GEMM uses three real products with a range fallback, compared with standard `cblas_zgemm` and `cblas_cgemm`. Rook pivoting and LAPACK GETC2 both permit row and column swaps, but GETC2 searches the full remaining matrix. The nested control budgets OpenBLAS one thread per caller, while Bismuth can use the whole shared pool.

| Operation | Size | Type | Cores | OpenBLAS ms | Bismuth ms | Speedup | Max relative error or residual | CPU use OB / Bi |
|:---|:---|:---|---:|---:|---:|---:|---:|---:|
| GEMM | 2048 | f64 | 1 | 226.484 | 199.433 | 1.1356× | 9.9e-16 | 1.0 / 1.0 |
| GEMM | 2048 | f32 | 1 | 103.242 | 98.130 | 1.0521× | 6.7e-7 | 1.0 / 1.0 |
| GEMM | 2048 | f64 | 8 | 29.576 | 29.327 | 1.0085× | 9.9e-16 | 8.0 / 8.0 |
| GEMM | 2048 | f32 | 8 | 14.339 | 14.183 | 1.0110× | 6.7e-7 | 8.0 / 8.1 |
| GEMM | 2048 | f64 | 24 | 30.026 | 20.089 | 1.4946× | 9.9e-16 | 24.0 / 23.9 |
| GEMM | 2048 | f32 | 24 | 14.854 | 9.488 | 1.5656× | 6.7e-7 | 24.1 / 23.5 |
| Batch | 4096×16³ | f64 | 24 | 1.120 | 0.080 | 14.0000× † | 0.0e0 | 1.0 / 23.6 |
| Batch | 4096×16³ | f32 | 24 | 0.597 | 0.072 | 8.2917× † | 2.1e-7 | 1.0 / 23.1 |
| Batch | 1024×32³ | f64 | 24 | 1.466 | 0.099 | 14.8081× † | 0.0e0 | 1.0 / 23.9 |
| Batch | 1024×32³ | f32 | 24 | 0.680 | 0.056 | 12.1429× † | 2.6e-7 | 1.0 / 23.6 |
| Batch | 256×64³ | f64 | 24 | 2.334 | 0.173 | 13.4913× † | 0.0e0 | 1.0 / 23.9 |
| Batch | 256×64³ | f32 | 24 | 1.076 | 0.087 | 12.3678× † | 4.3e-7 | 1.0 / 23.8 |
| Nested, OB 24 | 8×512³ | f64 | 24 | 19.141 | 3.801 | 5.0358× | 0.0e0 | 23.1 / 22.2 |
| Nested, OB 24 | 16×256³ | f64 | 24 | 13.417 | 1.631 | 8.2262× † | 0.0e0 | 23.1 / 12.8 |
| Nested, OB 1/caller | 8×512³ | f64 | 24 | 10.324 | 3.912 | 2.6391× † | 0.0e0 | 6.8 / 22.1 |
| Nested, OB 1/caller | 16×256³ | f64 | 24 | 1.655 | 1.632 | 1.0141× † | 0.0e0 | 12.8 / 12.6 |
| Complex GEMM | 512 | c64 | 1 | 13.880 | 10.331 | 1.3435× | 1.9e-15 | 1.0 / 1.0 |
| Complex GEMM | 512 | c32 | 1 | 6.770 | 6.159 | 1.0992× | 1.5e-6 | 1.0 / 1.0 |
| Complex GEMM | 1024 | c64 | 1 | 101.277 | 79.884 | 1.2678× | 1.7e-15 | 1.0 / 1.0 |
| Complex GEMM | 1024 | c32 | 1 | 49.015 | 40.198 | 1.2193× | 1.2e-6 | 1.0 / 1.0 |
| Complex GEMM | 2048 | c64 | 1 | 851.106 | 619.029 | 1.3749× | 1.4e-15 | 1.0 / 1.0 |
| Complex GEMM | 2048 | c32 | 1 | 393.432 | 307.885 | 1.2779× | 9.8e-7 | 1.0 / 1.0 |
| Complex GEMM | 512 | c64 | 24 | 1.881 | 1.278 | 1.4718× | 1.9e-15 | 24.1 / 23.6 |
| Complex GEMM | 512 | c32 | 24 | 0.967 | 0.708 | 1.3658× | 1.5e-6 | 24.2 / 23.8 |
| Complex GEMM | 1024 | c64 | 24 | 14.613 | 10.052 | 1.4537× | 1.7e-15 | 24.1 / 24.2 |
| Complex GEMM | 1024 | c32 | 24 | 7.397 | 4.398 | 1.6819× | 1.2e-6 | 23.9 / 24.1 |
| Complex GEMM | 2048 | c64 | 24 | 116.540 | 70.851 | 1.6449× | 1.4e-15 | 24.0 / 23.8 |
| Complex GEMM | 2048 | c32 | 24 | 57.125 | 33.565 | 1.7019× | 9.8e-7 | 23.9 / 23.5 |
| TRSM | 1024 | f64 | 1 | 16.139 | 15.384 | 1.0491× | 4.3e-16 | 1.0 / 1.0 |
| TRSM | 1024 | f32 | 1 | 7.253 | 7.548 | 0.9609× | 2.3e-7 | 1.0 / 1.0 |
| TRSM | 2048 | f64 | 1 | 121.349 | 115.212 | 1.0533× | 8.7e-16 | 1.0 / 1.0 |
| TRSM | 2048 | f32 | 1 | 53.679 | 55.237 | 0.9718× | 4.7e-7 | 1.0 / 1.0 |
| TRSM | 4096 | f64 | 1 | 943.615 | 893.235 | 1.0564× | 1.1e-15 | 1.0 / 1.0 |
| TRSM | 4096 | f32 | 1 | 413.098 | 424.008 | 0.9743× | 4.7e-7 | 1.0 / 1.0 |
| TRSM | 1024 | f64 | 24 | 2.914 | 2.482 | 1.1741× † | 4.3e-16 | 24.2 / 19.1 |
| TRSM | 1024 | f32 | 24 | 1.445 | 1.298 | 1.1133× † | 2.3e-7 | 24.2 / 22.2 |
| TRSM | 2048 | f64 | 24 | 19.102 | 17.113 | 1.1162× † | 8.7e-16 | 24.3 / 16.5 |
| TRSM | 2048 | f32 | 24 | 9.103 | 8.074 | 1.1274× † | 4.7e-7 | 23.9 / 18.8 |
| TRSM | 4096 | f64 | 24 | 134.317 | 113.491 | 1.1835× † | 1.1e-15 | 23.8 / 18.3 |
| TRSM | 4096 | f32 | 24 | 64.366 | 66.518 | 0.9676× † | 4.7e-7 | 24.1 / 19.0 |
| SYRK | 1024 | f64 | 1 | 15.567 | 12.854 | 1.2111× | 1.1e-15 | 1.0 / 1.0 |
| SYRK | 1024 | f32 | 1 | 7.443 | 6.483 | 1.1481× | 7.4e-7 | 1.0 / 1.0 |
| SYRK | 2048 | f64 | 1 | 118.556 | 101.981 | 1.1625× | 7.8e-16 | 1.0 / 1.0 |
| SYRK | 2048 | f32 | 1 | 52.960 | 50.695 | 1.0447× | 6.7e-7 | 1.0 / 1.0 |
| SYRK | 4096 | f64 | 1 | 922.667 | 816.257 | 1.1304× | 9.5e-16 | 1.0 / 1.0 |
| SYRK | 4096 | f32 | 1 | 427.952 | 402.309 | 1.0637× | 5.1e-7 | 1.0 / 1.0 |
| SYRK | 1024 | f64 | 24 | 2.378 | 1.415 | 1.6806× | 1.1e-15 | 23.0 / 23.9 |
| SYRK | 1024 | f32 | 24 | 1.205 | 0.707 | 1.7044× | 7.4e-7 | 22.9 / 24.4 |
| SYRK | 2048 | f64 | 24 | 16.356 | 10.346 | 1.5809× | 7.8e-16 | 22.5 / 24.0 |
| SYRK | 2048 | f32 | 24 | 8.125 | 4.978 | 1.6322× | 6.7e-7 | 23.3 / 24.2 |
| SYRK | 4096 | f64 | 24 | 125.045 | 79.975 | 1.5636× | 9.5e-16 | 23.9 / 23.9 |
| SYRK | 4096 | f32 | 24 | 61.981 | 38.853 | 1.5953× | 5.1e-7 | 24.0 / 23.9 |
| LU | 1024 | f64 | 1 | 11.751 | 11.435 | 1.0276× | 4.718e-16 | 1.0 / 1.0 |
| LU | 2048 | f64 | 1 | 84.729 | 81.959 | 1.0338× | 4.773e-16 | 1.0 / 1.0 |
| LU | 4096 | f64 | 1 | 636.469 | 609.164 | 1.0448× | 7.817e-16 | 1.0 / 1.0 |
| LU | 1024 | f64 | 24 | 3.519 | 2.881 | 1.2215× † | 3.218e-16 | 27.1 / 20.5 |
| LU | 2048 | f64 | 24 | 15.864 | 12.404 | 1.2789× | 4.690e-16 | 24.2 / 22.1 |
| LU | 4096 | f64 | 24 | 102.457 | 77.647 | 1.3195× | 4.743e-16 | 23.9 / 22.1 |
| Solve | 1024 | f64 | 1 | 11.982 | 11.511 | 1.0409× | 3.088e-16 | 1.0 / 1.0 |
| Solve | 2048 | f64 | 1 | 85.346 | 82.073 | 1.0399× | 3.878e-16 | 1.0 / 1.0 |
| Solve IR | 2048 | f64 | 1 | 85.346 | 53.470 | 1.5961× | 7.320e-16 | 1.0 / 1.0 |
| Solve | 4096 | f64 | 1 | 645.686 | 631.153 | 1.0230× | 5.060e-16 | 1.0 / 1.0 |
| Solve IR | 4096 | f64 | 1 | 645.686 | 368.447 | 1.7525× | 7.513e-16 | 1.0 / 1.0 |
| Solve | 1024 | f64 | 24 | 3.882 | 3.148 | 1.2332× † | 3.285e-16 | 24.7 / 20.6 |
| Solve | 2048 | f64 | 24 | 16.701 | 13.451 | 1.2416× † | 3.881e-16 | 24.4 / 21.4 |
| Solve IR | 2048 | f64 | 24 | 16.701 | 10.754 | 1.5530× † | 6.534e-16 | 24.4 / 18.8 |
| Solve | 4096 | f64 | 24 | 113.381 | 101.291 | 1.1194× † | 4.989e-16 | 24.0 / 21.4 |
| Solve IR | 4096 | f64 | 24 | 113.381 | 55.513 | 2.0424× † | 7.081e-16 | 24.0 / 20.3 |
| Inverse of LU | 1024 | f64 | 1 | 25.435 | 22.393 | 1.1358× | 1.115e-15 | 1.0 / 1.0 |
| Inverse of LU | 2048 | f64 | 1 | 186.796 | 161.257 | 1.1584× | 8.745e-16 | 1.0 / 1.0 |
| Inverse of LU | 4096 | f64 | 1 | 1469.521 | 1251.609 | 1.1741× | 1.195e-15 | 1.0 / 1.0 |
| Inverse of LU | 1024 | f64 | 24 | 10.147 | 4.119 | 2.4635× † | 1.187e-15 | 23.6 / 18.7 |
| Inverse of LU | 2048 | f64 | 24 | 52.722 | 21.128 | 2.4954× † | 9.471e-16 | 23.7 / 20.7 |
| Inverse of LU | 4096 | f64 | 24 | 363.733 | 150.089 | 2.4234× † | 1.196e-15 | 24.0 / 20.5 |
| Full inverse | 2048 | f64 | 1 | 270.688 | 242.529 | 1.1161× | 9.048e-16 | 1.0 / 1.0 |
| Full inverse IR | 2048 | f64 | 1 | 270.688 | 671.105 | 0.4033× | 1.417e-15 | 1.0 / 1.0 |
| Full inverse | 4096 | f64 | 1 | 2099.741 | 1876.050 | 1.1192× | 1.128e-15 | 1.0 / 1.0 |
| Full inverse IR | 4096 | f64 | 1 | 2099.741 | 5122.761 | 0.4099× | 1.566e-15 | 1.0 / 1.0 |
| Full inverse | 2048 | f64 | 24 | 69.077 | 32.714 | 2.1115× | 8.718e-16 | 23.9 / 21.7 |
| Full inverse IR | 2048 | f64 | 24 | 69.077 | 90.012 | 0.7674× | 1.413e-15 | 23.9 / 22.1 |
| Full inverse | 4096 | f64 | 24 | 530.251 | 231.391 | 2.2916× † | 1.197e-15 | 24.0 / 20.8 |
| Full inverse IR | 4096 | f64 | 24 | 530.251 | 553.379 | 0.9582× | 1.630e-15 | 24.0 / 23.0 |
| Cholesky | 1024 | f64 | 1 | 5.679 | 5.566 | 1.0203× | 4.678e-16 | 1.0 / 1.0 |
| Cholesky | 2048 | f64 | 1 | 41.810 | 39.557 | 1.0570× | 4.780e-16 | 1.0 / 1.0 |
| Cholesky | 4096 | f64 | 1 | 318.039 | 323.596 | 0.9828× | 4.894e-16 | 1.0 / 1.0 |
| Cholesky | 1024 | f64 | 24 | 1.704 | 1.736 | 0.9816× † | 4.680e-16 | 18.6 / 18.5 |
| Cholesky | 2048 | f64 | 24 | 7.655 | 6.247 | 1.2254× † | 4.788e-16 | 22.5 / 21.6 |
| Cholesky | 4096 | f64 | 24 | 47.357 | 35.925 | 1.3182× | 5.659e-16 | 23.9 / 21.9 |
| Inverse of Cholesky | 1024 | f64 | 1 | 13.491 | 12.500 | 1.0793× | 1.330e-15 | 1.0 / 1.0 |
| Inverse of Cholesky | 2048 | f64 | 1 | 90.503 | 87.191 | 1.0380× | 1.299e-15 | 1.0 / 1.0 |
| Inverse of Cholesky | 4096 | f64 | 1 | 675.026 | 614.794 | 1.0980× | 1.722e-15 | 1.0 / 1.0 |
| Inverse of Cholesky | 1024 | f64 | 24 | 3.601 | 3.330 | 1.0814× † | 1.330e-15 | 26.5 / 13.8 |
| Inverse of Cholesky | 2048 | f64 | 24 | 18.191 | 14.134 | 1.2870× † | 1.299e-15 | 23.7 / 18.6 |
| Inverse of Cholesky | 4096 | f64 | 24 | 110.617 | 96.464 | 1.1467× † | 1.830e-15 | 24.0 / 21.8 |
| Rook vs GETC2 | 1024 | f64 | 1 | 688.185 | 25.770 | 26.7049× | 5.333e-15 | 1.0 / 1.0 |
| Rook vs GETC2 | 2048 | f64 | 1 | 6534.536 | 152.777 | 42.7717× | 1.030e-14 | 1.0 / 1.0 |
| Rook vs GETC2 | 1024 | f64 | 24 | 795.719 | 18.756 | 42.4248× † | 5.333e-15 | 24.0 / 5.7 |
| Rook vs GETC2 | 2048 | f64 | 24 | 7008.744 | 85.082 | 82.3763× † | 1.030e-14 | 24.0 / 5.3 |
| Complex LU | 1024 | c64 | 1 | 39.417 | 38.115 | 1.0342× | 3.360e-14 | 1.0 / 1.0 |
| Complex LU | 2048 | c64 | 1 | 310.093 | 269.322 | 1.1514× | 7.523e-14 | 1.0 / 1.0 |
| Complex LU | 4096 | c64 | 1 | 2238.395 | 1973.591 | 1.1342× | 1.521e-13 | 1.0 / 1.0 |
| Complex LU | 1024 | c64 | 24 | 9.920 | 9.686 | 1.0242× | 3.436e-14 | 24.2 / 22.7 |
| Complex LU | 2048 | c64 | 24 | 48.161 | 48.135 | 1.0005× | 7.444e-14 | 23.9 / 23.0 |
| Complex LU | 4096 | c64 | 24 | 401.528 | 296.132 | 1.3559× | 1.543e-13 | 24.0 / 23.0 |
| Inverse of complex LU | 1024 | c64 | 1 | 86.133 | 80.171 | 1.0744× | 3.150e-15 | 1.0 / 1.0 |
| Inverse of complex LU | 2048 | c64 | 1 | 653.704 | 543.897 | 1.2019× | 7.273e-15 | 1.0 / 1.0 |
| Inverse of complex LU | 4096 | c64 | 1 | 5085.769 | 3955.535 | 1.2857× | 4.361e-15 | 1.0 / 1.0 |
| Inverse of complex LU | 1024 | c64 | 24 | 17.417 | 15.794 | 1.1028× | 3.205e-15 | 23.4 / 22.3 |
| Inverse of complex LU | 2048 | c64 | 24 | 108.233 | 89.150 | 1.2141× † | 7.250e-15 | 23.9 / 21.7 |
| Inverse of complex LU | 4096 | c64 | 24 | 794.868 | 563.841 | 1.4097× | 4.112e-15 | 24.0 / 23.2 |

## Adaptive solve with one right-hand side

These opt-in rows are separate from the 110. Bismuth’s adaptive solver beat OpenBLAS on 12 of 12 medians. Each line uses one system for all four methods. `solve_f64_auto` attempts Jacobi iteration after checking the row permutation and diagonal structure. It verifies the residual and, when needed, checks a shifted symmetric part before returning. It can fall back to the mixed solver, which itself can fall back to f64 LU. The general fixture is dense with a positive diagonal shift. A matrix without suitable structure can take a different path.

Times include the adaptive solver’s allocations and numerical checks. The destructive LAPACK and pure f64 solves receive a reset copy outside the timed interval. Each method’s residual is independently checked. The path shown is from the checked outputs.

| Cores | Family | n | OpenBLAS f64 | Bismuth f64 LU | Verified IR | Adaptive | Path | Adaptive vs OB |
|---:|:---|---:|---:|---:|---:|---:|:---|---:|
| 1 | dominant | 1024 | 11.975 ms, 6.812e-16 | 11.859 ms, 3.088e-16 | 8.063 ms, 6.868e-16 | 2.205 ms, 9.467e-16 | Jacobi × 9 | 5.43× |
| 1 | dominant | 2048 | 85.391 ms, 1.050e-15 | 81.990 ms, 3.878e-16 | 52.545 ms, 7.320e-16 | 12.279 ms, 1.025e-15 | Jacobi × 8 | 6.95× |
| 1 | dominant | 4096 | 641.631 ms, 1.496e-15 | 610.017 ms, 5.060e-16 | 365.792 ms, 7.513e-16 | 63.497 ms, 7.079e-16 | Jacobi × 8 | 10.10× |
| 1 | general | 1024 | 11.542 ms, 1.936e-16 | 11.591 ms, 9.434e-17 | 12.249 ms, 1.554e-16 | 8.852 ms, 1.113e-15 | Jacobi × 26 | 1.30× |
| 1 | general | 2048 | 84.179 ms, 2.010e-16 | 81.589 ms, 9.395e-17 | 80.509 ms, 8.070e-15 | 57.756 ms, 3.164e-16 | Jacobi × 27 | 1.46× |
| 1 | general | 4096 | 637.357 ms, 2.114e-16 | 610.733 ms, 5.524e-17 | 559.088 ms, 1.123e-16 | 377.601 ms, 2.242e-16 | Jacobi × 27 | 1.69× |
| 24 | dominant | 1024 | 4.027 ms, 6.771e-16 | 3.271 ms, 3.285e-16 † | 2.404 ms, 6.423e-16 † | 0.644 ms, 9.467e-16 | Jacobi × 9 | 6.25× |
| 24 | dominant | 2048 | 17.305 ms, 1.050e-15 | 13.159 ms, 3.881e-16 † | 10.814 ms, 6.534e-16 † | 2.056 ms, 1.025e-15 † | Jacobi × 8 | 8.42× |
| 24 | dominant | 4096 | 106.288 ms, 1.526e-15 | 79.413 ms, 4.989e-16 † | 56.109 ms, 7.081e-16 † | 18.333 ms, 7.079e-16 | Jacobi × 8 | 5.80× |
| 24 | general | 1024 | 3.702 ms, 2.044e-16 | 3.421 ms, 1.101e-16 † | 4.172 ms, 6.871e-15 † | 2.737 ms, 1.113e-15 † | Jacobi × 26 | 1.35× |
| 24 | general | 2048 | 17.157 ms, 2.053e-16 | 15.928 ms, 9.568e-17 † | 19.218 ms, 9.154e-15 † | 10.894 ms, 3.164e-16 † | Jacobi × 27 | 1.57× |
| 24 | general | 4096 | 105.022 ms, 2.256e-16 | 90.508 ms, 6.189e-17 † | 97.252 ms, 1.042e-16 † | 83.649 ms, 2.242e-16 † | Jacobi × 27 | 1.26× |

## Checking an inverse from the original matrix

The opt-in `invert_f64_checked` comparison also sits outside the 110. Bismuth led in 0 of 4 on 1 CPU and 4 of 4 on 24 CPUs. The comparator is standard OpenBLAS DGETRF plus DGETRI. OpenBLAS resets its destructive input outside the timer. Independent post-run checks are outside both timers. Bismuth pays for copying the input, allocating its buffers, forming the full f64 residual and making any corrections. On these rows the order of the two inversion timings alternates by matrix family and dimension.

The first input has a cyclically permuted dominant diagonal. The second is a dense random matrix scaled by 1/√n and shifted by 2I. Each block below uses the same original matrix and right-hand side for all methods. GETRI alone starts with identical reference LU factors. The three full inversions use a common OpenBLAS denominator. The two error columns show the largest independently checked residuals across the three runs. An inverse returned by Bismuth’s checked API also has to pass the unscaled test ‖I − AX‖∞ < 1. This API can reject a finite input if an intermediate factor overflows.

1 CPU, 3 runs. Verified mixed outputs using the f64 fallback, 0 of 24.

| Matrix | n | Operation | OpenBLAS ms | Bismuth ms | Speedup | OB max residual | BI max residual |
|---|---:|:---|---:|---:|---:|---:|---:|
| Permuted dominant | 2048 | Solve f64 | 85.352 | 82.096 | 1.040× | 1.05e-15 | 3.878e-16 |
| Permuted dominant | 2048 | Solve mixed IR | 85.352 | 52.848 | 1.615× | 1.05e-15 | 7.32e-16 |
| Permuted dominant | 2048 | GETRI given LU | 186.706 | 160.453 | 1.164× | 8.624e-16 | 8.745e-16 |
| Permuted dominant | 2048 | Inverse f64 from A | 270.187 | 240.836 | 1.122× | 8.624e-16 | 9.048e-16 |
| Permuted dominant | 2048 | Inverse mixed IR from A | 270.187 | 670.058 | 0.403× | 8.624e-16 | 1.417e-15 |
| Permuted dominant | 2048 | Inverse checked f64 from A | 270.187 | 464.147 | 0.582× | 8.624e-16 | 9.048e-16 |
| Permuted dominant | 4096 | Solve f64 | 640.533 | 609.085 | 1.052× | 1.496e-15 | 5.06e-16 |
| Permuted dominant | 4096 | Solve mixed IR | 640.533 | 364.055 | 1.759× | 1.496e-15 | 7.513e-16 |
| Permuted dominant | 4096 | GETRI given LU | 1453.176 | 1226.653 | 1.185× | 1.156e-15 | 1.195e-15 |
| Permuted dominant | 4096 | Inverse f64 from A | 2089.993 | 1818.738 | 1.149× | 1.156e-15 | 1.128e-15 |
| Permuted dominant | 4096 | Inverse mixed IR from A | 2089.993 | 5148.251 | 0.406× | 1.156e-15 | 1.566e-15 |
| Permuted dominant | 4096 | Inverse checked f64 from A | 2089.993 | 3551.243 | 0.589× | 1.156e-15 | 1.128e-15 |
| General dense | 2048 | Solve f64 | 84.043 | 81.653 | 1.029× | 2.01e-16 | 9.395e-17 |
| General dense | 2048 | Solve mixed IR | 84.043 | 79.710 | 1.054× | 2.01e-16 | 8.07e-15 |
| General dense | 2048 | GETRI given LU | 184.602 | 158.562 | 1.164× | 8.663e-17 | 7.763e-17 |
| General dense | 2048 | Inverse f64 from A | 267.661 | 239.104 | 1.119× | 8.663e-17 | 7.808e-17 |
| General dense | 2048 | Inverse mixed IR from A | 267.661 | 674.028 | 0.397× | 8.663e-17 | 4.251e-15 |
| General dense | 2048 | Inverse checked f64 from A | 267.661 | 463.608 | 0.577× | 8.663e-17 | 7.808e-17 |
| General dense | 4096 | Solve f64 | 636.994 | 608.476 | 1.047× | 2.114e-16 | 5.524e-17 |
| General dense | 4096 | Solve mixed IR | 636.994 | 556.262 | 1.145× | 2.114e-16 | 1.123e-16 |
| General dense | 4096 | GETRI given LU | 1445.491 | 1219.510 | 1.185× | 6.453e-17 | 6.934e-17 |
| General dense | 4096 | Inverse f64 from A | 2081.332 | 1808.995 | 1.151× | 6.453e-17 | 6.219e-17 |
| General dense | 4096 | Inverse mixed IR from A | 2081.332 | 5143.776 | 0.405× | 6.453e-17 | 3.543e-15 |
| General dense | 4096 | Inverse checked f64 from A | 2081.332 | 3535.387 | 0.589× | 6.453e-17 | 6.219e-17 |

24 CPUs, 3 runs. Verified mixed outputs using the f64 fallback, 0 of 24. † marks low utilization in any repeat.

| Matrix | n | Operation | OpenBLAS ms | Bismuth ms | Speedup | OB max residual | BI max residual |
|---|---:|:---|---:|---:|---:|---:|---:|
| Permuted dominant | 2048 | Solve f64 † | 17.216 | 13.207 | 1.304× | 1.05e-15 | 3.881e-16 |
| Permuted dominant | 2048 | Solve mixed IR † | 17.216 | 12.982 | 1.326× | 1.05e-15 | 6.534e-16 |
| Permuted dominant | 2048 | GETRI given LU † | 51.879 | 20.885 | 2.484× | 9.579e-16 | 9.471e-16 |
| Permuted dominant | 2048 | Inverse f64 from A † | 69.151 | 32.915 | 2.101× | 9.579e-16 | 8.718e-16 |
| Permuted dominant | 2048 | Inverse mixed IR from A | 69.151 | 97.983 | 0.706× | 9.579e-16 | 1.413e-15 |
| Permuted dominant | 2048 | Inverse checked f64 from A † | 69.151 | 61.932 | 1.117× | 9.579e-16 | 8.718e-16 |
| Permuted dominant | 4096 | Solve f64 † | 107.889 | 81.321 | 1.327× | 1.526e-15 | 4.989e-16 |
| Permuted dominant | 4096 | Solve mixed IR † | 107.889 | 56.035 | 1.925× | 1.526e-15 | 7.081e-16 |
| Permuted dominant | 4096 | GETRI given LU † | 364.973 | 149.014 | 2.449× | 1.172e-15 | 1.196e-15 |
| Permuted dominant | 4096 | Inverse f64 from A † | 465.120 | 229.751 | 2.024× | 1.172e-15 | 1.197e-15 |
| Permuted dominant | 4096 | Inverse mixed IR from A | 465.120 | 557.804 | 0.834× | 1.172e-15 | 1.63e-15 |
| Permuted dominant | 4096 | Inverse checked f64 from A | 465.120 | 404.016 | 1.151× | 1.172e-15 | 1.197e-15 |
| General dense | 2048 | Solve f64 † | 19.208 | 16.171 | 1.188× | 2.053e-16 | 9.568e-17 |
| General dense | 2048 | Solve mixed IR † | 19.208 | 19.483 | 0.986× | 2.053e-16 | 9.154e-15 |
| General dense | 2048 | GETRI given LU † | 47.806 | 20.167 | 2.371× | 1.308e-16 | 1.313e-16 |
| General dense | 2048 | Inverse f64 from A † | 64.987 | 37.436 | 1.736× | 1.308e-16 | 7.815e-17 |
| General dense | 2048 | Inverse mixed IR from A | 64.987 | 97.746 | 0.665× | 1.308e-16 | 4.549e-15 |
| General dense | 2048 | Inverse checked f64 from A † | 64.987 | 62.454 | 1.041× | 1.308e-16 | 7.815e-17 |
| General dense | 4096 | Solve f64 † | 105.170 | 91.264 | 1.152× | 2.256e-16 | 6.189e-17 |
| General dense | 4096 | Solve mixed IR † | 105.170 | 97.414 | 1.080× | 2.256e-16 | 1.042e-16 |
| General dense | 4096 | GETRI given LU † | 420.588 | 145.755 | 2.886× | 1.347e-16 | 1.337e-16 |
| General dense | 4096 | Inverse f64 from A † | 455.959 | 290.939 | 1.567× | 1.347e-16 | 6.539e-17 |
| General dense | 4096 | Inverse mixed IR from A | 455.959 | 555.676 | 0.821× | 1.347e-16 | 4.216e-15 |
| General dense | 4096 | Inverse checked f64 from A † | 455.959 | 405.826 | 1.124× | 1.347e-16 | 6.539e-17 |

## How to read the measurements

The machine is an Intel Core i9-14900KF with 8 performance cores and 16 efficiency cores. One core means CPU 4. Eight means one hardware thread per P-core. Twenty-four adds all 16 E-cores. Both libraries ran inside the same CPU mask in fresh suite processes. Each OpenBLAS instance was configured by environment and setter, then checked by readback. The nested control deliberately gives OpenBLAS one thread per external caller. Other rows share a thread limit equal to the CPU count.

BLAS used `~/.local/opt/openblas-0.3.34/lib/libopenblas.so.0` (HASWELL, NO_AFFINITY, MAX_THREADS=32). LAPACK used a separate LP64 OpenBLAS 0.3.34 HASWELL build with C-translated LAPACK at `~/.local/opt/openblas-0.3.34-lapack/lib/libopenblas.so`. The original BLAS is unchanged. The solver comparison applies to this build. A different LAPACK implementation, thread scheduler or power limit can change the ranking.

Within each run, each time is a median of three consecutive samples after warmup. Before switching libraries the benchmark waits for the worker set to be asleep with unchanged scheduler CPU time across two observations. These waits are outside the timer. BLAS samples run for at least 30 ms each. LAPACK samples time one destructive call apiece, restoring inputs outside the timer. Triangular solves include the RHS reset on both sides. Batched timings compare the strided API with a loop of OpenBLAS calls. Nested timings include creation of identical caller groups. Solver inputs are deterministic, with a permuted dominant diagonal for ordinary LU and an unstructured matrix for the pivot search. Inverse from LU and inverse from Cholesky start from identical reference factors. Full inversion includes factorization on both sides. IR includes conversion, all corrections, residual checks and any fallback.

The last column reports process CPU seconds divided by elapsed seconds. On multicore rows only, a dagger marks utilization below 90% of either configured budget. For OpenBLAS in the nested one-thread control the budget is the caller count. A serial loop, uneven work, waiting and unrelated host activity can all lower utilization. Spinning workers can raise it. These are elapsed times on a shared machine, with no attempt to discard slower samples.

The TRSM suite requests an explicit diagonal whose entries are all +1. Bismuth scans this diagonal before eliding division. The general non-unit case uses direct division. This input choice matters when interpreting small differences.

Clock and power limits can dominate close results. In a separate order-reversal diagnostic, 2048³ f64 on eight P-cores ran at 575 vs 485 GFLOP/s with OpenBLAS first, and 487 vs 565 with Bismuth first. Sampled frequencies dropped on the second library in both examples. This diagnostic is outside the scoreboard. No timing was discarded.

Across the three final full comparisons the Linux package-throttling counter on CPU 0 increased by 5.282, 5.638 and 4.171 seconds respectively. These are whole-run counter deltas. They cannot identify which library or operation was running at the time. The report keeps all outliers.

Six earlier eight-core control runs of the `9bca554` executable showed how close the f32 comparison was. At 1024³ the medians were 1,140.19 GFLOP/s for Bismuth and 1,148.16 for OpenBLAS. At 2048³ they were 1,188.94 and 1,194.79. Bismuth averaged about eight active CPUs in the sampled intervals at both sizes. For five of the six 2048³ Bismuth intervals the average package sensor reading rounded to 100 °C. These measurements describe this host and are separate from the final gate.

### Results sensitive to the run

These 24-core operations changed winners and had the widest speedup ranges among the matched non-IR rows. Each cell gives OpenBLAS / Bismuth in milliseconds. Use the individual runs when a latency outlier matters.

| Operation | Shape | Type | First | Second | Third |
|:---|:---|:---|---:|---:|---:|
| GEMM | 2048³ | f32 | 14.854 / 9.488 | 14.923 / 9.467 | 14.825 / 56.707 |
| GEMM | 2048³ | f64 | 30.000 / 20.089 | 30.026 / 20.059 | 30.037 / 32.869 |

## Numerical checks

For BLAS the error is the largest absolute component difference divided by the largest absolute reference component, using absolute error if the reference is all zero. Complex GEMM uses interleaved components. The checks reject nonfinite output and verify the untouched triangle in SYRK. For solvers, both libraries must pass separate reconstruction or residual checks. The table shows Bismuth's result. The raw run prints both.

- LU checks the infinity norm of PA − LU, or PAQ − LU for rook pivoting, divided by the input norm. Cholesky checks A − LLᵀ the same way. The factorization limit is 50 n ε.
- Real solves and inverses check ‖AX − B‖∞ / (‖A‖∞ ‖X‖∞ + ‖B‖∞), with B = I for inverses. Complex inverse checks use ‖A‖∞ ‖X‖∞ in the denominator. The pure double limit is 10⁻¹² √n.
- Mixed precision uses a single-precision LU with up to five double-precision residual corrections. It targets 10⁻¹⁴ and must meet 10⁻¹³ √n or resort to double precision and verify again. IR inversion additionally requires the unscaled infinity norm of I − AX to be below 1. A small backward error does not guarantee small forward error for an ill-conditioned matrix.

In the eight mixed rows, the final timed output of each three-sample group was verified separately. Across three full runs, 0 of those 24 checked outputs used f64 fallback. The other timed samples do not individually report their path. Floating-point grouping can change last bits, and a residual bound is a backward-error test. Neither exact algebraic rank nor forward accuracy for an ill-conditioned system follows from that bound.

Right-side triangular solves and LU preserve the unsplit width when choosing the reduction order for each worker. In the previous code, a 192 × 256 triangular solve with finite f32 inputs produced 24,576 nonfinite entries with eight workers. The fix restored the finite answer. Both the original and transposed layouts, both real precisions, minimal padding and incomplete tiles were checked. The LU regression also exercises the wide and incomplete Schur updates. These tests cover the reported changes in grouping. They do not guarantee finite answers for every scale of input.

Incomplete matrix products and one-column updates on AVX2 now use the same fused scaling step as full tiles. In the regression, an intermediate product would overflow even though subtracting the original value leaves half the largest finite number. Parallel workers use at most 8 MiB of extra boundary storage per multiplication and use the serial path if more is needed. The last bit can change on ordinary inputs with nonunit scaling.

For the diagonal blocks of a symmetric update, Bismuth first finishes the product before it adds the original output. If a scaled product overflowed, it can retry with the original output included earlier. It keeps every previously finite result. The tests include neighbors for which opposite orders succeed. These changes cover specific cancellation cases. Other calculations can still overflow when an intermediate result is too large.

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

The independent GEMM gate measures throughput. At 2048³ on 24 cores, Bismuth vs OpenBLAS in GFLOP/s was f64 at 848.30 vs 571.81 and f32 at 1781.18 vs 1153.61. On one core it was f64 at 86.09 vs 76.26 and f32 at 174.75 vs 167.04. The throughput rows without a Bismuth lead were Large (8 P-cores) f32 1024×1024×1024, Large (8 P-cores) f64 2048×2048×2048, Large (8 P-cores) f32 2048×2048×2048. The clean-sweep tag was withheld.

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
