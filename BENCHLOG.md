# BENCHLOG.md: running performance log

Every row is gate-measured: `scripts/gate.sh` step 7, or the same `bench_openblas` binary, on this host
(SPEC.md section 1). Units are GFLOP/s, median; shapes are m x n x k. 1T rows run on CPU 4
(peak 91.2 f64 / 182.4 f32); 24-core peak is 1302.4 / 2604.8 and 8 P-core peak 739.2 / 1478.4.
New rows go at the bottom: `Row N | date | commit | ticket | load avg | rows that changed`.

## Row 0 (OpenBLAS 0.3.34, HASWELL kernels) and Row 1 (bismuth naive `reference.rs`)

Date 2026-12-11. Commit: Phase 0 bootstrap on `main`. Load average 0.60-0.90 during the run.
`openblas_get_config()`: `OpenBLAS 0.3.34 NO_LAPACK NO_LAPACKE NO_AFFINITY HASWELL MAX_THREADS=32`.

| Suite | m x n x k | Type | Thr | Row 0 OpenBLAS | Row 1 naive | naive % of OpenBLAS | OpenBLAS % peak | naive % peak |
|---|---|---|--:|--:|--:|--:|--:|--:|
| Small | 16x16x16 | f64 | 1 | 42.95 | 12.36 | 28.8% | 47.1% | 13.6% |
| Small | 16x16x16 | f32 | 1 | 69.47 | 15.94 | 22.9% | 38.1% | 8.7% |
| Small | 32x32x32 | f64 | 1 | 59.13 | 16.54 | 28.0% | 64.8% | 18.1% |
| Small | 32x32x32 | f32 | 1 | 113.07 | 26.71 | 23.6% | 62.0% | 14.6% |
| Small | 64x64x64 | f64 | 1 | 62.88 | 19.79 | 31.5% | 68.9% | 21.7% |
| Small | 64x64x64 | f32 | 1 | 132.58 | 34.71 | 26.2% | 72.7% | 19.0% |
| Skinny | 4096x16x64 | f64 | 1 | 42.85 | 13.47 | 31.4% | 47.0% | 14.8% |
| Skinny | 4096x16x64 | f32 | 1 | 104.37 | 35.43 | 33.9% | 57.2% | 19.4% |
| Skinny | 16x4096x64 | f64 | 1 | 35.81 | 14.29 | 39.9% | 39.3% | 15.7% |
| Skinny | 16x4096x64 | f32 | 1 | 104.77 | 20.73 | 19.8% | 57.4% | 11.4% |
| Skinny | 1024x32x1024 | f64 | 1 | 54.33 | 13.26 | 24.4% | 59.6% | 14.5% |
| Skinny | 1024x32x1024 | f32 | 1 | 108.13 | 27.16 | 25.1% | 59.3% | 14.9% |
| Large 1T | 512x512x512 | f64 | 1 | 73.63 | 17.44 | 23.7% | 80.7% | 19.1% |
| Large 1T | 512x512x512 | f32 | 1 | 165.84 | 33.79 | 20.4% | 90.9% | 18.5% |
| Large 1T | 1024x1024x1024 | f64 | 1 | 75.52 | 14.51 | 19.2% | 82.8% | 15.9% |
| Large 1T | 1024x1024x1024 | f32 | 1 | 166.50 | 29.27 | 17.6% | 91.3% | 16.0% |
| Large 1T | 2048x2048x2048 | f64 | 1 | 75.98 | 7.59 | 10.0% | 83.3% | 8.3% |
| Large 1T | 2048x2048x2048 | f32 | 1 | 166.37 | 27.48 | 16.5% | 91.2% | 15.1% |
| Large 24 cores | 1024x1024x1024 | f64 | 24 | 530.66 | 16.23 | 3.1% | 40.7% | 1.2% |
| Large 24 cores | 1024x1024x1024 | f32 | 24 | 1113.80 | 32.01 | 2.9% | 42.8% | 1.2% |
| Large 24 cores | 2048x2048x2048 | f64 | 24 | 575.32 | 7.68 | 1.3% | 44.2% | 0.6% |
| Large 24 cores | 2048x2048x2048 | f32 | 24 | 1161.49 | 30.99 | 2.7% | 44.6% | 1.2% |
| Large 8 P-cores | 1024x1024x1024 | f64 | 8 | 554.64 | 16.38 | 3.0% | 75.0% | 2.2% |
| Large 8 P-cores | 1024x1024x1024 | f32 | 8 | 1147.10 | 31.76 | 2.8% | 77.6% | 2.1% |
| Large 8 P-cores | 2048x2048x2048 | f64 | 8 | 487.58* | 7.82 | 1.6% | 66.0% | 1.1% |
| Large 8 P-cores | 2048x2048x2048 | f32 | 8 | 1209.10 | 31.67 | 2.6% | 81.8% | 2.1% |

\* This was an outlier from live-server interference. Three other runs the same day gave 587.2, 588.5 and
587.7 GFLOP/s, so use **~588** as the reference. Multi-thread verdicts need the median of 3 runs
(SPEC.md section 4).

Notes:
- Row 1 is single-threaded, so its multi-thread rows repeat the 1T figure on whichever core the
  scheduler picks.
- Row 1 is the naive `reference.rs` compiled for baseline x86-64; LLVM auto-vectorizes its NN inner
  loop to SSE2 mul+add (no AVX, no FMA).
- Extra peak checks for OpenBLAS DGEMM 2048³: on CPU 12 at 6.0 GHz, 80.20 GFLOP/s (83.5% of 96.0); on
  E-core CPU 16, 30.29 GFLOP/s (86.0% of 35.2).

## Killed hypotheses

(none yet)
