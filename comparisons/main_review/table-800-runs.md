# Raw size-800 generated table captures

## Order 0 · main

```text
RESULT what=tables engine=bismuth kind=single n=800 round=0 tables=1 reps=1 median_ms=16904.490 per_table_ms=16904.490 min_ms=16904.490 samples=[16904.490] vmhwm_mib=400.0 vmhwm_before_compute_mib=123.8  pool_threads=4
```

## Order 0 · stack

```text
RESULT what=tables engine=bismuth kind=single n=800 round=0 tables=1 reps=1 median_ms=2550.969 per_table_ms=2550.969 min_ms=2550.969 samples=[2550.969] vmhwm_mib=400.6 vmhwm_before_compute_mib=123.7  pool_threads=4
```

## Order 0 · mkl-inner

```text
RESULT what=tables engine=mkl-inner kind=single n=800 round=0 tables=1 reps=1 median_ms=1194.643 per_table_ms=1194.643 min_ms=1194.643 samples=[1194.643] vmhwm_mib=550.2 vmhwm_before_compute_mib=123.8  vendor="Intel(R) oneAPI Math Kernel Library Version 2026.2-Product Build 20260915 for Intel(R) 64 architecture applications [/workspace/scratch/bffbe9bee78b/audit-deps/mkl/libmkl_rt.so.3]" mode=inner1x24 worker_threads=4 vendor_threads=4
```

## Order 0 · blis-outer

```text
RESULT what=tables engine=blis-outer kind=single n=800 round=0 tables=1 reps=1 median_ms=1927.491 per_table_ms=1927.491 min_ms=1927.491 samples=[1927.491] vmhwm_mib=552.4 vmhwm_before_compute_mib=123.8  vendor="BLIS 2.1 [/workspace/scratch/bffbe9bee78b/audit-deps/vendor/usr/lib/x86_64-linux-gnu/blis-pthread/libblis.so.4]" mode=outer24x1 worker_threads=4 vendor_threads=1
```

## Order 0 · ob-outer

```text
RESULT what=tables engine=ob-outer kind=single n=800 round=0 tables=1 reps=1 median_ms=1052.408 per_table_ms=1052.408 min_ms=1052.408 samples=[1052.408] vmhwm_mib=545.5 vmhwm_before_compute_mib=123.8  vendor="OpenBLAS 0.3.29 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY Cooperlake MAX_THREADS=128 [/workspace/scratch/bffbe9bee78b/audit-deps/vendor/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so.0]" mode=outer24x1 worker_threads=4 vendor_threads=1
```

## Order 1 · ob-outer

```text
RESULT what=tables engine=ob-outer kind=single n=800 round=1 tables=1 reps=1 median_ms=1232.909 per_table_ms=1232.909 min_ms=1232.909 samples=[1232.909] vmhwm_mib=545.5 vmhwm_before_compute_mib=123.8  vendor="OpenBLAS 0.3.29 NO_LAPACKE DYNAMIC_ARCH NO_AFFINITY Cooperlake MAX_THREADS=128 [/workspace/scratch/bffbe9bee78b/audit-deps/vendor/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so.0]" mode=outer24x1 worker_threads=4 vendor_threads=1
```

## Order 1 · blis-outer

```text
RESULT what=tables engine=blis-outer kind=single n=800 round=1 tables=1 reps=1 median_ms=1945.336 per_table_ms=1945.336 min_ms=1945.336 samples=[1945.336] vmhwm_mib=552.5 vmhwm_before_compute_mib=123.8  vendor="BLIS 2.1 [/workspace/scratch/bffbe9bee78b/audit-deps/vendor/usr/lib/x86_64-linux-gnu/blis-pthread/libblis.so.4]" mode=outer24x1 worker_threads=4 vendor_threads=1
```

## Order 1 · mkl-inner

```text
RESULT what=tables engine=mkl-inner kind=single n=800 round=1 tables=1 reps=1 median_ms=1122.062 per_table_ms=1122.062 min_ms=1122.062 samples=[1122.062] vmhwm_mib=550.4 vmhwm_before_compute_mib=123.8  vendor="Intel(R) oneAPI Math Kernel Library Version 2026.2-Product Build 20260915 for Intel(R) 64 architecture applications [/workspace/scratch/bffbe9bee78b/audit-deps/mkl/libmkl_rt.so.3]" mode=inner1x24 worker_threads=4 vendor_threads=4
```

## Order 1 · stack

```text
RESULT what=tables engine=bismuth kind=single n=800 round=1 tables=1 reps=1 median_ms=3125.141 per_table_ms=3125.141 min_ms=3125.141 samples=[3125.141] vmhwm_mib=400.2 vmhwm_before_compute_mib=123.8  pool_threads=4
```

## Order 1 · main

```text
RESULT what=tables engine=bismuth kind=single n=800 round=1 tables=1 reps=1 median_ms=17888.436 per_table_ms=17888.436 min_ms=17888.436 samples=[17888.436] vmhwm_mib=399.8 vmhwm_before_compute_mib=123.8  pool_threads=4
```
