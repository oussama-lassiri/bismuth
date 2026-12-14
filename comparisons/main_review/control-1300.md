# Raw size-1300 control

## Order 0 main

```text
RESULT what=tables engine=bismuth kind=single n=1300 round=0 tables=1 reps=1 median_ms=7730.369 per_table_ms=7730.369 min_ms=7730.369 samples=[7730.369] vmhwm_mib=1050.5 vmhwm_before_compute_mib=324.2  pool_threads=4
```

## Order 0 combined drafts

```text
RESULT what=tables engine=bismuth kind=single n=1300 round=0 tables=1 reps=1 median_ms=7551.729 per_table_ms=7551.729 min_ms=7551.729 samples=[7551.729] vmhwm_mib=1050.6 vmhwm_before_compute_mib=324.2  pool_threads=4
```

## Order 1 combined drafts

```text
RESULT what=tables engine=bismuth kind=single n=1300 round=1 tables=1 reps=1 median_ms=6509.238 per_table_ms=6509.238 min_ms=6509.238 samples=[6509.238] vmhwm_mib=1050.5 vmhwm_before_compute_mib=324.1  pool_threads=4
```

## Order 1 main

```text
RESULT what=tables engine=bismuth kind=single n=1300 round=1 tables=1 reps=1 median_ms=6461.332 per_table_ms=6461.332 min_ms=6461.332 samples=[6461.332] vmhwm_mib=1050.5 vmhwm_before_compute_mib=324.2  pool_threads=4
```

## Output digests

```text
f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37  results/control1300/0.main.bin
f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37  results/control1300/0.stack.bin
f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37  results/control1300/1.main.bin
f5c51457d71b9022b2b20f809492b336d681c4aa87bc3aa605bb2a0916856c37  results/control1300/1.stack.bin
```
