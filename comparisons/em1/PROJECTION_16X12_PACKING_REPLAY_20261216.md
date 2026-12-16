# Adjacent-B projection: conservative packing-inclusive replay

Date: 2026-12-16  
Draft implementation: PR #30 at `06b1f0f7b7d2e3a5ea6cabfd9ff29fd95acaaccf`  
Status: mixed; not accepted as an end-to-end improvement

## Purpose and scope

The prior replay established a repeatable packed-kernel advantage after 3M
reconstruction and complex publication. This control adds:

- source-to-packed conversion for the two A panels;
- source-to-packed conversion for all 134 B panels and both propagator halves;
- the production magnitude and real/imaginary imbalance scans;
- projection, 3M reconstruction and final complex publication.

It intentionally charges the complete B pack to every single IC job. Production
shares that B pack across many IC jobs and operators, so this is a conservative
no-amortization bound, not a model of full-table elapsed time. The control still
excludes task scheduling, exact cancellation repair and all later table stages.

## Correctness

The baseline and adjacent-B pipelines published 51,456 doubles. Every published
output matched bit for bit. All timed checksums matched.

Build:

```
gcc -O3 -march=native -std=c11 -Wall -Wextra -Werror \
  projection_16x12_pack_publish_micro.c -lm \
  -o projection_16x12_pack_publish_micro
```

| artifact | SHA-256 |
|---|---|
| source | `7c749225280efae62899599d62980b414030985f41cf6bdce1b056fdb987c245` |
| binary | `681c0fdcf45b599705719f80552f9c66b66f7899c08925db790d36027ee21eab` |
| 200-pipeline screen | `5e042675c285c92ed228c70e67e0cf9b961fae67461e398f3d3a01c46de714a6` |
| 500-pipeline replay | `cdec00a69c757ebe189daaf6fcdfeba93adb1983dc5c6b4ab6ecbf2a7fc1b41e` |

## Results

Fresh processes were pinned to logical CPUs 0, 1 and 2 and alternated start
order. Speedup is `baseline / candidate - 1`.

### Six-pair, 200-pipeline screen

| CPU | wins | median | worst | best |
|---:|---:|---:|---:|---:|
| 0 | 4/6 | 2.930% | -18.603% | 21.094% |
| 1 | 5/6 | 4.608% | -7.918% | 11.735% |
| 2 | 3/6 | 1.427% | -52.835% | 109.877% |

### Four-pair, 500-pipeline replay

| CPU | wins | median | worst | best |
|---:|---:|---:|---:|---:|
| 0 | 3/4 | 4.796% | -1.692% | 6.137% |
| 1 | 2/4 | 1.936% | -4.406% | 25.594% |
| 2 | 2/4 | 0.905% | -3.279% | 9.843% |

No system settings were changed. Thermal counters and physical-core topology
were unavailable.

## Decision

Do not claim an end-to-end improvement from this control. The medians remain
positive, but the improvement is small once a complete shared B pack is
incorrectly charged to each job, and both runs retain losses. This does not
reject the kernel: the packed projection-plus-publication gate won 18/18, and
production amortizes the B pack across many jobs. It does reject using
kernel-only timing as the PR acceptance result.

Keep PR #30 as an unaccepted draft. Its deciding gate must be the integrated
Rust table path through `bench_openblas`, where packing is charged exactly as
production charges it. Require byte-identical public captures, all
library/cancellation tests, fresh-process parent/candidate alternation, and
memory/error/thermal records. Reject the draft on any correctness failure or
accepted-cell regression.

This is generated-control evidence, not an Em1 result. The original seven Em1
matrix blocks, matched oneMKL/i9, openQCD/deflation, QUDA/GPU, genuine
ensemble, native Arm/Hopper, distributed and full-configuration evidence
remain open.
