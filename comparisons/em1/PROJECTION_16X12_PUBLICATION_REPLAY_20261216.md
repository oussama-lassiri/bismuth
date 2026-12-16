# Adjacent-B projection: recombination and publication replay

Date: 2026-12-16  
Draft implementation: PR #30 at `06b1f0f7b7d2e3a5ea6cabfd9ff29fd95acaaccf`  
Status: accepted standalone generated control; integrated Rust draft still unaccepted

## Closed omission

The earlier n=800 projection microbenchmark ended at the three real product
planes. This replay adds the production 3M reconstruction

```
re = plane0 - plane1
im = plane2 - plane0 - plane1
```

and publishes the resulting complex values to a separate destination. It times
the complete packed projection kernel plus reconstruction and publication for
both propagator halves, 134 B panels, three planes and two A panels.

It still excludes source packing, range/imbalance scans, thread scheduling,
exact cancellation repair and all table stages after projection.

## Correctness

The baseline 16x6 schedule and adjacent-B 16x12 schedule published 51,456
doubles each. Every published output matched bit for bit. All timed process
checksums also matched exactly.

Build:

```
gcc -O3 -march=native -std=c11 -Wall -Wextra -Werror \
  projection_16x12_publish_micro.c -o projection_16x12_publish_micro
```

| artifact | SHA-256 |
|---|---|
| source | `3f145711a14c65e4212411bdbfb4faf120648a6f11789c55519c9f3f4bc9140a` |
| binary | `d17516fb7687afd2bdce4b66ccd0d583ccf1d7b658fe7d4a1e12bbd69905e282` |
| raw replay | `6cf93b9ca085187b6bf7372fcf5e7138ca7897356d4808152598e402ef7c88c4` |

## Fresh-process result

The replay used logical CPUs 0, 1 and 2, six alternating-order pairs per CPU,
and 1,000 full schedules per process. Speedup is
`baseline / candidate - 1`. No system settings were changed.

| CPU | wins | median speedup | worst retained pair | best pair |
|---:|---:|---:|---:|---:|
| 0 | 6/6 | 26.849% | 13.897% | 38.538% |
| 1 | 6/6 | 23.706% | 19.913% | 40.564% |
| 2 | 6/6 | 20.296% | 2.657% | 25.151% |
| **all** | **18/18** | — | **2.657%** | **40.564%** |

The candidate therefore keeps a repeatable advantage after adding the
previously omitted reconstruction and publication work on this generated
n=800 control.

## Decision

Accept this standalone control only. It supports continuing PR #30 but does
not accept the Rust integration or establish an Em1 result. PR #30 still needs
Rust compilation, the complete library/cancellation tests, byte-identical
n=800/six-table/n=1216/n=1300 public captures, and alternating full
`bench_openblas` runs including packing, scans, scheduling, exact repair,
memory, errors and thermal records.

The original seven Em1 matrix blocks and matched oneMKL/i9 data remain absent.
openQCD/deflation, QUDA/GPU, genuine ensemble, native Arm/Hopper, distributed
and full-configuration gaps are unchanged.
