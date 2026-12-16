# Adjacent-B projection: production-shaped packing amortization

Date: 2026-12-16  
Draft implementation: PR #30 at `06b1f0f7b7d2e3a5ea6cabfd9ff29fd95acaaccf`  
Status: accepted generated amortization control; Rust integration still unaccepted

## Question

The conservative no-amortization replay charged the complete packed B bank to
every IC job and reduced the candidate's median advantage to 0.9–4.8%, with
retained losses. Production does not pay that cost per job. At n=800,
`meson_fast` packs B once per column/depth slab and reuses it across:

- 25 IC jobs for each dense operator (`ceil(ceil(400/8)/2) = 25`);
- up to 16 operators in one side's batch.

This control implements that reuse explicitly. It measures one dense operator
(25 jobs) and a six-operator batch (150 jobs). Each job packs its own two A
panels, executes both propagator halves, reconstructs the three real products,
and publishes to a distinct complex-output region. The B source is packed and
range-scanned once per pipeline.

## Correctness and memory

Both shapes were verified before timing:

| case | jobs | published doubles compared | allocated bytes |
|---|---:|---:|---:|
| one operator | 25 | 1,286,400 | 50,207,744 |
| six operators | 150 | 7,718,400 | 165,919,744 |

Every published double matched bit for bit between the retained 16x6 schedule
and adjacent-B 16x12 schedule. Timed checksums also matched exactly.

Build:

```
gcc -O3 -march=native -std=c11 -Wall -Wextra -Werror \
  projection_16x12_amortized_micro.c -lm \
  -o projection_16x12_amortized_micro
```

| artifact | SHA-256 |
|---|---|
| source | `133f35d815a0652f007b26838cae18545f2eb03709b114198c7b8ebfa6f3aeb1` |
| binary | `a16f7af1c6afbe562b55722d4c9c45294d22d3c127a13a02c7104988768b0002` |
| four-pair screen | `01aa5a74a559d82960a23412c75289c11072c7841a431e87b0fe982fbf324ed9` |
| targeted replay | `41bebec419b709414272893535ba253e03b89517fc4fb9acfe4751d5afa7452d` |
| CPU0 long replay | `ae58e6e1a539a35b77a2fdb5983d6794bd6b2850e3f5b401fbf6312faa116588` |

## Four-pair fresh-process screen

Speedup is `baseline / candidate - 1`. Processes alternated start order and
were pinned to logical CPUs 0, 1 and 2.

| operators | CPU | wins | median | worst | best |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 3/4 | 13.476% | -13.544% | 45.047% |
| 1 | 1 | 4/4 | 20.782% | 8.416% | 33.509% |
| 1 | 2 | 4/4 | 15.792% | 8.727% | 27.440% |
| 6 | 0 | 4/4 | 17.834% | 8.843% | 41.477% |
| 6 | 1 | 3/4 | 14.214% | -3.136% | 27.907% |
| 6 | 2 | 4/4 | 29.359% | 6.596% | 42.373% |

The screen won 22/24. Both losses were retained and targeted rather than
discarded.

## Targeted cells

| cell | process length | wins | median | worst | best |
|---|---:|---:|---:|---:|---:|
| CPU0, one operator | 50 pipelines | 5/6 | 17.642% | -4.399% | 71.166% |
| CPU1, six operators | 15 pipelines | 6/6 | 16.069% | 10.805% | 25.174% |
| CPU0, one operator | 100 pipelines | 8/8 | 16.082% | 7.869% | 20.042% |

The only loss that remained after the first targeted pass cleared 8/8 when
process length doubled. No system settings were changed. Thermal counters and
physical-core topology were unavailable.

## Decision

Accept this standalone generated amortization control. It demonstrates that
the adjacent-B advantage survives A/B packing, production scans,
reconstruction, distinct output publication and the actual n=800 B-pack reuse
factor for one- and six-operator cases on this host.

Do **not** accept PR #30 or claim an Em1 improvement yet. This control is a
single-threaded C translation and excludes the Rust task scheduler, exact
cancellation repair, later table stages, public allocation paths and all
original scientific inputs. PR #30 still requires:

1. Rust compilation and the complete library/cancellation test suite;
2. byte-identical n=800, six-table, n=1216 and n=1300 public captures;
3. alternating full-path `bench_openblas` runs against PR #29, including
   allocation, memory, errors and thermal evidence;
4. rejection on any correctness failure or accepted-cell regression.

The original seven Em1 blocks, matched oneMKL/i9, openQCD/deflation,
QUDA/GPU, genuine ensemble, native Arm/Hopper, distributed and
full-configuration evidence remain open.
