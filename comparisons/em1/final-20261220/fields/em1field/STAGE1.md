# Stage 1: quenched qE-like configurations (48x24^3, Wilson plaquette, beta = 5.85)

Ready to use: `stage1/qE_1` and `stage1/qE_2` (openQCD-2.4.3 `export_cnfg` format, 382,205,976 bytes each).

| file | sha256 |
|---|---|
| `stage1/qE_1` | `41d9da5289669f996f429303269e1ecee5c30af7f5456aea0f4184f7e5fd8b95` |
| `stage1/qE_2` | `fa74e708168d93f6462831723e273bf6842081349df00118da1db3ff1d64ae86` |

(also in `stage1/SHA256SUMS`). Both are periodic in all four directions, x0 = time = 48.

## How they were generated

- Program: `hb/hb.c` (written for this task). It is a standalone C/OpenMP Cabibbo-Marinari heat bath over 3 SU(2) subgroups, using Kennedy-Pendleton sampling. Each heat-bath sweep is followed by 4 SU(2)-subgroup overrelaxation sweeps, with checkerboard updates per direction and parity and full reunitarisation after each iteration. RNG: xoshiro256** per OpenMP thread. Build: `gcc -O3 -march=native -fopenmp -std=gnu11 hb.c -lm`.
- One "iteration" = 1 HB sweep + 4 OR sweeps over all 4·V links. **1500 iterations per stream.**
  - qE_1: seed 58501, hot (random SU(3)) start, 8 threads on CPUs 0-7.
  - qE_2: seed 58502, cold (unit) start, 8 threads on CPUs 8-15.
  - Wall time about 1.9-2.8 s/iteration (≈55 min per stream; the two streams ran concurrently).
- Command: `hb 48 24 24 24 5.85 <seed> 1500 4 qE_<n> 250 <hot|cold>`. Logs: `stage1/hb_qE_*.log`, with plaquette, time-space and space-space plaquette, and |Polyakov loop| per iteration. Snapshots `qE_n_it{250,...,1500}` were kept (`qE_n_it1500` is identical to `qE_n`).
- The sanity check of the code at beta = 6.0 on 12^4 (300 iterations, hot start) gave <P> = 0.59377 over iterations 101-300. The literature value is 0.593678(24) on 16^4 (Boyd et al.).

## Format checks

- **openQCD `import_cnfg`** (run via `ms3`, 16 ranks) accepts both files. Its check that the plaquette stored in the header equals the recomputed one passed.
- An independent numpy reader (`tools/checkcnfg.py`) uses the same site and link order as bismuth's `GaugeField::from_openqcd_file`. For both files it reproduces the header plaquette exactly (difference 0.0). Max |U†U − 1| = 1.3e-15 and max |det U − 1| = 1.4e-15; bismuth's tolerance is 1e-10.

## Validation

**Plaquette.** The literature value is Boyd et al., *Thermodynamics of SU(3) lattice gauge theory*, hep-lat/9602007, Table 5: β = 5.85 on 32^4 gives <(1/3)Re tr U_p> = **0.5751226(54)**. The same paper's 16^4 value is 0.575115(33).

| stream | iterations used | mean <P> | binned error (bin 50) |
|---|---|---|---|
| qE_1 | 301-1500 | 0.5751439 | 0.0000092 |
| qE_2 | 301-1500 | 0.5751307 | 0.0000108 |

Both streams reached the plateau within about 60 iterations, from the hot and from the cold side. The first and second halves agree (qE_1: 0.575139 / 0.575149; qE_2: 0.575150 / 0.575111). The two streams combined give 0.575138(7). That is **1.6e-5, about 1.8σ, above the 32^4 literature value**. This is either a statistical fluctuation (the binned errors may still underestimate the autocorrelation) or a small finite-volume or geometry difference between 48x24^3 and 32^4. The single-configuration plaquettes are 0.5748431 (qE_1) and 0.5751383 (qE_2). Their fluctuation, ±2e-4, is set by the volume.

**Wilson flow t0/a^2.** Computed with openQCD `ms3`: RK3, eps = 0.01, flow to t = 3. E is the clover (symmetric field-tensor) definition, E = (1/4) G^a G^a, as in openQCD's `ym_action`. t0 is where t^2 E = 0.3, found by interpolation in steps of 0.02 in t. Analysis: `tools/flow.py`.

| configuration | t0/a^2 | w0/a | Q (t = 3) |
|---|---|---|---|
| **qE_1** (stream 1, iteration 1500) | **1.8632** | 1.3702 | −2.45 |
| **qE_2** (stream 2, iteration 1500) | **1.8044** | 1.3428 | −27.01 |
| stream 1, iteration 1000 | 1.8383 | 1.3622 | −1.80 |
| stream 1, iteration 1250 | 1.8312 | 1.3581 | −0.02 |
| stream 2, iteration 1000 | 1.8699 | 1.3700 | +5.45 |
| stream 2, iteration 1250 | 1.8414 | 1.3646 | +8.36 |

The six values average 1.841 with an RMS spread of 0.024 (1.3% per configuration). The error of the mean is about 0.010, assuming the snapshots 250 iterations apart are independent. The reference value for the group's qE ensemble is **1.844(3)**, so the ensemble mean agrees within 0.3σ.

Taken singly, **qE_1 is 1.0% above and qE_2 is 2.1% below** the reference value. This is the expected single-configuration fluctuation and was not tuned away.

qE_2 has a large topological charge, Q ≈ −27. A rough estimate of the expected spread is σ_Q ≈ 11-12 for this volume at a ≈ 0.12 fm, so Q ≈ −27 is about 2.3σ: unusual but not anomalous.

## Caveats

- These are 2 configurations taken after 1500 HB+4OR iterations. They are not an ensemble. Topology and other slow modes are only as decorrelated as about 1500 updating iterations allow at β = 5.85. This is ample for the plaquette and t0, but autocorrelations of Q are not measured here.
- They are a stand-in for the group's qE ensemble: same action, β, lattice and t0 target. They are not the group's configurations.
