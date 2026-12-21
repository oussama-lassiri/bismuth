# Em1-like N_f = 2 gauge configurations (48x24^3, beta = 5.3, kappa = 0.13270)

Status: **final (2026-12-18 23:15)**. Stream 1 was stopped after production trajectory 36; trajectories 37-38 were added by the cluster-script rehearsal. There is no second N_f = 2 stream; see "What was not done".

## Deliverables

| file | what | sha256 |
|---|---|---|
| **`Em1like_1`** | stream 1 after production trajectory 36 (= `stage2/s1/prod/cnfg/prodn18`) | `542ce645b5d02f42ee40dc915767352f65eb00577b278a926eec32ebaa36a4e4` |
| `stage2/s1/prod/cnfg/prodn1 ... prodn18` | all saved configurations of stream 1, every 2 trajectories (4 MDU); `prodn<k>` is after production trajectory 2k | `stage2/s1/prod/cnfg/SHA256SUMS` |
| `cluster/rehearsal/runs/s1c1/prod/cnfg/s1c1n1` | stream 1 after trajectory 38: the newest configuration, from the cluster-script rehearsal | `dd38ff730c1bf1f7f0d93a73cfad693585ad8e4cec16736c25004ecfa776d8f6` |
| `stage1/qE_1`, `stage1/qE_2` | quenched β = 5.85 configurations (stage 1) | see `STAGE1.md` |
| `Em1like_2` | **not produced** | - |

Earlier copies of `Em1like_1` (checkpoints at 20, 40 and 60 MDU) were overwritten. They are still available as `prodn5`, `prodn10` and `prodn15`.

**Recommended use.** The best-thermalized configurations are **`prodn15 ... prodn18`** (production trajectories 30-36, 60-72 MDU). Their t0/a² is within about 1% of the published value (below). `prodn1 ... prodn10` are still visibly thermalizing in t0 and should not count as Em1-like. Consecutive saved configurations are 4 MDU apart and **strongly autocorrelated**, so they are not independent samples.

**Format.** All files are openQCD-2.4.3 `export_cnfg` format: 4 little-endian int32 lattice sizes (48 24 24 24), 1 double plaquette = Σ_p Re tr U_p/(6V), then the 8 links of every odd point, x3 fastest. qcd1 wrote them. `tools/checkcnfg.py` is an independent numpy reader with the same layout as bismuth `GaugeField::from_openqcd_file`. For `Em1like_1` it reproduces the header plaquette exactly (difference 0.0) and gives max |U†U−1| = 1.3e-15 and max |det U−1| = 1.4e-15; bismuth's tolerance is 1e-10.

## Physics parameters

Checked against arXiv:2205.11564 v2 Sec. III and arXiv:1809.03383 Table 4:

- Lattice T x L^3 = 48 x 24^3, x0 = time (openQCD N0 = 48).
- Gauge action: Wilson plaquette, β = 6/g0² = 5.3 (openQCD `c0 1.0`).
- N_f = 2 degenerate O(a)-improved Wilson-clover quarks: κ = 0.13270 and c_sw = 1.9095187. c_sw is from the Jansen-Sommer formula at g0² = 6/5.3, `isw 0` (traditional SW term); the same c_sw value appears in openQCD's own β = 5.3 example input.
- Boundary conditions: openQCD type 3 = periodic gauge field, **antiperiodic quarks in time** (main/README.global, item 3). θ = 0 0 0, so the quarks are periodic in space. This is what 2205.11564 states for Em1.
- References: 2205.11564 gives t0/a² = 1.8486(7) for the 48x24^3 Em1 ensemble (4080 configurations). 1809.03383 Table 4 gives, for the 64x32^3 periodic ensemble at the same β and κ: am = 0.13873(8), r0/a = 4.270(6), t0/a² = 1.842(3), 2 kMDU, trajectory length 2.0, Hasenbusch-factorised MP-HMC.

## Algorithm (openQCD-2.4.3 `qcd1`)

- Build: fresh copy of `openQCD-2.4.3.tar.gz` (sha256 d7c84e41caea0282dd065bbc62626a0446fae65a1f3530ea1f1a5d75cdfe90de) in `openqcd16/`. `include/global.h` sets NPROC0..3 = 2 2 2 2, local lattice 24x12x12x12, one OpenMP thread per rank. Stock `main/Makefile` flags (`-std=c89 -O -mfpmath=sse -mno-avx -DAVX -DFMA3 -DPM -fopenmp`), gcc 13.3.0, MPICH 4.2.3 (~/.local/opt/mpich). Command: `make -C main GCC=gcc MPI_HOME=$HOME/.local/opt/mpich MPI_INCLUDE=$HOME/.local/opt/mpich/include qcd1 ym1 ms3`. sha256: qcd1 `fe98748a8aa840a47892e5b6b98c0a887d9e2b84f26ee71047930d2e4bc3773b`, ms3 `efb5e70b29e75086ce09133a2e571a0c7d3d3121a1667014754b05e1e1af9dd6`.
- Run: `nice -n 10 mpirun -n 16 taskset -c 0-15 qcd1 -i stage2/s1/prod/prod.in -c therm1n2`, using 16 ranks on the 8 hyperthreaded P-cores (logical CPUs 0-15) of an i9-14900KF. Wrapper: `stage2/run1.sh`. Template: `stage2/Em1like.in.template`.
- Action: one even-odd preconditioned pseudo-fermion with μ = 0 (`ACF_TM1_EO_SDET`). This is the exact two-flavour determinant det(D̂†D̂)·det(1+T_oo)². There is no Hasenbusch splitting, no reweighting and no deflation.
- Integrator: τ = 2.0, 2 levels, both 4th-order Omelyan-Mryglod-Folk (OMF4).
  - Outer level (fermion force): 20 steps, dt = 0.1.
  - Inner level (gauge force): 2 steps per outer step, dt = 0.05.
- Solver: SAP_GCR with SAP blocks 6x6x4x4, nkv 16, nmr 4, ncy 5, nmx 512. Relative residuals: **1e-12 for the action**, **1e-11 for the force**. The force uses a chronological start guess (ncr 3). About 11 GCR iterations per action solve and 11-13 per force solve.
- Seeds (ranlux level 1):
  - κ ramp: 53001 and 53002 (in `stage2/s1/ramp1k1`, `ramp1k2`).
  - Thermalization run `therm1`: 53010.
  - Production `prod`: 53200.
  - Failed attempts: 53000 and 53100.
  - All recorded in `stage2/s1/stream.log` and the `.in` files.
- Measurements: Wilson flow (RK3, eps = 0.02, to t = 2.5) every 2 trajectories, stored in `stage2/s1/prod/dat/prod.ms.dat`. Plaquette, dH and acceptance every trajectory, in `stage2/s1/prod/log/prod.log`.
- **Cost on 16 logical CPUs:** 534-563 s of HMC per trajectory, mean 540 s. That is **about 270 s per MDU**. The Wilson flow adds about 41 s per measurement and the export 0.25 s. Wall clock was about 19 min per 2 trajectories.

## Thermalization path of stream 1, including what went wrong

The stream starts from `stage1/qE_1`: quenched, β = 5.85, plaquette 0.5748, t0/a² = 1.863.

1. **κ = 0.13270 directly** (fermion dt = 1/3): aborted in the first force solve, because SAP_GCR did not converge within 256 iterations. On the smooth quenched field this κ is too close to critical.
2. **κ ramp**, first try (`stage2/tune`, fermion dt = 1/3): every trajectory was rejected with dH ≈ +50…+73. Diagnostics, all starting from qE_1:

   | test | dt | dH |
   |---|---|---|
   | gauge-only HMC at β = 5.3 | 0.5 | 240 |
   | gauge-only HMC at β = 5.3 | 1/6 | 1.5 |
   | gauge-only HMC at β = 5.3 | 1/12 | 0.08 |
   | gauge-only HMC at β = 5.3 | 1/24 | 0.005 |
   | fermion level, κ = 0.1290 | 1/6 | −0.14 |

   So fermion dt = 1/3 is beyond the OMF4 stability limit of this force.
3. **κ ramp redone** with fermion dt = 1/6 and gauge dt = 1/12, 2 trajectories per κ (`ramp1k1`, `ramp1k2`):
   - κ = 0.1300: both trajectories accepted; plaquette 0.5611, then 0.5527; t0/a² = 1.994.
   - κ = 0.1318: both rejected, dH = +2.7 and +2.8.
4. **κ = 0.1327, fermion dt = 1/6:** rejected with dH = +6.1 (`prod_failed_dt6`) and, later, +4.2 (`prod1_failed_ns12`). dt = 1/6 is at the edge of stability for this action.
5. **Thermalization at κ = 0.1327** (`therm1`): τ = 1, fermion dt = 1/12. Four trajectories, all accepted, |dH| < 0.06. Plaquette 0.5478 → 0.5432; t0/a² = 2.020 and 2.006.
6. **Production** (`prod`) from `therm1n2`, with the final integrator above: 36 trajectories = **72 MDU**.

**Total MDU for stream 1:**
- 8 MDU in the κ ramp, at κ < 0.1327; 6 of those 8 MDU came from accepted trajectories.
- 4 MDU at κ = 0.1327 with τ = 1.
- 72 MDU of production.

That is **84 MDU in total, 76 of them at the target κ**. The time spent in rejected test trajectories is not counted.

## Stream 1 production history (from `stage2/s1/prod/log/prod.log`)

| traj | dH | acc | <P> | t0/a² | Q(t = 2.5) |
|---|---|---|---|---|---|
| 1 | −0.021 | 1 | 0.542496 | | |
| 2 | +0.0084 | 0 | 0.542496 | 2.0085 | +14.8 |
| 3 | −0.0071 | 1 | 0.541882 | | |
| 4 | −0.033 | 1 | 0.541513 | 2.0055 | +11.1 |
| 5 | −0.051 | 1 | 0.541377 | | |
| 6 | +0.029 | 1 | 0.540946 | 2.0152 | +1.1 |
| 7 | −0.0078 | 1 | 0.540574 | | |
| 8 | −0.0087 | 1 | 0.540480 | 2.0252 | +2.1 |
| 9 | −0.019 | 1 | 0.540294 | | |
| 10 | +0.0058 | 1 | 0.540341 | 1.9914 | −0.4 |
| 11 | −0.018 | 1 | 0.540410 | | |
| 12 | +0.030 | 1 | 0.540328 | 1.9786 | −8.1 |
| 13 | −0.0009 | 1 | 0.540308 | | |
| 14 | −0.017 | 1 | 0.540127 | 1.9382 | −0.2 |
| 15 | +0.017 | 1 | 0.540004 | | |
| 16 | −0.026 | 1 | 0.539736 | 1.9367 | +10.2 |
| 17 | −0.041 | 1 | 0.539762 | | |
| 18 | +0.027 | 0 | 0.539762 | 1.9318 | +5.9 |
| 19 | −0.022 | 1 | 0.539784 | | |
| 20 | +0.010 | 1 | 0.539692 | 1.9061 | +17.1 |
| 21 | +0.030 | 1 | 0.539587 | | |
| 22 | +0.020 | 1 | 0.539418 | 1.8985 | +1.2 |
| 23 | −0.0075 | 1 | 0.539253 | | |
| 24 | +0.013 | 1 | 0.539525 | 1.9310 | +3.8 |
| 25 | −0.017 | 1 | 0.539807 | | |
| 26 | +0.012 | 1 | 0.539738 | 1.9052 | +10.4 |
| 27 | −0.0023 | 1 | 0.539787 | | |
| 28 | −0.013 | 1 | 0.539747 | 1.8928 | +12.3 |
| 29 | −0.017 | 1 | 0.539684 | | |
| 30 | +0.025 | 1 | 0.539531 | 1.8672 | +2.6 |
| 31 | +0.015 | 1 | 0.539679 | | |
| 32 | −0.020 | 1 | 0.539729 | 1.8710 | +7.1 |
| 33 | −0.0018 | 1 | 0.539522 | | |
| 34 | +0.048 | 1 | 0.539408 | 1.8514 | +2.1 |
| 35 | +0.0013 | 1 | 0.539344 | | |
| 36 | −0.200 | 1 | 0.539385 | 1.8661 | −0.2 |

(<P> = (1/3) Re tr U_p. A rejected trajectory repeats the previous plaquette.)

## Validation

| quantity | stream 1 | reference | verdict |
|---|---|---|---|
| acceptance | 34/36 = 94% (trajectories 21-36: 16/16) | well above 80% | ok |
| <exp(−dH)> | 1.0080(71) over 36 trajectories; 1.009(15) over trajectories 21-36 | 1 | ok, consistent with 1 |
| <dH> | −0.007; typical \|dH\| ≈ 0.01-0.05 | | ok |
| reversibility (`check2` on `prodn18`) | \|dH\| = 3.0e-6 after forward+backward (relative 1.2e-13), max\|ΔU\| = 4.7e-9 | ≪ dH | ok |
| plaquette <P> | 0.53957 over trajectories 21-36 (naive error 4e-5; autocorrelated) | no published Em1 plaquette found | plateau from about trajectory 16 |
| t0/a² (clover E, t²E = 0.3) | **1.866 at the last configuration**. Last 3 measurements (trajectories 32-36): mean 1.863, spread 0.010. Trajectories 22-36: mean 1.885, s.d. 0.026 | **1.8486(7)** (Em1) / 1.842(3) (64x32^3) | last configurations within **+0.9% / +1.3%**; mean over trajectories 22-36 is 2% high; see below |

**What the t0 history shows.**
- t0/a² jumped from the quenched 1.86 to about 2.0 within the first 4 MDU at β = 5.3. It stayed at 2.00-2.03 for the first 8 production trajectories.
- It then fell steadily: 1.99 at trajectory 10, 1.94 at 14, 1.91 at 20, 1.87 at 30, and 1.85-1.87 at trajectories 32-36.
- The plaquette stopped drifting earlier, around trajectory 16 (32 MDU).

This is the expected slow mode of HMC: smoothed observables at flow time ~t0 relax much more slowly than the plaquette, on a scale of tens of MDU here.

**The stream is probably at, or within a few MDU of, equilibrium for t0 at the end, but this is not proven.**
- The last three values (1.871, 1.851, 1.866) scatter around 1.86. That is +0.9% above Em1's 1.8486, about the size of one configuration's fluctuation. For comparison, the quenched configurations at the same t0 scatter by 1.3% per configuration (`STAGE1.md`).
- A plateau over 3 autocorrelated measurements, 4 MDU apart, cannot exclude a residual drift of about 1%.
- Trust t0 only for configurations from `prodn15` on.

**Topology.** Q(t = 2.5) moves freely, between −8 and +17 over 72 MDU, so there is no topology freezing at this coarse lattice spacing. A charge of +17 at trajectory 20 is large: σ_Q is expected to be roughly 10 for this volume. It is not a problem for a solver benchmark.

**PCAC mass.** Not measured. openQCD-2.4.3 has no PCAC program and there was no time to write one. The 64x32^3 reference value is am = 0.13873(8).

## Reversibility (openQCD `devel/update/check2`)

`stage2/revcheck/check2.log`: integrate one τ = 2 trajectory forward with the production integrator, solvers and residuals, starting from `prodn18`; flip the momenta; integrate back. Result:

| quantity | value |
|---|---|
| forward dH | −3.12e-02 |
| \|dH\| after returning | **2.97e-06**, i.e. 1.2e-13 relative to H = 2.450266e+07 |
| max \|U_ij − U'_ij\| | **4.72e-09** |

The integrator is reversible to the level the solver residuals allow (1e-11 for the force with a chronological guess). The backward |dH| is four orders of magnitude below the typical forward dH.

## Rehearsal of the cluster recipe

`cluster/run.sbatch` was run for real on this host (`cluster/rehearsal/`). Only the launcher and binary were replaced, by the 16-rank local ones:

```
LAUNCH="nice -n 10 mpirun -n 16 taskset -c 0-15" QCD1=openqcd16/main/qcd1 \
START=Em1like_1 STREAM=s1c1 SEED=91001 NTR=2 bash run.sbatch
```

The script copied and hashed the start configuration and generated the input. That input is identical to `prod.in` apart from names, paths, ntr and seed. It then ran qcd1, collected the SHA256SUMS and printed the log tail. Output: `cluster/rehearsal/rehearsal_s1c1.out` and `cluster/rehearsal/runs/s1c1/`.

The two trajectories are a legitimate continuation of stream 1, so they count as production trajectories 37-38, with a new seed and a new qcd1 run:

| traj | dH | acc | <P> |
|---|---|---|---|
| 37 | −0.017 | 1 | 0.539542 |
| 38 | −0.043 | 1 | 0.539231 |

- 532 s per trajectory.
- t0/a² after trajectory 38: **1.872**; Q = −9.1.
- Configuration `cluster/rehearsal/runs/s1c1/prod/cnfg/s1c1n1`, sha256 `dd38ff730c1bf1f7f0d93a73cfad693585ad8e4cec16736c25004ecfa776d8f6`. This is the newest stream-1 configuration (76 production MDU). `Em1like_1` was left at `prodn18`, the configuration the reversibility check ran on.

The 64-rank `build.sh` was also run locally (MPICH instead of OpenMPI 5, without the `module` command) and built qcd1 and ms3 for the 8x2x2x2 grid. **Not rehearsed:** `module load`, `srun` binding and the 64-rank run itself, because they need the cluster.

## Tools (in `tools/`)

| tool | what it does |
|---|---|
| `flow.py <ms.dat> 663552 [--table]` | t0/a², w0/a and Q per measurement, from openQCD `ms3` or `qcd1` Wilson-flow data |
| `hmclog.py <qcd1 log> [--skip N]` | per-trajectory table and summary: acceptance, <exp(−dH)>, <P> |
| `checkcnfg.py <cnfg>` | independent export-format check (plaquette, unitarity) |
| `plaqstat.py <hb log>` | heat-bath plaquette statistics |
| `checkpoint.sh 1` | copies the newest config to `Em1like_1` and writes its sha256 |

## How these configurations differ from the group's real Em1 ensemble

- **Thermalization length:** 76 MDU at the target κ (72 MDU with τ = 2), starting from a quenched configuration via a short κ ramp. The group has 4080 configurations from a long run, and their 64x32^3 sister ensemble has 2000 MDU. Long-distance observables (t0, topology) were still relaxing until about 60 MDU into production.
- **Not an ensemble:** one Markov chain. Its saved configurations are 4 MDU apart and autocorrelated, so they are not independent. Effectively 1-2 independent Em1-like configurations.
- **Algorithm:** one pseudo-fermion OMF4 HMC without Hasenbusch factorisation, rather than the group's MP-HMC with Hasenbusch splitting. The target distribution is the same (an exact HMC), so this only affects efficiency and autocorrelations.
- **Software:** openQCD-2.4.3 qcd1. The group used MP-HMC and/or openQCD (1809.03383). Same action, normalisations and boundary conditions.
- **Validation is weaker than for an ensemble:** single-configuration t0 matches to about 1%, the plaquette has plateaued, and the acceptance is 94% with <exp(−dH)> ≈ 1. The PCAC mass, Polyakov loop and spectral quantities were not checked.

## What was not done

- **No second N_f = 2 stream (`Em1like_2`).** At about 270 s/MDU, plus the 40-70 MDU that t0 needs to thermalize from a quenched start, a second stream could not reach equilibrium in the remaining budget. The time went into thermalizing stream 1 properly instead. `cluster/` has a ready recipe for stream 2 from `qE_2` (`RAMP=1`) and for continuing stream 1.
- No PCAC mass and no autocorrelation analysis (the chain is far too short for one).

## Checkpoint log

- 18:24: production trajectory 10 (20 MDU); `Em1like_1` = `prodn5` (sha256 110d625f724b608d575d74f25685fbf4594afe3623e0d8e66a2f413082493c0f). t0/a² ≈ 2.0, 8% high, still thermalizing.
- 19:57: trajectory 20 (40 MDU); `Em1like_1` = `prodn10` (2850f6a0355b3e65d937d079fe9a2ce3a23e79a1e04ca1fbac296e48c252add1). t0/a² falling: 1.906.
- 21:30: trajectory 30 (60 MDU); `Em1like_1` = `prodn15` (65f0b1979c932211a4ec2bb9f8b474c07c4a43ef7c14947998b0a9cfd5a5c4c8). t0/a² = 1.867.
- 23:07: cluster-script rehearsal added trajectories 37-38 (`s1c1n1`; t0/a² = 1.872).
- 22:25: trajectory 36 (72 MDU); final `Em1like_1` = `prodn18` (542ce645b5d02f42ee40dc915767352f65eb00577b278a926eec32ebaa36a4e4). t0/a² = 1.866. The stream was stopped there to leave time for the reversibility check and the cluster rehearsal.
