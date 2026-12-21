# CPU278: new CPU solver, local results, 19 December 2026

**Status.** Measured on PLEIADES on 20 December 2026: `duet` beat openQCD 2.4.3 in all four jobs and all rounds,
at 0.443 (Em1-like), 0.455 (Em1), 0.507 (Light) and 0.513 (Charm) of its time for 32 inputs with setup; per input
after setup Light is 0.680. Record: `../results-final-20261220/RESULTS.md`, section 3. The rest of this file is the
local work from before that run. Locally it beat openQCD in every matched run, by very different margins:

| Where | Bismuth / best openQCD, 32 inputs with setup | after setup |
|---|---:|---:|
| Slow cores, share of a node per core (closest to PLEIADES rates), Light | 0.28 | 0.39 |
| Fast cores, same lattice, Light / Em1 / Charm | 0.21 / 0.18 / 0.28 | 0.28 / 0.17 / 0.22 |
| Full-size field on 8 slow cores, Em1-like, distillation inputs (16 inputs) | 0.56 | 0.70 |

## What was wrong before
- The old solver needed about 750 matrix applications per Light input. The new one needs about 314 at full size.
- Its kernels reached about a fifth of what the processor can do, and its data sat in one of eight memory regions.
- The matrix was built by one core: 4.2 s for a full-size field. Now all cores build it, bit for bit the same: 0.74 s on 8 cores.
- Every application of the old batch operator rescanned the whole lattice on one core. Now each core checks its own sites.
- An index calculation overflowed in debug builds (harmless in release builds). Fixed.
- Not changed: the old region solver still checks answers on at most 8 cores. The new solver replaces it.

## The new solver (`src/dirac/duet`)
A fixed two-term iteration without sums over the lattice, so cores only wait for their neighbours. Eight inputs at
once; four half steps in one pass through memory; every answer checked in double precision on the full equation.

## Matched runs, 48 x 12 x 8 x 16, 8 cores, 32 inputs, medians of 3 rounds (seconds, with all setup)
A core holds 9216 sites, close to 10368 on PLEIADES. On the slow cores openQCD's rates here are within 8% (Light
deflated), 16% (Em1), 26% (Charm) and 31% (Light sap) of those on PLEIADES.

| Case | Bismuth | best openQCD | ratio | after setup |
|---|---:|---:|---:|---:|
| Light | 3.36 | 15.21 (deflated) | 0.21 | 0.28 |
| Em1 | 1.29 | 6.76 (sap3) | 0.18 | 0.17 |
| Charm | 0.67 | 2.44 (sap) | 0.28 | 0.22 |

Fast cores (i9-14900KF, one thread each). On the slow cores: Light 11.8 against 42.3, one round.

## Full-size 48 x 24^3 on 8 slow cores, Em1-like field, distillation inputs, 16 inputs, one round
Bismuth 63.4 s; openQCD 114.2 s (sap, its best in total), 5.52 s per input after a 54 s setup (deflated12) against
3.85 s. Ratio 0.56 in total, 0.70 after setup. Here a core has 8 times the sites it has on PLEIADES, so nothing fits
in the cache: the weak case for this solver, and a warning of what happens if the cache does not help on the cluster.

## Estimate for PLEIADES (a calculation)
Ratio 0.2 to 0.6 with setup. The low end assumes the wave fits in the cache, as on the small lattice; the high end is
the full-size run, where it does not. Memory regions and 64 cores at once have not been tested for speed, only for
correct answers.

## Limits
- "Light" is a mildly conditioned synthetic system. For production light quarks the step count grows and deflation
  may win again.
- Settings come from fields 0x526601 and em1-t30 and from small lattices, including the one used for the matched
  runs above. The cluster race uses other fields.
- None of this has been through `scripts/gate.sh`, and it exceeds the 120-line ticket limit. Merging is the owner's call.
  `release/cpu278.patch` applies to a6025ad.
