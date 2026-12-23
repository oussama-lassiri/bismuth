# Batched Wilson–clover solves for distillation on one GPU

**The Duet solvers, their evaluation against QUDA and openQCD, and what remains before a claim about the Em1 workload**

Oussama Lassiri · Working paper, 20 December 2026, corrected 23 December · Replaces the version of 18 December · Not peer reviewed

## Summary in plain language

Physicists who study charmonium with distillation must solve the same large equation tens of thousands of times for each snapshot of the gluon field. Bismuth is a numerical library that tries to do this faster.

- **What we found on the GPU.** On one NVIDIA A100, Bismuth's solver Duet2 finished a verified batch of 800 solves in about **one third of the time** of the fastest setting we could find of QUDA, the established GPU library. Our goal was less than half. It was met in all three test cases, including one built with the published parameters of the group's Em1 calculation and with real distillation vectors.
- **What we found on CPUs.** On a 64-core node, Bismuth's new CPU solver was faster than the fastest openQCD setting in all four tests and all twelve rounds, taking 44% to 51% of its time. Three days earlier openQCD had been faster.
- **What did not work.** After the race we looked for a much faster solver. The best one measured on the A100 is 15% to 31% faster than Duet2, not several times, and it has not been raced. One idea that helped on our own graphics card made things slower on the A100.
- **What we cannot say yet.** The gauge fields are ours, not the group's. The rivals ran with settings we chose. The group's own programs were not in the scored race: one of them, QUDA-LapH, ran beside it on a different clock. We tested one GPU, one lattice size and one source time per field.

## Abstract

Distillation needs the solution of the Wilson–clover Dirac equation for many right-hand sides on each gauge field. We describe Duet, a batched GPU solver that replaces the inner Krylov iteration by a fixed two-weight polynomial, stores its working vectors in 16-bit precision, and accepts a result only after a double-precision check of the full equation, and Duet2, the same iteration with cheaper kernels. We compared Duet2 with the QUDA library (revision c1224c5) on one NVIDIA A100 with 48 × 24³ fields, 800 right-hand sides per report, and a tolerance of 10⁻¹⁰. One case uses fields generated at the published Em1 parameters with Laplacian eigenvectors as sources; two cases use generated fields at a lighter and a heavier test mass. For each case we screened 21, 13 and 6 QUDA settings on a tuning field, froze the finalists, and timed them on two unseen fields. The largest paired median time ratio, Duet2 over QUDA, was 0.3385 (Em1-like), 0.3390 (Light) and 0.3441 (Charm), against a predeclared target of less than 0.50. Duet2 performs about as many operator applications as QUDA's BiCGStab; each costs about a third. On one 64-core CPU node a new Bismuth solver took 0.44 to 0.51 of the time of the fastest openQCD 2.4.3 setting for 32 inputs, out of two to four settings per job. A solver test after the race found gains of 5% to 21% over Duet2 from leaner arithmetic and 8-bit vectors, far short of the factor a simple cost model had predicted, and a loss from an 8-bit projection. A step that combines both, timed in a second job on the tuning fields, makes a batch 1.26, 1.31 and 1.15 times faster than Duet2's, less than the two gains taken together. The Em1-like fields are our own, from one short Markov chain, and the rivals ran with settings we chose, so the result is not yet a statement about the group's production workload. We list what separates the two.

## 1 · Introduction

### 1.1 Problem

Distillation [1] projects quark fields onto the lowest eigenvectors of the gauge-covariant Laplacian on each time slice. The central objects are perambulators: the Dirac propagator between those eigenvectors. For N_v eigenvectors and four spin components, each source time needs 4N_v solutions of D x = b with the same operator D. The charmonium study that motivates this work uses N_v = 200 on 48 time slices [2, 3], so one gauge configuration needs 4 × 200 × 48 = 38,400 solves. The PhD thesis behind that study states that the perambulators are the majority of its computational cost [4].

### 1.2 Questions

| | Question | Short answer | Section |
|:---|:---|:---|:---|
| Q1 | On one A100, can Bismuth deliver a verified 800-solve report sooner than the strongest QUDA setting we can find? | Yes, in all three cases | 4.2 |
| Q2 | Can it do so in less than half the time? | Yes: 0.34 of QUDA's time. On 18 December: no, 0.53 to 0.54 | 4.2 |
| Q3 | Is Bismuth faster than openQCD on the same CPU cores? | Yes in four tests with 32 inputs. On 17 December: no | 6 |
| Q4 | Is there a solver much faster than Duet2 on the A100? | Not found. Best measured gain: 15% to 31%, in an unscored test | 7 |
| Q5 | Do the GPU results carry over to the group's Em1 calculation? | Tested at the Em1 parameters on our own fields, not on the group's | 2, 9 |

### 1.3 Contributions

1. A batched solver whose inner loop needs no inner products, with an exact residual identity (Section 3.2), and a second engine that lowers its cost per step by more than a third (Section 3.3).
2. A comparison protocol with a frozen roster, unseen fields, paired timing and independent checks of every solution (Section 3.5).
3. A test at the group's parameters: gauge fields generated with the Em1 action, Laplacian eigenvectors as sources, and QUDA-LapH run on the same field (Sections 4.2 and 9).
4. A CPU solver built on the same iteration that beats openQCD on one node (Section 6).
5. A record of the approaches that failed, with numbers, including a cost model that the A100 refuted (Sections 5 and 7).

We make no claim of mathematical novelty. Polynomial and Richardson iterations are classical, and mixed-precision defect correction is standard in this field [5].

### 1.4 Evidence classes

Results in this paper come from tests of different strength. Every results table carries one of these labels.

| Label | Meaning |
|:---|:---|
| **A** | PLEIADES A100. Rivals screened first, finalists frozen, timed on unseen fields |
| **B** | PLEIADES A100. Paired in the same job, but short of class A: an older QUDA setting, a single field, or tuning fields only |
| **C** | PLEIADES CPU nodes, paired on the same node |
| **D** | PLEIADES A100, separate jobs or different clocks. Not a paired comparison |
| **L** | Local workstation (RTX 5080 or i9-14900KF). Development evidence only |
| **E** | Extrapolated from a measurement |

## 2 · The target workload and our distance from it

The table compares the published Em1 calculation with the Em1-like case of our final A100 race. Parameters come from the original papers [2, 3] and the thesis [4]. Two values are derived: c_sw from the Jansen–Sommer formula [6] and m₀ = 1/(2κ) − 4.

| Item | Group's Em1 calculation | Our Em1-like case | Match |
|:---|:---|:---|:---|
| Lattice, time × space | 48 × 24³ | 48 × 24³ | Yes |
| Boundaries | Periodic gauge field, quarks antiperiodic in time | Same | Yes |
| Solves per source time | 800 (200 vectors × 4 spins) | 800 | Yes |
| Gauge action and parameters | Two dynamical heavy quarks, Wilson action, β = 5.3 | Same action and parameters | Yes |
| Gauge fields | The group's ensemble | Three fields from one short Markov chain of our own | **No** |
| Quark mass | κ = 0.13270, so m₀ = −0.2321 (quark mass about half that of charm) | Same | Yes |
| Clover coefficient c_sw | 1.9095 | Same | Yes |
| Source vectors | 200 lowest Laplacian eigenvectors, links smeared with 20 APE steps | Same construction, computed by our code on our fields | Yes |
| Source times | All 48 per configuration | One | **No** |
| Solver and machine | QCDlib calling openQCD's deflated SAP-GCR, on CPUs | QUDA called directly, on one A100 | **No** |
| Solver tolerance | Not published | 10⁻¹⁰ | Unknown |

Three consequences matter for reading the results.

- **Only the Em1-like case speaks to the group's workload.** The two other cases, “Light” and “Charm”, keep the inputs of the 18 December version as a link to the earlier numbers: fields generated without dynamical quarks (β = 5.8, c_sw = 1.769), m₀ = −0.33 and +0.15, and 200 random orthonormal source vectors. Em1 contains no light quarks at all.
- **Same parameters is not the same ensemble.** Our three Em1-like fields come from one short chain and are correlated with each other (Section 9).
- **QUDA is not the group's Em1 solver.** The group's 2026 proceedings credit QUDA-LapH [7], a separate package built on QUDA, for nucleon perambulators on a different ensemble, X252 (128 × 36³, 48 vectors, pion mass about 280 to 290 MeV) [8]. We ran QUDA-LapH beside the race, unscored (Section 9).

## 3 · Methods

### 3.1 Reduced system

Split the lattice into even and odd sites and write A for the site-local clover term and D for the hopping term. Eliminating the odd sites and scaling by the inverse even block gives

    (I − K) y = b,      K = Aₑₑ⁻¹ Dₑₒ Aₒₒ⁻¹ Dₒₑ

One application of K costs two passes over the lattice. All solvers below are compared by how many applications of K they need and how long each takes.

### 3.2 Duet

Duet uses two fixed real weights. With B = aK + (1 − a)I, start from z = b and y = 0 and repeat p times:

    u = B z
    y = y + a z + u
    z = K u

Because (I − K)(aI + B) = I − KB, the residual after p pairs is exactly (KB)ᵖ b in exact arithmetic. The identity needs no assumption about symmetry, the spectrum or the sources.

**It does not guarantee convergence.** For example, an eigenvalue of K at −0.6 is amplified by a factor of 1.92 per pair when a = 2.625. Whether the iteration contracts depends on the operator, so the weights must be rechecked for every new mass and ensemble.

| | Em1-like | Light | Charm |
|:---|---:|---:|---:|
| Weight a | 2.3 | 2.625 | 1.9 |
| Largest number of pairs per correction | 20 | 40 | 6 |
| Corrections per batch, measured | 4 | 5 | 4 |

The values are those of Duet2 in the final race. The weights were chosen on the tuning field of each case.

Three design choices follow from the algebra.

- **No inner products.** BiCGStab needs global sums at every step. Duet needs none inside a correction, because its weights are fixed in advance.
- **Sixteen independent systems at once.** Vectors are stored as site, then spin–colour component, then 16 lanes, so one pass over the gauge links serves 16 right-hand sides. The systems are never mixed.
- **16-bit storage.** Each site and lane carries its own scale factor.

### 3.3 Duet2: the same iteration at a lower cost per step

The version of 18 December reported Duet. It saved 46% against QUDA and missed the half-time target (Section 4.1). Duet2 keeps the iteration and changes how each step is computed.

- **Nested sum.** Every pair adds the same factor (1 + aK) z to the solution. Duet2 applies that factor once at the end of a correction, so the 32-bit running sum of the solution disappears from the inner loop.
- **Cheaper kernels.** Gauge links are stored in full with the boundary signs folded in, a constant factor is folded into the clover block, and the spin projection works on pairs of 16-bit numbers. One pass over the lattice takes about 1,750 to 1,830 machine instructions per site, against about 2,480 to 2,690.
- **Processing order.** The lattice is processed in 1 to 6 blocks along one space direction. Storage is unchanged. The block count is chosen on the tuning field.
- **Shorter check.** The double-precision defect is computed on the full equation with the true odd-site solution, which needs one more pass at the last check instead of four.

On the A100 one application of K for 16 inputs takes 1.768 ms with Duet2 against 2.762 ms with Duet (Section 7.2).

### 3.4 Acceptance

After each group of pairs the solver recomputes the defect in double precision and solves again for the correction. The number of pairs is shortened near the end from the measured defect, but that schedule can never accept a result. A batch is accepted only if the full, unreduced equation satisfies ‖b − Dx‖ / ‖b‖ ≤ 10⁻¹⁰ in double precision for all 16 columns; Duet2 stops at 0.9 of that limit. A correction that gains nothing makes Duet2 fall back to an older Bismuth solver, and the event is counted. No fallback occurred in any batch of the final race.

### 3.5 Comparison protocol

**Unit of work.** One report is 800 solves at source time 24: 200 vectors × 4 spins, in 50 batches of 16, projected onto the 200 vectors at all 48 sink times.

**Clock.** The resident clock starts with the gauge field, operator and vectors already on the GPU. It covers source construction, all solves, projection with the same double-precision cuBLAS code for both sides, and the return of the 491.5 MB table to the host. Multigrid setup, kernel autotuning, one warm-up batch, eigenvector generation, file output and the independent checks are outside for everyone.

**Cases and fields.** Each of the three cases has one tuning field and two unseen fields: `em1-t30`, then `em1-t48` and `em1-t58` for Em1-like; `0x526601`, then `0x527641` and `0x527642` for Light and Charm.

**Selecting the rival.** On the tuning field we timed every setting in the roster on the same four batches, three times each. The roster holds 21 QUDA settings for Em1-like, 13 for Light and 6 for Charm, and 6 Bismuth settings: Duet as raced on 18 December and Duet2 with 1, 2, 3, 4 and 6 blocks. We then froze the fastest Bismuth setting, the two fastest QUDA settings and fixed incumbents from earlier runs. A QUDA setting that fails is dropped and listed; a Bismuth failure on an unseen field loses the case.

**Scoring.** Finalists ran on the two unseen fields, three rounds each, in fresh processes, alternating between the solvers. For each field and rival we take the median of the three same-round time ratios. The score of a case is the largest of these medians, so one weak field or one strong rival decides it. The target, a score below 0.50, was set before any A100 run of this campaign.

**Verification.** Before scoring, every finalist on every unseen field had one untimed audit in which a separate CPU program rebuilt all 800 sources and checked the full equation in double precision. Every scored table was then compared with the audited one, column by column. QUDA is asked for 10⁻¹⁰ and judged by its own residual; in our stricter full-equation check its solutions may reach 1.5 × 10⁻¹⁰. Duet2 must meet 10⁻¹⁰ in the full equation. This difference favours QUDA.

### 3.6 Hardware and software

| | Cluster GPU runs (A, B, D) | Cluster CPU runs (C) | Local runs (L) |
|:---|:---|:---|:---|
| GPU | NVIDIA A100-SXM4-40GB, one per job | None | NVIDIA RTX 5080, 16 GB |
| CPU | 16 cores per job | 2 × AMD EPYC 7452, 64 cores per job | Intel i9-14900KF |
| Rivals | QUDA develop, revision c1224c5 (15 December 2026); QUDA-LapH e74c74b | openQCD 2.4.3 | Same revisions |
| Bismuth | Revision fc75843 plus the experimental solver sources in the kits | Same, with the CPU solver patch | Same |

## 4 · GPU results

### 4.1 Starting point

The first matched A100 tests went against us. With results returned to host memory in the standard layout, Bismuth's earlier solver, Poly8, took 49% longer than QUDA on Charm and 28% longer on Light (experiment GPU266). Moving the data reordering onto the GPU removed most of that overhead. With data already resident on the GPU, Poly8 then beat QUDA's single-precision BiCGStab on Charm by 22% but still lost to its multigrid on Light by 11% (GPU269). Profiling placed 98% of the Light time inside the iteration, so we changed the mathematics. Duet then reached 0.54 and 0.53 of the time of the strongest screened QUDA settings (GPU276, 18 December) and missed the half-time target. Duet2 is the response to that miss.

**Table 1. Complete 800-solve reports on the A100, in order of time. Class B, except the last five rows (class A).**

| Experiment | Mass | Bismuth solver | Time (s) | QUDA setting | Time (s) | Ratio | Time change |
| :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: |
| GPU269 | Light | Poly8 | 129.0 | Multigrid, default | 116.1 | 1.110 | +11.0% |
| GPU269 | Charm | Poly8 | 20.8 | BiCGStab, single | 26.6 | 0.781 | −21.9% |
| GPU273 | Light | Flow | 68.9 | Multigrid, default | 121.1 | 0.569 | −43.1% |
| GPU274 | Light | Duet | 52.9 | Multigrid, default | 117.2 | 0.452 | −54.8% |
| GPU274 | Charm | Duet | 11.2 | BiCGStab, single | 26.6 | 0.419 | −58.1% |
| Charm16 | Charm | Poly8 | 20.8 | BiCGStab, half | 21.3 | 0.978 | −2.2% |
| Charm16 | Charm | Duet | 11.2 | BiCGStab, half | 21.3 | 0.525 | −47.5% |
| GPU276 | Light | Duet | 52.1 | BiCGStab, half | 97.1 | 0.537 | −46.3% |
| GPU276 | Charm | Duet | 11.2 | BiCGStab, half, full links | 21.0 | 0.533 | −46.7% |
| **GPU278** | **Em1-like** | **Duet2** | **16.2** | **Multigrid, 8 inputs, restart 24** | **47.9** | **0.339** | **−66.1%** |
| **GPU278** | **Light** | **Duet2** | **32.3** | **BiCGStab, half, 8 inputs, full links** | **95.3** | **0.339** | **−66.1%** |
| **GPU278** | **Charm** | **Duet2** | **7.2** | **BiCGStab, half, 8 inputs, full links** | **20.9** | **0.344** | **−65.6%** |

Each row divides times from the same job. The rival changes between rows: from GPU276 on, the rows use the strongest settings found by screening, so they replace the earlier, more flattering ones.

### 4.2 Main result: unseen fields, strongest rivals

![Figure 1. Final race. Median time for one 800-solve report on the unseen field that sets the score in each case. Class A.](figures/fig1-final.png)

**Duet2's worst-case ratio is 0.3385 on Em1-like, 0.3390 on Light and 0.3441 on Charm: 66.1%, 66.1% and 65.6% less time than the fastest QUDA finalist.** That corresponds to 2.95, 2.95 and 2.91 times the throughput. All three cases meet the target of less than 0.50. The three rounds of any pair differ by at most 0.0014 in ratio, and repeated runs of one solver on one field by at most 0.32%.

- **The fastest QUDA setting differs by case.** On Em1-like it is multigrid with 8 inputs per batch; on Light and Charm it is half-precision BiCGStab with uncompressed links.
- **One QUDA setting was dropped by the rule fixed in advance.** Multigrid with 16 inputs per batch ran out of memory on the 40 GB card on Em1-like and Light. Its 8-input version ran and was QUDA's best on Em1-like.
- **A pilot on the tuning fields had given** 0.340, 0.329 and 0.347.

In Tables 2 to 4, “half” gives the storage precision of QUDA's inner solver, “full links” means uncompressed gauge links (18 numbers instead of 12), and each batch has 16 inputs unless stated. The last two columns use the median of the paired ratios.

**Table 2. Em1-like, class A.**

| Field | Solver | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) | Duet2 / this | Duet2 saves |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `em1-t48` | **Duet2** (Bismuth) | 16.09 | 16.08 | 16.10 | 16.09 | 1 |  |
| `em1-t48` | Multigrid, 8 inputs, restart 24 | 47.82 | 47.79 | 47.80 | 47.80 | 0.3366 | 66.3% |
| `em1-t48` | BiCGStab, half, full links | 48.76 | 48.74 | 48.76 | 48.76 | 0.3300 | 67.0% |
| `em1-t48` | Multigrid, 4 inputs, restart 24 | 49.60 | 49.61 | 49.66 | 49.61 | 0.3242 | 67.6% |
| `em1-t48` | BiCGStab, half | 49.85 | 49.80 | 49.79 | 49.80 | 0.3230 | 67.7% |
| `em1-t58` | **Duet2** (Bismuth) | 16.23 | 16.23 | 16.24 | 16.23 | 1 |  |
| `em1-t58` | Multigrid, 8 inputs, restart 24 | 47.95 | 47.93 | 47.85 | 47.93 | 0.3385 | 66.1% |
| `em1-t58` | BiCGStab, half, full links | 49.61 | 49.62 | 49.61 | 49.61 | 0.3271 | 67.3% |
| `em1-t58` | Multigrid, 4 inputs, restart 24 | 49.56 | 49.69 | 49.67 | 49.67 | 0.3270 | 67.3% |
| `em1-t58` | BiCGStab, half | 50.81 | 50.76 | 50.80 | 50.80 | 0.3196 | 68.0% |

**Table 3. Light, class A.**

| Field | Solver | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) | Duet2 / this | Duet2 saves |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0x527641` | **Duet2** (Bismuth) | 32.28 | 32.31 | 32.29 | 32.29 | 1 |  |
| `0x527641` | BiCGStab, half, 8 inputs, full links | 95.38 | 95.28 | 95.26 | 95.28 | 0.3390 | 66.1% |
| `0x527641` | BiCGStab, half, full links | 95.59 | 95.64 | 95.53 | 95.59 | 0.3379 | 66.2% |
| `0x527641` | BiCGStab, half | 97.54 | 97.44 | 97.43 | 97.44 | 0.3314 | 66.9% |
| `0x527641` | Multigrid, 4 inputs, restart 24 | 103.54 | 103.33 | 103.40 | 103.40 | 0.3123 | 68.8% |
| `0x527641` | Multigrid, default | 121.42 | 121.40 | 121.39 | 121.40 | 0.2660 | 73.4% |
| `0x527642` | **Duet2** (Bismuth) | 31.99 | 32.02 | 32.01 | 32.01 | 1 |  |
| `0x527642` | BiCGStab, half, full links | 95.19 | 95.14 | 95.14 | 95.14 | 0.3364 | 66.4% |
| `0x527642` | BiCGStab, half, 8 inputs, full links | 95.26 | 95.19 | 95.19 | 95.19 | 0.3363 | 66.4% |
| `0x527642` | BiCGStab, half | 97.53 | 97.43 | 97.41 | 97.43 | 0.3286 | 67.1% |
| `0x527642` | Multigrid, 4 inputs, restart 24 | 107.09 | 106.97 | 107.01 | 107.01 | 0.2991 | 70.1% |
| `0x527642` | Multigrid, default | 125.33 | 125.34 | 125.21 | 125.33 | 0.2555 | 74.5% |

**Table 4. Charm, class A.**

| Field | Solver | Run 1 (s) | Run 2 (s) | Run 3 (s) | Median (s) | Duet2 / this | Duet2 saves |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0x527641` | **Duet2** (Bismuth) | 7.20 | 7.21 | 7.22 | 7.21 | 1 |  |
| `0x527641` | BiCGStab, half, 8 inputs, full links | 20.95 | 21.01 | 20.97 | 20.97 | 0.3436 | 65.6% |
| `0x527641` | BiCGStab, half, full links | 21.10 | 21.08 | 21.12 | 21.10 | 0.3419 | 65.8% |
| `0x527641` | BiCGStab, half, 8 inputs | 21.28 | 21.30 | 21.25 | 21.28 | 0.3386 | 66.1% |
| `0x527641` | BiCGStab, half | 21.30 | 21.34 | 21.29 | 21.30 | 0.3380 | 66.2% |
| `0x527642` | **Duet2** (Bismuth) | 7.22 | 7.19 | 7.19 | 7.19 | 1 |  |
| `0x527642` | BiCGStab, half, 8 inputs, full links | 20.92 | 20.91 | 20.91 | 20.91 | 0.3441 | 65.6% |
| `0x527642` | BiCGStab, half, full links | 20.95 | 20.94 | 20.93 | 20.94 | 0.3437 | 65.6% |
| `0x527642` | BiCGStab, half | 21.19 | 21.18 | 21.18 | 21.18 | 0.3397 | 66.0% |
| `0x527642` | BiCGStab, half, 8 inputs | 21.23 | 21.22 | 21.18 | 21.22 | 0.3396 | 66.0% |

### 4.3 The screen

Figure 2 shows the Em1-like screen, scaled to a full report.

- **Multigrid and BiCGStab are close on Em1-like.** The best multigrid setting took 47.8 s and the best BiCGStab setting 49.2 s. Multigrid needed tuning to get there: with the library's test defaults it took 62.7 s.
- **Precision matters.** Half-precision BiCGStab took 50.1 s, single precision 68.3 s.
- **The gap in the Light roster is closed.** The 18 December version screened one BiCGStab setting on Light and noted that a better one might exist. With seven more, the best is 2.9% faster than that setting (94.5 s against 97.3 s). Multigrid still loses on Light, at 98.9 s or more, which suggests that our Light test is an easy problem.
- **Duet2's block count matters little.** On Em1-like the five block counts span 16.3 to 17.1 s.

![Figure 2. All settings screened on the Em1-like tuning field, with the fastest Duet2 setting. Not shown: multigrid with 16 inputs, which ran out of memory. Class B.](figures/fig3-screen-em1.png)

### 4.4 How the solver improved

![Figure 3. Bismuth solvers on the A100 up to Duet, Light, one batch of 16 from host to host memory. Class B; two experiments, four fields.](figures/fig2-lineage.png)

| Solver | Change from the one before | Inner iteration |
|:---|:---|:---|
| Poly8 | Starting point | BiCGStab on I − K⁸ |
| Crest12 | Stronger filter at similar cost: alternate K with a shifted factor | BiCGStab on I − (KB)⁶ |
| Flow | Drop BiCGStab and iterate the two factors directly | Fixed pairs, no inner products |
| Duet | Same algebra as Flow, new memory layout and one fused update per pair | Fixed pairs, no inner products |
| Duet2 | Same iteration as Duet, cheaper step (Section 3.3) | Fixed pairs, no inner products |

**Table 5. Host-to-host delivery, Light, class B.**

| Solver | Experiment | ms per input, by field | Ratio to QUDA multigrid/16, same job |
| :--- | :--- | ---: | ---: |
| Poly8 | GPU274 | 179.0 / 171.8 | 1.155 / 1.036 |
| Crest12 | GPU273 | 124.3 / 121.9 | 0.759 / 0.753 |
| Flow | GPU273 | 96.8 / 95.9 | 0.598 / 0.592 |
| Flow | GPU274 | 99.8 / 95.9 | 0.637 / 0.580 |
| **Duet** | GPU274 | 75.7 / 76.3 | 0.494 / 0.460 |
| QUDA multigrid, 16 inputs | GPU273 | 163.7 / 162.0 | 1 |
| QUDA multigrid, 16 inputs | GPU274 | 154.9 / 165.8 | 1 |

Flow and Duet run the same algebra, so most of their difference comes from the implementation: Duet took 0.764 / 0.797 of Flow's time on the two fields. These ratios use QUDA's default multigrid and should not be read as ratios to the strongest rival.

**Table 6. Duet and Duet2 in the same job on the tuning fields, scaled to a full report. Class B.**

| Case | Seconds, Duet → Duet2 | Duet2 / Duet | K per batch, Duet → Duet2 |
|:---|---:|---:|---:|
| Em1-like | 26.3 → 16.3 | 0.618 | 150 → 144 |
| Light | 51.7 → 31.4 | 0.608 | 334 → 314 |
| Charm | 11.1 → 7.2 | 0.644 | 45 → 40 |

Duet2 takes 0.61 to 0.64 of Duet's time. A few percent come from fewer applications of K; the rest is the cheaper step.

### 4.5 Where the gain comes from

**Table 7. Work and cost per batch of 16, class A, means over both unseen fields. The QUDA row is the fastest BiCGStab finalist of each case.**

| Case | Solver | K applications per batch | ms per batch | ms per application |
| :--- | :--- | ---: | ---: | ---: |
| Em1-like | **Duet2** (Bismuth) | 143 | 323 | 2.27 |
| Em1-like | BiCGStab, half, full links | 148 | 984 | 6.64 |
| Light | **Duet2** (Bismuth) | 319 | 643 | 2.01 |
| Light | BiCGStab, half, 8 inputs, full links | 319 | 1905 | 5.97 |
| Charm | **Duet2** (Bismuth) | 40 | 144 | 3.60 |
| Charm | BiCGStab, half, 8 inputs, full links | 44 | 419 | 9.52 |

A BiCGStab iteration counts as two applications of K. The last column is total report time divided by applications, so it includes vector updates, inner products, checks and projection.

**Duet2 does not reduce the number of operator applications. Each one costs 2.9 (Em1-like), 3.0 (Light) and 2.6 (Charm) times less.** We have not measured how much of this comes from the missing inner products, the memory layout and the kernels separately.

An unscored breakdown job gives the split of one Duet2 batch (class B). On Em1-like, 241 ms are the iteration itself, 36 ms the double-precision checks, 22 ms the start and the end of the solve, and about 26 ms sources and projection. On Charm the iteration is only 63 ms of a 143 ms batch, so the fixed parts dominate there.

### 4.6 Correctness

- **Independent residuals.** All 25,600 solutions in the 32 audits of the final race were recomputed on the CPU. Duet2's worst residual was 7.7 × 10⁻¹¹ (Em1-like), 6.7 × 10⁻¹¹ (Light) and 2.7 × 10⁻¹¹ (Charm), against a limit of 10⁻¹⁰. QUDA's worst was 1.14 × 10⁻¹⁰, with BiCGStab on Em1-like, inside the 1.5 × 10⁻¹⁰ it is allowed in this check.
- **Timed rounds.** The 96 timed rounds are not recomputed on the CPU. Each is tied to its audit through the 800 × 800 table, which came out identical to the audited one in every round.
- **Same answers.** The tables of Duet2 and of every QUDA finalist agree to 3.5 × 10⁻¹⁰ in 586 comparisons, against a limit of 10⁻⁸.
- **Earlier runs.** All 14,400 solutions in the 18 audits of GPU276 passed the same check, with a worst value of 7.58 × 10⁻¹¹, and a further 4,224 in GPU273 and GPU274, with a worst value of 7.61 × 10⁻¹¹.
- **Agreement with an independent program.** QUDA-LapH, which has its own source construction, conventions and projection, reproduced Bismuth's perambulators on a 32 × 16³ field at the Charm mass. The largest relative column error was 5.3 × 10⁻¹² with multigrid and 3.8 × 10⁻¹¹ over all solvers tested (class L). The same comparison did not run on the cluster (Section 9).

## 5 · Approaches that did not work

| Idea | Compared with | Outcome | Class |
|:---|:---|:---|:---:|
| **Ellipse-fitted Chebyshev filter**, degree 12 | Pair12, a forerunner of Crest12 | 60 to 64 filter applications against 40 to 42, and 39% more time in its better form | L |
| **Recycling a 64-vector subspace** between batches | Pair12 | All 48 columns missed 10⁻¹⁰ within the 20-step limit. Projection and related work alone cost 335 to 391 ms per input, about three times a complete solve | L |
| **Replay**: learn a polynomial from one solve and reuse it | Duet | 4% less time on a small local lattice. At full size, 27% more time on Light and 3% more on Charm with learning included; no variant saved the required 10% even without it | L, B |
| **A better polynomial or a Krylov method** in place of Duet2's fixed weights | Duet2, Em1-like | The best polynomial of any kind needs about 133 applications of K where Duet2 needs 144. At most 8% of the steps can be saved this way | L |
| **Removing the slow error components** with a coarse space | Duet2, Em1-like | The 200 distillation vectors hold only 41% of the leftover error; block-local bases capture 66% to 71%. QUDA's multigrid, the strongest solver of this kind, took three times Duet2's time in the race | L, A |
| **8-bit projection** in place of the double-precision one | Comet with the double-precision projection | Faster on the local card. On the A100 the rest of the batch grew from 26 to 59 ms, and on Charm the batch became slower than Duet2's | L, B |
| **Predicting A100 time from the count of floating-point instructions** | Measurement | The lean step has 62% fewer such instructions and took 14% less time | B |

The last four rows are described in Section 7.

**Replay in detail.** A single BiCGStab or GMRES solve on one input supplies polynomial coefficients that are then applied to all 16 inputs. We tested 17 combinations of teacher and check interval at each mass, with a bar set in advance: at least 10% less time than Duet when the learned polynomial is reused. None passed. The best were 0.932 on Light and 0.919 on Charm.

**Table 8. Selected Replay variants on the A100, reuse on a new time slice, class B. K is the number of operator applications on the reuse batch.**

| Teacher | Light: learning (s) | Light: K | Light: time / Duet | Charm: learning (s) | Charm: K | Charm: time / Duet |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original rule: teach on the largest input | 0.84 | 463 | 1.149 | 0.10 | 45 | 0.983 |
| Teach on the lowest Laplacian mode | 0.83 | 416 | 1.078 | 0.10 | 45 | 0.928 |
| Teach on a random input | 0.73 | 412 | 1.050 | 0.10 | 43 | 0.919 |
| Random input, long stretches between checks | 0.73 | 395 | 1.025 | 0.10 | 85 | 1.173 |
| Lowest mode, frequent checks | 0.83 | 374 | 1.138 | 0.10 | 53 | 0.962 |
| GMRES teacher on the lowest mode | 11.16 | 331 | 0.932 | 0.45 | 83 | 1.185 |

A GMRES teacher produced the only Light polynomial that beat Duet, by 7%, but learning it took over 11 s, a fifth of a full report. More frequent checking reduced the number of operator applications and increased the time. Choosing the lowest Laplacian mode as teacher was better than the original rule, but a random input did equally well.

## 6 · CPU results

**On one 64-core PLEIADES node, Bismuth's new CPU solver was faster than the fastest openQCD 2.4.3 setting in all four jobs and all twelve rounds** (Table 9). Both programs solve the same 32 inputs to 10⁻¹⁰ of the full equation on a 48 × 24³ field, three rounds in alternating order. The rule fixed before the run was that Bismuth must be faster than the fastest openQCD setting in every round. Four settings took part: two SAP-GCR settings without deflation (`sap` with 5 cycles, `sap3` with 3) and two with deflation (`deflated` with 20 vectors, `deflated12` with 12). Only the Em1-like job ran all four. The other jobs ran those that had been competitive in our earlier runs, as Table 9 lists. Every Bismuth answer was recomputed by openQCD and every openQCD answer by Bismuth's reference operator; the worst error was 9.98 × 10⁻¹¹.

**Table 9. CPU solves of 32 inputs, class C. Ratios are Bismuth over the fastest openQCD setting on the same node; below 1 favours Bismuth. The bracket gives the range over the three rounds.**

| Job | openQCD settings run | Bismuth (s) | Fastest openQCD (s) | Its setting | Ratio with setup | Ratio per input after setup |
|:---|:---|---:|---:|:---|---:|---:|
| Em1-like field, distillation inputs | all four | 8.82 | 19.88 | `sap` | 0.443 [0.442, 0.449] | 0.428 |
| Generated field, Em1 mass | `sap`, `sap3`, `deflated12` | 8.10 | 17.82 | `sap3` | 0.455 [0.454, 0.458] | 0.438 |
| Light | `sap`, `deflated` | 19.68 | 38.84 | `deflated` | 0.507 [0.491, 0.511] | 0.680 |
| Charm | `sap`, `sap3` | 3.46 | 6.75 | `sap` | 0.513 [0.512, 0.515] | 0.468 |

- **This reverses the result of 17 December.** On the same Light field and inputs, the best Bismuth method then took 42.37 s against 38.52 s for openQCD (ratio 1.10, and 1.48 per input after setup). openQCD's time is unchanged at 38.84 s; Bismuth's went from 42.37 s to 19.68 s.
- **What changed.** The new solver uses Duet's iteration on the CPU: a fixed two-term recurrence without sums over the lattice, so the cores only wait for their neighbours. It solves eight inputs at once and does four half steps in one pass through memory. The old solver needed about 750 operator applications per Light input; the new one needs about 314.
- **Not half the time everywhere.** The ratio with setup is below 0.50 only in the two Em1 jobs.
- **Long runs on Light are closer.** The 32-input figure charges openQCD's 10.4 s deflation setup once. Per input after setup Bismuth needs 0.606 s against 0.890 s. For 800 inputs Bismuth would be about 1.5 times faster on Light, not 2 (class E). In the other three jobs the long-run ratio is better than the 32-input one.
- **A lead, not a result.** A variant that runs the 64 cores as two teams of 32 was faster again in every job (0.356 to 0.433 with setup). It was declared a learning variant before the run and uses 14.6 GiB of memory against 7.8 GiB.

A GPU against a CPU is not a software comparison, so we do not divide the times of Section 4 by those of this section.

**Small lattices and the local card misled us in both directions.** Local tests ranked the solvers differently from the cluster, or exaggerated the gain.

**Table 10. The same comparison locally and on the cluster. Local lattices are 16 × 8³ or 48 × 12 × 8 × 16 on the CPU and 32 × 16³ on the GPU unless stated; cluster runs are 48 × 24³.**

| Comparison | Local ratio (L) | Full-size cluster ratio |
|:---|---:|---:|
| CPU Light, 17 December: two-level Bismuth solver / deflated openQCD | 0.62 to 0.65 | 1.28 (C) |
| CPU Light, 20 December: new solver / fastest openQCD | 0.21 | 0.51 (C) |
| GPU Light: Duet / QUDA default multigrid | 0.256 | 0.44 to 0.45 (A, B) |
| GPU Charm: Duet / QUDA BiCGStab, half | 0.429 | 0.52 to 0.53 (A, B) |
| GPU, one step at 48 × 24³: Comet / Duet2 | 0.63 | 0.81 (B) |
| GPU Em1-like at 48 × 24³, complete report or batch: Comet with 8-bit projection / Duet2 | 0.47 | 0.95 (B) |

We therefore treat local results only as a filter for what to run on the cluster.

## 7 · After the race: is there a much faster solver?

After the race we asked whether another method could beat Duet2 by a large factor on the Em1-like case. The answer so far is no. This section is research, not a scored result.

### 7.1 The number of steps is close to its limit

A solver of this kind applies a polynomial in K. Full GMRES without restart gives the smallest residual any polynomial of a given degree can reach. We ran it in double precision on the CPU with the real field `em1-t30` and real input vectors (class L). The best possible decay is 0.173 to 0.174 per application of K; Duet2 reaches 0.160 to 0.166. Reaching 10⁻¹⁰ needs about 133 applications at best and 144 with Duet2. On Light the figures are about 300 and 314, on Charm 39 and 40.

Fewer steps therefore need a different operator, that is, a preconditioner beyond the even–odd reduction. Three tests of that idea were negative on Em1-like (Section 5). The quark is heavy enough that the plain polynomial is already near the right tool. A lighter quark is different, and we expect multigrid to gain there.

### 7.2 The cost per step: a test on the A100

What remains is the cost of one step. Three candidates were built and timed beside Duet2 in one job on one A100 (job 23720926).

- **Duet3** is Duet2 with leaner arithmetic: all products and sums on pairs of 16-bit numbers, 62% fewer floating-point instructions per site.
- **Comet** stores the working vectors in 8 bits per number with one scale per site and lane, so less data moves through memory. It came from a parallel line of work.
- **Comet with an 8-bit projection** also replaces the double-precision projection onto the distillation vectors.

Each solver ran on the tuning field of each case, on four batches timed three times, and every answer was checked on the CPU. All 21 runs passed; the worst residual was 8.6 × 10⁻¹¹. Duet2's times in this job match the race, so the job is comparable with it.

![Figure 4. Solver test after the race. Time for one batch of 16 inputs including sources and projection; the dashed line is Duet2. Class B, tuning fields.](figures/fig4-solver-test.png)

**Table 11. Solver test, class B. Medians over 12 timed batches per run. The last column refers to the whole batch.**

| Case | Solver | K per batch | 64-bit checks | Solver (ms) | Whole batch (ms) | Times faster than Duet2 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Em1-like | **Duet2** (raced) | 144 | 5 | 298.6 | 324.2 | 1.00 |
| Em1-like | Duet3 (lean arithmetic) | 145 | 6 | 277.4 | 303.3 | 1.07 |
| Em1-like | Comet (8-bit vectors) | 148 | 7 | 249.8 | 275.4 | 1.18 |
| Em1-like | Comet with 8-bit projection | 148 | 7 | 249.6 | 308.8 | 1.05 |
| Light | **Duet2** (raced) | 315 | 6 | 602.3 | 627.8 | 1.00 |
| Light | Duet3 (lean arithmetic) | 325 | 6 | 541.9 | 567.5 | 1.11 |
| Light | Comet (8-bit vectors) | 320 | 8 | 494.2 | 519.8 | 1.21 |
| Light | Comet with 8-bit projection | 320 | 8 | 493.6 | 552.8 | 1.14 |
| Charm | **Duet2** (raced) | 40 | 5 | 118.0 | 143.3 | 1.00 |
| Charm | Duet3 (lean arithmetic) | 40 | 5 | 111.0 | 136.3 | 1.05 |
| Charm | Comet (8-bit vectors) | 42 | 7 | 103.2 | 128.5 | 1.12 |
| Charm | Comet with 8-bit projection | 42 | 7 | 103.2 | 161.9 | 0.88 |

- **Comet is the fastest: 1.18, 1.21 and 1.12 times faster than Duet2 for the whole batch.** Duet3 gains 1.07, 1.11 and 1.05.
- **The 8-bit projection is a loss on the A100.** With the same solver the rest of the batch takes 59 ms instead of 26 ms. On our local card the same change had more than halved the time of a complete report.
- **Neither gain is large enough to change the picture.** Duet2 stays the raced solver.

**Table 12. One step alone on a synthetic 48 × 24³ field, class B.**

| Step, 16 inputs, 48 × 24³ | ms per application of K |
| :--- | ---: |
| Duet (18 Dec.) step | 2.762 |
| Duet2 step, as raced | 1.768 |
| Duet2 step with the lean arithmetic | 1.525 |
| Duet2 layout, memory traffic alone | 0.914 |
| Comet step (8-bit vectors) | 1.431 |
| Comet layout, memory traffic alone | 0.543 |

**On the A100, half of a step is memory traffic.** Moving the data without any arithmetic takes 52% of Duet2's step. Before the test, a model that ties the step time to the number of floating-point instructions put the lean step at up to 1.8 times faster than Duet2's; the range we wrote down was from no gain to 1.8 times. It measured 1.16 times, that is 14% less time. The same model gave Comet's step 1.1 times; it measured 1.24. The model is refuted, and we no longer use instruction counts to predict A100 times.

### 7.3 A combined step, timed on the A100

The two gains act on different parts of the step. Comet lowers the traffic (0.914 to 0.543 ms per application); the lean arithmetic lowers what sits above it. We therefore built a step with both: Comet's 8-bit storage, unchanged, with all arithmetic on pairs of 16-bit numbers. Because the storage is the same, Comet's solver runs with it unmodified.

**Checked locally first (class L).** On the local RTX 5080 at 48 × 24³, the combined solver solved all 800 inputs of each tuning field, and every answer was recomputed on the CPU. Over the 800 inputs it needed 146 to 148 applications on Em1-like, 318 to 322 on Light and 42 on Charm, and its worst residuals were 5.9, 6.6 and 4.6 × 10⁻¹¹. The local card is limited by memory traffic and showed no gain at full size (302 against 304 ms per Em1-like batch), so only an A100 could show what the step is worth.

**Timed on the A100 (class B, job 23722526).** One job ran Duet2, Comet and Comet with the combined step side by side, on the tuning fields and with the method of Section 7.2. We had set a condition for reading it: its Duet2 and Comet times had to agree with the first job within 2%. They agree within 1%. All 18 runs passed their checks; the worst residual was 8.6 × 10⁻¹¹.

**Table 13. The combined step in the complete solver, class B. Medians over 12 timed batches per run. All comparisons are inside this job.**

| Case | Solver | K per batch | 64-bit checks | Solver (ms) | Whole batch (ms) | Times faster than Duet2 | Less time than Comet |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Em1-like | **Duet2** (raced) | 144 | 5 | 298.7 | 324.3 |  |  |
| Em1-like | Comet (8-bit vectors) | 148 | 7 | 249.6 | 275.1 | 1.18 |  |
| Em1-like | Comet with the combined step | 148 | 7 | 232.3 | 258.0 | 1.26 | 6.2% |
| Light | **Duet2** (raced) | 315 | 6 | 605.1 | 630.7 |  |  |
| Light | Comet (8-bit vectors) | 320 | 8 | 495.3 | 521.0 | 1.21 |  |
| Light | Comet with the combined step | 320 | 8 | 455.7 | 481.3 | 1.31 | 7.6% |
| Charm | **Duet2** (raced) | 40 | 5 | 118.0 | 143.2 |  |  |
| Charm | Comet (8-bit vectors) | 42 | 7 | 103.1 | 128.3 | 1.12 |  |
| Charm | Comet with the combined step | 42 | 7 | 99.1 | 124.4 | 1.15 | 3.1% |

- **The combined solver is 1.26, 1.31 and 1.15 times faster than Duet2 for the whole batch**, against 1.18, 1.21 and 1.12 for Comet alone. It is the fastest solver we have measured on the A100.
- **It needs the same number of steps and checks as Comet.** The new arithmetic costs no convergence.
- **On Charm the gain over Comet is at the edge of what we count.** We had set 3% as the smallest difference to call a gain. Em1-like and Light are clear of it; Charm has 3.1%. The timings of the two runs do not overlap, so the difference is real, but it is small.

**The two savings do not add.** Alone, the combined step takes 1.31 ms per application against Comet's 1.44 in the same job, that is 9.3% less, and it is 1.36 times faster than Duet2's. The lean arithmetic saves 0.25 ms on Duet2's storage but only 0.13 ms on Comet's. The likely reason is the cost of turning 8-bit numbers into 16-bit ones and back; this job does not isolate it. In the complete solver the step's gain carries over in full, and nothing else changes. The batch gains less than the step because the steps are 65% of it on Em1-like, 80% on Light and 30% on Charm.

**Against what we wrote down.** Before the run we estimated a batch about 1.3 times faster than Duet2's on Em1-like, 1.4 on Light and 1.2 on Charm if the savings added, and warned that the gain could be close to nothing (class E). All three results are below the estimate. Of the three step times we had listed as possible, the slowest came true.

**An upper bound.** If the arithmetic of Comet's step cost nothing at all, a batch would be 2.0 (Em1-like), 2.4 (Light) and 1.4 (Charm) times faster than Duet2's at the same number of steps and checks (class E). No change of arithmetic can give more. The combined step covers about a seventh of the distance from Comet to that bound on Em1-like.

**What this test does not show.** It was unscored and used the tuning fields only. The combined solver has no fallback when a batch stalls, and its constants were tuned on one field. Duet2 stays the raced solver.

## 8 · Supporting components

These parts of Bismuth are not needed for the result above. They are summarised here for completeness; details are in the project log.

- **Dense matrix products.** On one i9-14900KF, 2048³ double-precision products ran at 85 GFLOP/s on one core against 76 for OpenBLAS, and at 845 against 564 on 24 cores in the last recorded run. Other 24-core runs ranged from 626 to 847 for reasons we did not identify (L).
- **Contraction tables.** On structured 800 × 800 inputs an accuracy safeguard made Bismuth's CPU table code 47 times slower than Intel oneMKL (4.5 s against 0.10 s). A later version removed most of that penalty, but on a different shared machine it still took 600 ms against 443 ms for oneMKL (L).
- **Request manager.** Bismuth can recognise repeated requests and share the work. When only six of twelve requests were distinct, this halved the time on a small example, from 252 to 126 ms (L). This saves repeated work; it does not make a new solve faster. We do not know how often requests repeat in the group's work.

## 9 · The test on the group's parameters

Section 8 of the 18 December version listed tools that had been built but not used. They have now been used.

| Component | State | Evidence |
|:---|:---|:---|
| **Em1-like gauge fields** | Three fields, used in the final GPU race and in the CPU race | Two-flavour hybrid Monte Carlo with openQCD 2.4.3 at β = 5.3, κ = 0.13270, c_sw = 1.9095, 48 × 24³. Fields at trajectories 30 (tuning), 48 and 58 (unseen) of one chain |
| **Laplacian eigenvectors** | Computed for each of the three fields and used as sources | 200 vectors per slice with the published smearing, residual at most 10⁻¹¹. Checked against a dense solver and for gauge invariance |
| **QUDA-LapH rival** | Built and run on PLEIADES, unscored | Upstream revision e74c74b on QUDA c1224c5 with one build-setting change. Results below |
| **Public light-quark field** | Identified, not used | PACS-CS 32³ × 64, pion mass about 296 MeV, downloadable without registration. Two official pages state different licences (CC BY and CC BY-NC-ND), so ask before redistributing |

**Limits of the Em1-like fields.** They come from a single short Markov chain at the target mass, started from a field without dynamical quarks. At trajectory 36 the flow scale was t₀/a² = 1.866 and 1.872 two trajectories later, against the published 1.8486(7); it had drifted for most of the run before that, so equilibrium is likely but not proven, and the quark mass was not checked by a PCAC measurement. The three fields are 18 and 10 trajectories apart and therefore correlated. They are test fields, not an ensemble, and they are not the group's data. We found no public copy of the Em1 fields, eigenvectors or perambulators.

**QUDA-LapH on the same field.** QUDA-LapH ran in separate jobs on field `em1-t48` with the same 200 vectors, κ, c_sw and tolerance as the first unseen Em1-like job, on one A100 per job. Its clock is its own, so the comparison is class D.

**Table 14. QUDA-LapH, seconds per 800 solves at source time 24, class D. Settings are ours.**

| Setting | Solves only | Sources, solves and projection |
|:---|---:|---:|
| BiCGStab, single precision, batch 32 (`bicgstab-s-b32`) | 84.2 | 132.0 |
| BiCGStab, single precision, batch 16 (`bicgstab-s-b16`) | 83.4 | 148.0 |
| Multigrid, batch 16 (`mg4444-b16`) | 69.5 | 181.9 |
| Multigrid, batch 16 (`mg-b16`) | 74.3 | 182.9 |
| Multigrid with deflation, batch 16 (`mg-defl-b16`) | 75.3 | 185.1 |
| GCR, single precision, batch 16 (`gcr-s-b16`) | 181.3 | 257.4 |

On the same field Duet2's whole report, solves and projection, took 16.1 s, and our QUDA arm's 47.8 s.

- **What can be said.** QUDA-LapH's solves alone took 4.3 times as long as Duet2's whole report (69.5 s against 16.1 s). They also took longer than our QUDA arm's whole report, so the scored rival was the harder one.
- **What must be said with it.** QUDA-LapH sends all 200 eigenvectors to the GPU again for every batch, which costs 42 to 118 s per report. With that included its best total is 132 s. That total is not on the same clock as ours and must not be quoted as a ratio without this sentence.
- **The settings are ours.** They are modelled on CLS production inputs and adapted to this lattice. As shipped, the program has no half-precision option, which is the likely reason our QUDA arm is faster; we did not isolate this by a test. Its authors may know faster settings.
- **Answers were not cross-checked on the cluster.** The element-wise comparison with our tables needs a Python package the nodes lack. What exists is QUDA-LapH's own true residuals (largest 9.99 × 10⁻¹¹, no failures) and the local agreement of Section 4.6.

## 10 · Independent audit and forecasts

Before the cluster run of 18 December (GPU276), a separate AI reviewer (Claude Fable 5.2) audited the test package without editing it. It found no path by which the package could report an unearned win for Bismuth. Its forecasts can now be compared with the outcome.

| Forecast before the run | Measured |
|:---|:---|
| Duet on Light: 61 to 70 s | 51.9 to 52.1 s |
| Duet on Charm: 14 to 19.5 s | 11.2 s |
| QUDA half-precision BiCGStab on Charm: about 21 s | 21.0 to 21.3 s |
| Ahead of QUDA at both masses: 55% to 70% likely | Yes |
| Half of QUDA's time at both masses: 1% to 3% likely | No, at neither mass |

The audit also reported a defect: 16 CPU unit tests fail in debug builds because an index calculation in `src/dirac/mrhs.rs` underflows partway. Release builds wrap around to the intended index, and all 112 tests pass there. The CPU solver patch of Section 6 fixes it. The library has since been repaired separately.

Our own forecasts for the runs of 20 December were written down before each run.

| Forecast before the run | Measured |
|:---|:---|
| Duet2 on Em1-like: 0.35 to 0.50 of QUDA's BiCGStab | 0.32 to 0.33 of BiCGStab; 0.34 of the fastest setting, a multigrid |
| Pilot on the tuning fields: 0.340, 0.329 and 0.347 | 0.339, 0.339 and 0.344 on the unseen fields |
| New CPU solver: 0.2 to 0.6 of openQCD with setup | 0.44 to 0.51 |
| Lean arithmetic: between no gain and 1.8 times on the step | 1.16 times |
| 8-bit projection: a gain of at most 8% on the A100 | The Em1-like batch became 12% slower |
| Combined step: a batch about 1.3, 1.4 and 1.2 times faster than Duet2's, or close to no gain | 1.26, 1.31 and 1.15 times |

The first three landed inside or better than their ranges. The fourth landed at the low end of a range too wide to be useful, and the fifth was wrong. The sixth landed below its estimate in all three cases, though well above no gain. The last three concern what limits the A100, which we predicted poorly throughout.

## 11 · Threats to validity

**Representativeness.** This is the main limitation.

- The Em1-like fields are ours: three correlated fields from one short chain, with equilibrium likely but not proven. They are not a statistical sample of the group's ensemble.
- The weights in Duet2 were chosen on the tuning field of each case. They must be rechecked for every new mass and ensemble. Its behaviour near a physical light mass is unknown, and multigrid is expected to gain there.
- Light and Charm use generated fields and random source vectors.
- One source time per field was timed, not all 48.

**Strength of the rivals.**

- We configured QUDA, QUDA-LapH and openQCD ourselves. Their developers might find better settings.
- One QUDA multigrid setting was dropped because it ran out of memory with 16 inputs per batch. A card with more memory could run it, and it might have fitted with QUDA's memory pool switched off, which we did not try.
- Some QUDA settings were never varied. QUDA was built without quarter precision. Every arm used a reliable-update threshold of 0.1. The Em1-like screen had multigrid with two levels and 24 null vectors only; three levels and 32 vectors were tried on the generated Light field in an earlier screen (GPU276). We do not know what these settings would gain. To miss the half-time target on the Em1-like case, QUDA would have to finish in about 32.5 s instead of 47.9 s.
- openQCD had no tuning run of its own. Its settings come from our earlier runs, Light ran without the two settings `sap3` and `deflated12`, and Charm ran without deflation.
- QUDA converts between its own data order and ours on the GPU in each batch. An earlier audit estimated 0.5 to 1 s per report for this, which is not excluded from QUDA's time.
- QUDA-LapH was not on the scored clock, and its answers were not compared with ours on the cluster.

**Measurement.**

- Each report was timed three times per field. This measures timing variation, not variation between gauge fields.
- Setup time is excluded for both sides on the GPU: multigrid setup, autotuning and eigenvector generation. For short calculations it would matter.
- Race jobs shared nodes while they ran, each on its own card and 16 cores. The solvers alternate inside one job, so a neighbour disturbs both, and the paired rounds agree to 0.0014.
- The CPU result rests on 32 inputs per job. Only the Em1-like job used a field and inputs that no solver had seen before; the other three used the field and inputs of our earlier CPU runs. On Light the ratio per input after setup is 0.68, not 0.51.
- The solver test of Section 7 used tuning fields only, 64 distinct inputs per case and one job. The candidates ran untuned at one block setting each. Comet has no fallback yet, and its constants were tuned on one chain and on the local card. No ratio against QUDA follows from that job.
- We used one GPU model, one lattice size, one tolerance and one GPU per job. Nothing here addresses several GPUs or nodes.

**Process.** The code is experimental and has not passed the project's release gate. The race solvers and their kits are in the repository under `comparisons/em1/final-20261220`, not in the library; the CPU solver is there as a patch for an older version of the source.

## 12 · Next experiments

In order of how much each could change the conclusions:

1. **Run on a configuration of the group's ensemble**, with its eigenvectors, if one can be shared. This is the largest remaining gap.
2. **Time a full configuration**: all 48 source times, with file output inside the clock.
3. **Race QUDA-LapH on the same clock**, with settings from its authors and without the repeated transfer of the eigenvectors.
4. **Race the combined solver on unseen fields** (Section 7.3). It first needs a fallback and constants tuned on more than one field. The race would show whether the 15% to 31% measured on the tuning fields holds.
5. **Test a genuinely light quark** on the public PACS-CS field. We expect multigrid to be much stronger there, and Duet2 may lose.
6. **Agree on a fair measure against openQCD on CPUs** with the group, such as cost per node-hour or energy, and repeat the CPU test with hundreds of inputs.
7. **Put both solvers through the project's release gate.**

**Questions only the group can answer:** the solver tolerance and openQCD settings used for Em1, the time per configuration, the perambulator file format, how often solves repeat across analyses, and whether one configuration with its eigenvectors could be shared.

## 13 · Conclusion

On one A100, Duet2 returned verified 800-solve reports in 66.1% (Em1-like), 66.1% (Light) and 65.6% (Charm) less time than the fastest of the QUDA settings we screened, on fields it had not seen. The half-time target, missed on 18 December, is met in all three cases. The solver does so by making each operator application cheaper, not by needing fewer of them, and its step count is within 8% of the best any polynomial method can reach. On one 64-core node the same iteration beats openQCD in four tests with 32 inputs.

After the race we found no solver that is several times faster. The best measured candidate, Comet's solver with the combined step, gains 15% to 31% on the A100. That was measured on the tuning fields in an unscored test.

If every source time cost the same as the one we measured, all 48 source times of one Em1-like configuration would take about 13 minutes on one A100, 26 minutes at the Light test mass and 6 at the Charm one (class E; solves and projection only). The Em1-like fields are our own, so whether this holds for the group's ensemble depends on the first experiment in Section 12.

## References

Titles and authors of the linked arXiv entries were checked against arXiv on 18 December 2026.

1. M. Peardon et al., “A novel quark-field creation operator construction for hadronic physics in lattice QCD”, Phys. Rev. D 80, 054506 (2009), [arXiv:0905.2160](https://arxiv.org/abs/0905.2160).
2. F. Knechtli, T. Korzec, M. Peardon, J. A. Urrea-Niño, “Optimising creation operators for charmonium spectroscopy on the lattice”, Phys. Rev. D 106, 034501 (2022), [arXiv:2205.11564](https://arxiv.org/abs/2205.11564).
3. J. A. Urrea-Niño, F. Knechtli, T. Korzec, M. Peardon, “Charmonium-Glueball spectroscopy with improved hadron creation operators”, Phys. Rev. D 114, 014509 (2026), [arXiv:2603.20178](https://arxiv.org/abs/2603.20178).
4. J. A. Urrea-Niño, “Optimal creation operators for charmonium spectroscopy on the lattice”, PhD thesis, University of Wuppertal (2023), urn:nbn:de:hbz:468-2-1213.
5. M. A. Clark, R. Babich, K. Barros, R. C. Brower, C. Rebbi, “Solving Lattice QCD systems of equations using mixed precision solvers on GPUs”, Comput. Phys. Commun. 181, 1517 (2010), [arXiv:0911.3191](https://arxiv.org/abs/0911.3191). QUDA source: [github.com/lattice/quda](https://github.com/lattice/quda).
6. K. Jansen, R. Sommer, “O(a) improvement of lattice QCD with two flavors of Wilson quarks”, Nucl. Phys. B 530, 185 (1998), [arXiv:hep-lat/9803017](https://arxiv.org/abs/hep-lat/9803017).
7. QUDA-LapH, [github.com/cosmon-collaboration/quda_laph](https://github.com/cosmon-collaboration/quda_laph).
8. J. A. Urrea-Niño et al., “Improving hadron creation operators for charmonium, glueballs and baryons”, proceedings contribution (2026), [arXiv:2609.37723](https://arxiv.org/abs/2609.37723). The X252 lattice size and pion mass are from our notes on two other papers about the same ensemble, arXiv:2602.17204 and arXiv:2405.04506, whose entries we did not recheck.

Background that shaped the design but is not cited above:

- M. Lüscher, “Solution of the Dirac equation in lattice QCD using a domain decomposition method”, [arXiv:hep-lat/0310048](https://arxiv.org/abs/hep-lat/0310048), and “Local coherence and deflation of the low quark modes in lattice QCD”, [arXiv:0706.2298](https://arxiv.org/abs/0706.2298): the methods behind openQCD's solver.
- R. Babich et al., “Adaptive multigrid algorithm for the lattice Wilson-Dirac operator”, [arXiv:1005.3043](https://arxiv.org/abs/1005.3043); M. A. Clark et al., “Accelerating Lattice QCD Multigrid on GPUs Using Fine-Grained Parallelization”, [arXiv:1612.07873](https://arxiv.org/abs/1612.07873); D. Richtmann, N. Meyer, T. Wettig, “MRHS multigrid solver for Wilson-clover fermions”, [arXiv:2211.13719](https://arxiv.org/abs/2211.13719).
- J. A. Loe, R. B. Morgan, “Toward Efficient Polynomial Preconditioning for GMRES”, [arXiv:1911.07065](https://arxiv.org/abs/1911.07065); M. L. Parks, K. M. Soodhalter, D. B. Szyld, “A block Recycled GMRES method with investigations into aspects of solver performance”, [arXiv:1604.01713](https://arxiv.org/abs/1604.01713).
- S. Long et al., “Performance-Portable Optimization and Analysis of Multiple Right-Hand Sides in a Lattice QCD Solver”, [arXiv:2601.05816](https://arxiv.org/abs/2601.05816).

## Appendix A · What may and may not be claimed

| Statement | Supported? |
|:---|:---|
| “On fields generated at the Em1 parameters and one A100, Duet2 took about a third of the time of the fastest of the QUDA settings we screened.” | Yes: 0.339, and 0.339 and 0.344 at two other test masses |
| “Every Bismuth solution in the audits met a 10⁻¹⁰ residual in an independent double-precision check.” | Yes |
| “On one 64-core node, Bismuth's CPU solver was faster than openQCD 2.4.3 in four tests with 32 inputs.” | Yes, at 0.44 to 0.51 of its time with setup. Per input after setup the Light ratio is 0.68 |
| “Bismuth and QUDA-LapH produce the same perambulators to 5 × 10⁻¹² in one 32 × 16³ test.” | Yes, with QUDA-LapH's multigrid solver, locally |
| “Bismuth is three times as fast as QUDA.” | Only with the conditions: these fields, the settings we screened, one A100, the resident clock |
| “Bismuth is faster than what Professor Knechtli's group uses.” | No. The group's fields were not used, QCDlib with openQCD was not raced on the GPU workload, and QUDA-LapH ran unscored with our settings |
| “QUDA-LapH takes eight times as long as Bismuth.” | No. That figure mixes two clocks. Its solves alone took 4.3 times Duet2's whole report, with our settings |
| “Bismuth is faster for light quarks.” | No. Our Light test is an easy, generated problem |
| “A newer Bismuth solver is 1.3 times faster than Duet2.” | Only for one case, and not as a race result. In an unscored test on the tuning fields the combined solver was 1.26 (Em1-like), 1.31 (Light) and 1.15 (Charm) times faster per batch |

## Appendix B · Provenance

**Table 15. Experiments on PLEIADES. Archives are identified by the first 16 digits of their SHA-256 checksum.**

| Experiment | Slurm jobs | Content | Evidence archive |
|:---|:---|:---|:---|
| GPU266 | 23657919 to 23657921 | First matched A100 ranking | a09009eaa0b2a59f |
| GPU269 | 23661407 to 23661411 | Data layout, profile, first full reports | 8357249e30d200ff |
| GPU273-R1 | 23661855, 23661856 | Flow | e963f224dd613e7b |
| GPU274 | 23662007 to 23662011 | Duet, first A100 run | 1899f8637dcb7029 |
| Charm16 | 23662018, 23662019 | QUDA single against half precision | d2fd410c903d60c2 |
| GPU276 | 23662839 to 23662847 | Screen, unseen fields, Replay variants | bd7719c8ce29d43b |
| CPU259 | 23636651 to 23636654 | CPU comparisons at three settings | Transcribed timings only |
| CPU264 | 23657209 to 23657211 | CPU Light comparison | Transcribed timings only |
| GPU278 | 23719615 to 23719625 | Final GPU race: screens, unseen fields, breakdown | 5012fd4e83910877 |
| QUDA-LapH | 23719629 to 23719631 | Build and two run jobs on `em1-t48` | In the GPU278 archive |
| CPU278 | 23681049 to 23681052 | Final CPU race, four jobs | a4264abd25ee78a5 |
| Solver test | 23720926 | Duet2, Duet3 and Comet side by side | 1fb967bf19f06fa2 |
| Combined step | 23722526 | Duet2, Comet and the combined solver side by side | 2cdd80be41a4988c |

- **Recomputed for this report:** all numbers from GPU273, GPU274, Charm16 and GPU276, directly from the raw logs. GPU278 numbers come from the sealed kit's replay program, rerun on the returned logs; its output is identical to the cluster's. Solver-test numbers are read from the job log and agree with a separate recomputation from the 21 run logs; the same holds for the combined-step job and its 18 run logs. CPU278 numbers come from the sealed kit's report program, rerun on the four job logs with output identical to the cluster's, and were entered by hand in Table 9. QUDA-LapH numbers were entered by hand from its logs. GPU269 values come from its earlier audit tables. GPU266, CPU259 and CPU264 values come from summaries written at the time.
- **Local results** (class L) in Sections 7.1 and 7.3 are in the project's working records, not in the cluster archives.
- **Not in the archives:** gauge fields, eigenvectors, full tables and programs. The archives allow timings and recorded checks to be recomputed, not the equations themselves.
- **Input identifiers:** tuning field 0x526601; unseen fields 0x527611 and 0x527612 (GPU276), 0x527641 and 0x527642 (GPU278). These are random seeds for Bismuth's field generator.
- **Em1-like fields:** `em1-t30`, `em1-t48` and `em1-t58`; SHA-256 begins 65f0b1979c932211, 79137df64b702969 and c11af6bc0b326a98.
- **Repository:** the `main` branch holds the kits, records and CPU solver patch (`comparisons/em1/final-20261220`) and this report (`research-report`). Archives, fields and third-party sources stay outside it. Revision a6025ad in kits and logs is fc75843 there: same source, new hash since a login name was removed from three text files.
- **Earlier version:** the report of 18 December 2026 is kept unchanged beside this one.

**Use of AI tools.** The code, experiments and text were produced with AI coding assistants under the author's direction. The audit in Section 10 was done by an AI model, not by a human expert.

## Appendix C · Terms

| Term | Meaning |
|:---|:---|
| Right-hand side, input | One source vector b in D x = b |
| Batch | 16 right-hand sides solved together |
| Report | 800 solves at one source time, projected onto all sink times |
| Perambulator | Table of solutions projected onto the distillation vectors |
| Operator application (K) | One use of the reduced operator; two passes over the lattice |
| Step | One operator application together with the vector update that goes with it |
| Duet, Duet2 | Bismuth's solver as raced on 18 December, and the same iteration with a cheaper step as raced on 20 December |
| Duet3, Comet, combined step | Experimental variants of Duet2: leaner arithmetic, 8-bit working vectors, and both together |
| Em1-like | Generated by us at the published parameters of the group's Em1 ensemble |
| Tuning field, unseen field | The field on which settings are chosen, and the fields on which the frozen settings are timed |
| BiCGStab, GCR | Standard iterative solvers that choose their steps from inner products |
| Multigrid | Solver that corrects slow error components on a coarser lattice |
| Deflation | Removing known slow components before iterating |
| SAP | Schwarz alternating procedure, the block preconditioner of openQCD's solvers |
| Paired ratio | Time of solver 1 divided by time of solver 2 in the same round of the same job |
| MMA | Matrix-multiply-accumulate hardware units on NVIDIA GPUs |
| t₀/a² | Wilson-flow scale; a standard check that a gauge ensemble has the intended lattice spacing |
