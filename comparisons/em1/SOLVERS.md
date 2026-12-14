# Matching the Wilson-clover solves

[Field generation](field.rs) regenerated both 382,205,976 byte files at 48 × 24³.
The [SHA-256 values](field.log) exactly match the two upstream input records.
The [openQCD archive](solver.sha256) matches too. The upstream file called
inputs.sha256 covers these three items only. It has no reference hash for a
perambulator. The [seven operator banks and two saved basis slices](operator.sha)
were regenerated one time slice at a time with the original generator.

These are seeded test configurations at beta 5.8 and 12 sweeps and random
orthonormal vectors. They do not represent the group's actual ensemble or
covariant Laplacian eigenvectors. Time 16 and sink times 19–24, seven profile
widths, three operator types. Real data, the full operator set, disconnected
loops, glueball observables and fits are open.

## A difference in the original comparison

The original Bismuth CPU stage takes columns of the seeded distillation basis.
Upstream openQCD ms4 instead generates random source fields at the same time.
Equal time, dimensions and mass do not give equal source vectors.
[Adapter](configure.py) replaces just that source generation in a disposable ms4
copy. It loads the identical complex spin-zero column outside the solve timer.
The normal file export then allows applying Bismuth's full Wilson-clover operator
to openQCD's answer. Bismuth solutions also get a separate full-operator check.
This is a cross-check of the two implementations. The Bismuth residual function is
shared between its own solve and the post-check.

Use four MPI ranks ordered in time, one thread each, pinned to CPUs 1–4, or
one Bismuth process restricted to those CPUs. Same masses and CSW 1.769, spin,
gauge file, time and relative tolerance 1e-10. Open MPI 5.0.7 locally.
The ms4 solve timer includes its MPI barriers. All solves exclude file reading,
output export and projection. Bismuth's internal true residual is timed.
Extra full checks are outside the solve timers. The report's 24 ranks and 16 RHS,
full setup costs, complete 800-RHS runs and quiet hardware controls remain open.
The 9.7 GiB node cannot reproduce the original 21 GiB CPU stage. The adapter only
generates the required prefix of V(16). Generating earlier columns does not depend
on the eventual column count.

## Single-source diagnostics

[Charm raw runs](solves.log) and [light raw runs](light.log). Seconds per solve.
Run order for charm was SAP, single, multi, SAP, multi, single. These are exploratory
times, with unrelated tests or reference work on separate cores. No certified ranking.

| Periodic case | Solve seconds | Full relative residual | Setup and memory notes |
|---|---:|---:|---|
| Charm, openQCD SAP+GCR | 3.96, 3.55 | 6.39e-11 | Two matching solution hashes |
| Charm, Bismuth mRHS with one active column | 17.88, 17.24 | up to 1.13e-11 | 4846 MiB peak |
| Charm, Bismuth single BiCGStab | 11.60, 14.15 | 1.36e-11 | 2477 MiB peak |
| Light, openQCD SAP+GCR | 18.7 | 8.14e-11 | One observation |
| Light, openQCD deflated SAP+GCR, Ns=12 | 15.7 | 3.59e-11 | Add 80.68 s for space construction |
| Light, Bismuth single BiCGStab | 66.01 | 1.84e-11 | 2477 MiB peak |

Both Ns=28 attempts stopped during setup as host memory ran low. The first
overlapped a separate projection job. The second started with the other local
jobs finished. Both are failures to obtain measurements. [Observed available
memory](dfl-memory.csv) is for the host, never treat it as rank RSS. Retaining
the reported block, projection and solver parameters but reducing Ns to 12 gave
a successful, different configuration. On this one RHS deflation plus setup took
96.38 s. Reuse across many sources must be measured before predicting a break-even.

## Rejected trial

[Patch](solver-trial.patch) tested automatic switching to the existing single solver,
skipping an initial zero application and delaying result storage. The existing public
single solver was faster for the large single charm source, yet the switch lost both
orders at size 8 × 6³ periodic charm. The single solver can also take a different
iteration path. Reject that dispatch. The [manufactured solutions](manufactured.csv)
checked source counts 1, 2, 7, 9 and 16 on two boundaries and masses using known
x and b = Dx, solution error below 1e-9 and true residual below 1e-10.
The multi-column workspace experiment is separated in the follow-up.

## Next experiments

Separate construction, first application and reused solve time. Repeat on the same
ensemble, exact operators, 16 RHS and Ns=28. Test multigrid coarse-space refresh
and several sources per stencil load, and account for inactive lanes. Match
[openQCD](https://luscher.web.cern.ch/luscher/openQCD/index.html),
[DD-αAMG multiple RHS](https://arxiv.org/abs/2601.05816)
and [QUDA](https://github.com/lattice/quda) using the same full residual, boundary
phases and input hashes. Record rank-local memory, thread mapping, CPU/GPU clocks,
throttling, solver iterations, reordering and transfer costs. This host had no
GPU or thermal sensors. Native Arm, Hopper and multi-node results remain absent.

## Reduce the working set without changing the Krylov method

[Draft #4](https://github.com/oussama-lassiri/bismuth/pull/4) at
c840aaaa57e06c9e5993bf85fe5c4dbae03ba94c keeps the original algorithms including
the first operator application. It saves the required odd input sites in the dead
residual buffer and reconstructs in the normalized input allocation. The initial
extra output allocation is gone. Input arrays supplied by the caller are unchanged.
Invalid inputs still return zero arrays. [59 library and 7 physics tests](reuse-tests.log).
[One-thread comparison](reuse.csv) of ten manufactured cases including a zero RHS
in every multi-column batch produced identical solution bytes between versions.
The additional checks exercise invalid tolerance and a late NaN input.

[Open charm runs](memory4.log) used the first four basis columns at time 16 and
the hash-matched Em1Opn_n1 field. Fresh processes in forward and reverse order,
four EPYC CPUs. Same tolerance, 52 matvecs, three restarts and true relative
residual at most 1.70e-11 on each run. Parallel reduction order can change low bits.
The previous binary (dual in the log) took 27.28 and 27.73 seconds and peaked at
6489.6 MiB both times. Draft #4 took 25.03 and 24.96 seconds and peaked at
6003.5 MiB both times. The 486 MiB saving matches four fields of 48 × 24³ sites
and 12 complex doubles per site. This excludes generating the full all-slice basis.
The timing excludes gauge setup and source construction. A library test build ran
on a separate CPU during the first pair. Treat the two timing differences as provisional.

[openQCD SAP+GCR on the identical four columns](open4.log) averaged 3.18 s
per source, with all four externally recomputed relative residuals at or below
6.22e-11. The memory draft averaged 6.24–6.26 s per source. OpenQCD remains
well ahead in this observation. It ran after the two Bismuth pairs. Do not treat
it as a repeated alternating-order head-to-head result. Next time interleave
the vendor with both Bismuth builds and capture aggregate MPI memory.

## Very small finite right-hand sides

A follow-up in draft #4 at 8306d744297cf8fff48e3a74d5a68a17845deb43
fixes a separate numerical failure outside the report's input scale. The
previous reciprocal overflowed on some finite subnormal sources. The
relative residual for a zero guess against a nonzero source must be one.
The [old binary](reuse-tiny.csv) reported NaN on 48 of 60 checks. All three
methods were affected, including FGMRES, single and multi-RHS BiCGStab.

The revised scaling bounds the reciprocal while preserving zero and invalid
inputs. For a tiny solution and tiny source the residual check lifts both by
the same binary factor before applying the full operator. This branch needs
two extra temporary spinor copies on those exceptional inputs only. The
[updated results](scale-tiny.csv) give one for all 60 zero guesses. At
tolerance 1e-10, 36 solves met the threshold vs 12 previously. The other
24 report finite residuals and nonconvergence. Every status agrees with the
explicitly rescaled check. It uses the same full operator. The zero-guess
identity is an independent check. [Ten manufactured ordinary cases](scale-ordinary.csv)
retained every solution byte, iteration count and printed residual across
ffa60e1, c840aaa and 8306d74. Their sequential timings overlap unrelated
compilation and are excluded from comparisons. The earlier Em1 memory and
timing observations apply to c840aaa. No new Em1 speed claim.

## Periodic charm sensitivity

[Tolerance sweep](tolerances.log) on the first exported periodic charm
source with ffa60e1 used the same field and RHS hashes as SAP. The full
residual at tolerance 1e-10 was 1.36e-11 in 49 inner matvecs. At 1e-12 it
was 1.19e-13 in 59. A sensitivity reference at 1e-13 reached 1.84e-14 in
65. Each was run once, with other work on separate cores. Treat the tightest
solution as a comparison point, never an exact solution.

[All four spins and 200 vectors](sensitivity.csv) were projected in extended
precision on each of the two seeded slices. At source time 16, maximum absolute
difference divided by the largest reference magnitude was 6.52e-14 for the
1e-10 solve. At sink 24 it was 9.99e-9, even though the largest absolute
difference there was only 1.39e-14. Tightening to 1e-12 lowered the latter
relative number to 6.29e-11. The worst individual relative difference was
still 2.07e-9. A whole-vector residual cannot certify a small, distant block.
The openQCD SAP row uses the same convention and the same comparison point.
These are sensitivity measurements, separate from the 441-entry table test.

## Periodic light sensitivity and combined tests

The [first light source](lighttolerance.log) took 340, 424 and 463 inner
matvecs at requested tolerances 1e-10, 1e-12 and 1e-13. Independent full
residuals were 1.844e-11, 1.788e-13 and 1.915e-14. Against the last solution,
the [peak-normalized projection difference](light-sensitivity.csv) at time 24
fell from 2.834e-9 to 2.035e-11. Still, 798 of 800 individual differences
exceeded 1e-12 relative. At time 16 that count fell from 799 to 406. The same
file includes SAP and deflated SAP with 12 modes. These differences measure
sensitivity to solve accuracy on one source. The tight solution itself has
error. No table or device accuracy conclusion follows from this comparison.

A fresh integration of #2 a2abe38, #3 54fbd45 and #4 8306d74 on ffa60e1
passed [105 release tests](integrated-scale.log). Check the [combined source
hashes](integrated-scale.sha) and run `cargo test --release --locked --offline`.
The original hardware gate remains open.
