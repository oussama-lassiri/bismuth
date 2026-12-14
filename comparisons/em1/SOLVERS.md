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
