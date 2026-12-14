# Reproduction guide

Use a private working directory on an allocated compute node. The scripts use literal CPU
IDs for the local record. Adapt process affinity to your allocation first. Run timings
serially in fresh directories. Never change host settings. Allow extra time for the
extended-precision references. These commands are comparison work and cannot replace
the original hardware gate.

## Versions

- Original production 4c86b70c92ce08159545c24aeec1f1d946e952dd. The same numerical
  sources were checked on e7d156fb1db2216328df3bae1c398fda2a09baa4 and
  ffa60e196a9d2efe38c03b2bb4c71bb7b79269dd. Verifier introduced by
  2934ee75e57a826ca81c13738778ff6cd2f94c19. The local base build uses ffa60e1.
- Runner and logs from bench/knechtli-em1 at a62b6a01031b18a9c609d12f0bdd1cf24fcd830a.
  [adapter.py](adapter.py) checks its SHA-256 against the report, extracts the original
  control generator and captures the last output after timing. No stored vendor answers
  enter the computation. The unmodified production baseline and the older PR 1 have
  different implementations. Avoid testing the latter as the report baseline.
- Debian Linux x86-64, EPYC 9V74, rustc 1.100.1 (20ddd01716a87c0fcf06ae4752d85a4abc15bcdf),
  NumPy 2.3.5. Local Rust comparisons use edition 2021, -O, codegen-units=1 and
  llvm-args=-align-all-functions=6, without cargo features or LTO. Cargo correctness
  checks use release settings with fat LTO. Native FMA only enabled explicitly for
  the additional diagnostic adapter. The report's hardware, binaries and quiet-host
  controls could not be reproduced. No thermal sensor was visible here.
- Use LP64 OpenBLAS pthread 0.3.29 and Intel oneMKL 2026.2.2 GNU runtime for this
  comparison. Export KB_OPENBLAS and KB_MKL as absolute paths to their shared objects.
  Set MKL_INTERFACE_LAYER=LP64, MKL_THREADING_LAYER=GNU, MKL_DYNAMIC=FALSE and
  OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 before the table
  driver configures either library. Use a matching loader path. Projection builds
  need OPENBLAS_LIB_DIR, MKL_DIR and BLIS_DIR for linking. See [hashes](binaries.sha256).
- Native BUW handoff package Bismuth-BUW-Em1-CPU-v2.zip has SHA-256
  6530a707101e70cb3e80779efd1cf59af73182dc2d9ff351fad93d3c86843f40.
  The private offline package uses draft #2 at a2abe3897666962c395d8613ec0f252960e29bbf. It builds both libraries plus an
  instrumented baseline and supports an independent reference on supplied Stage 3
  files. One local one-CPU size 160 smoke test used 12 comparison processes plus
  the instrumented check. All passed. It has never run under BUW Slurm here.

## Directories and first table checkpoint at 2576601

Use full git checkouts with the relevant remote branches fetched. The scripts expect
sibling directories named work (the PR 1 comparison checkout), em (a disposable
a62b6a0 checkout containing the runner), verify (a copy of work/comparisons/em1),
solve (clean ffa60e1) and project (another clean ffa60e1).
The scripts assume Bash and GNU/Linux. To regenerate from scratch keep only the
scripts and Rust sources in verify or move generated logs out first. Start in em.

```bash
python3 ../verify/adapter.py
bash ../verify/build original 6
bash ../verify/tablebuild original 6
python3 ../verify/solver.py
bash ../verify/solbuild original 6
mkdir -p ../verify/dual
cp ../verify/original/libbismuth.rlib ../verify/dual/
bash ../verify/solbuild dual 6
# In the disposable checkout only, bring in the two draft #2 source files.
git restore --source=257660161d59b6b33ad1a90b181727f0c29507a7 -- src/cholesky.rs src/complex.rs
bash ../verify/tablebuild bins 6
python3 -B ../work/comparisons/meson/check_dot.py
python3 -B ../verify/checklong.py
cargo test --release --offline --locked
cd ../verify
export PYTHONPATH=../work/comparisons/meson
python3 -B fixtures.py .
original/table/bench_openblas gen --data control
bash series 378751 607321 control
bash batch
mkdir refs
python3 -B ../work/comparisons/meson/full_reference.py refs generate \
  378751/378751 607321/607321 751388/751388 751389/751388 751390/751388 \
  751391/751388 751392/751388 751393/751388
python3 -B controlref.py
python3 scores.py refs
```

For instrumentation run python3 instrument.py ../solve profile from verify. Build
profile/src/lib.rs as bismuth and bench_openblas.rs linked to that rlib using
the same two rustc commands as tablebuild. Use profile/table/bench_openblas,
then bash attribute-run. The alternate radix trial applies radix.py to the draft #2
checkout, followed by bash ../verify/tablebuild radix 6. Use job for a single call.
For the compensation diagnostic run probe.py in verify, then fastprobe and more
through bash after python3 -B holdout.py. Run python3 trialscore.py refs. The
first diagnostic used fastprobe without -C target-feature=+avx2,+fma and wrote
probe/bench_openblas for demo. Its per-table time labels are unused. Rely on
the actual per-flag costs and independent errors.

## Solvers and projections

Work from verify. Obtain [openQCD 2.4.3](https://luscher.web.cern.ch/luscher/openQCD/openQCD-2.4.3.tar.gz)
from the authors. Use the SHA-256 in solver.sha256. configure.py writes only in
that disposable source tree. makeoq-local uses GCC, Open MPI 5.0.7 headers
and libmpi.so.40. Change the build CPU and local header path as needed. Keep
the upstream recommended AVX, FMA3 and OpenMP flags. Pin one rank per core.
The source input is little-endian complex double and requires one MPI rank
per spatial domain, time decomposition only, as configured here.

```bash
mkdir fields
(cd fields && ../original/bench_openblas && sha256sum Em1*)
dual/solve/bench_openblas matched --mode export --nrhs 1 --bc per --quark charm
tar xzf openQCD-2.4.3.tar.gz
python3 configure.py
bash makeoq-local
bash oqrun sap0 per_charm_sap 1
bash oqcheck sap0 per charm 1
bash bsolve single per_charm 1
bash schedule
python3 dflconfig.py
bash makeoq-local
bash light
```

The timing-only deflation edit is applied after the charm runs. guard.py monitors
available memory on this host. It stops only the process group it starts, reserving
about 1.4 GiB. It cannot determine a scheduler's cgroup limit. Verify allocation
memory independently before trying any deflation case. The unmodified Ns=28 setup
is selected by names other than dfl12. Use ample RAM for it. Never treat a lower
Ns result as a substitute.

Run bank.py in verify and compile bank.rs against original/libbismuth.rlib with
the same rustc flags as solbuild into bank/bench_openblas. Run its prep subcommand
with --cnfg fields --data operators --banks-only 1. This regenerates only the
operators and two basis files. The original Stage 1 propagators are absent.
In project apply python3 ../verify/panel.py for the rejected wide trial and run
bash ../verify/projectbuild. Use python3 project.py from verify. Restore project
to draft #3, then run bash finalproject and python3 repeatproject.py from verify.
The small manufactured solver trial applies solver-trial.patch to a disposable
solve checkout, compiles into solver/libbismuth.rlib and uses bash checksolve.

For the comparison-only GPU plan, run python3 gpu_trial.py ../em/gpu/dirac_gpu.cu trial_gpu
from verify. It writes the trial file and header only. On CPU compile simulate.cpp
with g++ -std=c++14 -O2 -Wall -Wextra -pedantic -o bench_openblas. Running that binary
checks the indexing model. See [GPU.md](GPU.md) for the later object builds. Native execution is outstanding.

For the separate reconstruction change, start from the clean solver checkout
at c840aaaa57e06c9e5993bf85fe5c4dbae03ba94c. In solve run bash ../verify/reusebuild
and cargo test --release --lib --locked --offline. From verify run
taskset -c 7 python3 checkreuse.py, bash memory and then bash open4.
Use a fresh memory4 directory name or remove your old test directory first.
The last step uses the same four exported columns for openQCD. Do not mix
these results with the one-column periodic files.

## Revised verifier and independent accuracy checks

Use the directories, data and settings above. First generate the two projections
and operator banks. From verify, with PYTHONPATH pointing at comparisons/meson,
run python3 -B stress.py, bash stressrun and python3 stressscore.py. Keep
the original bins executable for comparison. [Additional hashes](late-binaries.sha256).
In separate disposable copies of 2576601, apply either radix.py or rows.py
then use tablebuild with tag radix or rows. In verify run bash radixrun,
bash rowsrun, python3 benchvariants.py and bash invrun.

Check out #2 as refine next to verify. Use bash ../verify/tablebuild isolated 6
from refine at 8a169eae6df17a7f2951ea2827a9c53e30c98a74 and the same command with
tag combined at a2abe3897666962c395d8613ec0f252960e29bbf. The combined timing
label denotes both verifier optimizations on #2 alone. Leave refine at this
second revision for all later experiments. Run python3 -B ../verify/checkisolated.py
there. In verify use the following commands, each with a fresh results directory.

```bash
bash recheckinv
bash latestinv
bash isolatedrun
bash combinedrun
python3 -B finalscore.py isolated-results combined-results
bash replay
python3 -B finalscore.py replayed
bash protectbuild
bash protectrun
python3 -B protectscore.py
bash reprojectrun
python3 -B reprojectscore.py
python3 -B exactcheck.py
OPENBLAS_NUM_THREADS=1 python3 -B exact.py
```

The two projection diagnostics require AVX2 and FMA. Measure only the extra
per-cell costs in those diagnostic logs. The original harness summary labels
are inapplicable to this mode. Cases must use the seeding, shape and operator
orders above. The exact oracle is restricted to the flagged moderate inputs.

For the combined release test use a disposable clean ffa60e1 checkout, apply
the source diffs of #2 at a2abe38, #3 at 54fbd45 and #4 at c840aaa relative
to that base, verify latest.sha and run cargo test --release --locked --offline.

For widths 1 through 8, run bash widthbuild and taskset -c 5-6 python3 -B widths.py
in verify after the earlier projection builds. Use python3 widthscore.py widths.csv
to summarize. The interrupted run used the narrower original driver. For the
rejected range scan run bash scanbuild, taskset -c 5-6 python3 -B scanrun.py
redirected to scans.csv, then python3 scanscore.py. Use a disposable project
directory at 54fbd45. Frame and solution hashes are in the raw rows.

For the normal exponent experiment, keep refine at a2abe38 and start in verify.
Run bash normalbuild, bash normalrun, python3 -B fresh.py with comparisons/meson
on PYTHONPATH, then bash freshrun, bash controlrun, bash longrun and bash revisit.
Use python3 -B finalscore.py once per results directory (norm-results,
fresh-results, control-results and long-results). The revisit directory uses
python3 -B revisitscore.py to retain all seven samples.

For the scale checks, use a solve checkout at 8306d744297cf8fff48e3a74d5a68a17845deb43.
Build the older reuse folder at c840aaa and run checkreuse.py before switching
heads. From verify use bash tinybuild reuse, bash scalebuild, taskset -c 6
python3 -B scalecompare.py redirected to scale-ordinary.csv and python3 -B
tinycheck.py. [Scale binary hashes](scale.sha256).

For solver sensitivity, keep the ffa60e1 original library, the exported
openQCD solution directories, regenerated fields and operator files. First
run bash tolerancerun and python3 -B tolerancescore.py. Then run bash
lighttolerance and python3 -B lightscore.py. The projections require NumPy
extended arithmetic. The comparison reads solutions in lexicographic order
after the 28-byte openQCD header, or from the raw Bismuth export. Timings
exclude file export and the additional full residual check.

For the handoff check use a fresh GPU kit directory after the prepare step.
Place bridgefixture.py and bridgecheck.py next to tableinputs.py in its
verify directory. Make offline there point to the CPU kit working directory
with its built previous and candidate binaries. Use the same vendor runtime
environment as the CPU kit and set the affinity in bridgecheck.py to the
four allocated CPUs. From that verify directory run the following without
Python optimization (the checks require assertions).

```sh
python3 -B bridgefixture.py
python3 -B bridgecheck.py synthetic-check/for-cpu > bridgecheck.csv
```

These files are artificial. Keep this directory separate from native results.
The output depends on extended complex precision and the little-endian layout.

## Exact vector trace and three vendors

Keep the previous combined build at a2abe38, original build at ffa60e1,
[adapter](adapter.py), inputs, archived captures and extended references as
above. Copy this directory's comparison scripts to verify. Use sibling
directory digit for #2 at 9dcb75b0bbc9c9061cbc7ed542be4ccc2bc49c14. Its
numerical code is identical to e4fd7cb. Commands below use a four-core
allocation on 1–4 with a separate controller and no other benchmark running.
Adapt literal CPU IDs in all scripts to the actual allocation. The BLIS
adapter targets Debian x86-64 BLIS 2.1 pthread with LP64 CBLAS and 64-bit
dim_t. Supply that file as KB_BLIS. Use the same oneMKL GNU LP64 settings as
the original run. No vendor library is linked to the production code.

```sh
cd digit
bash ../verify/tablebuild dig6 6
cargo test --release --locked --offline
cd ../verify
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_DYNAMIC=FALSE MKL_THREADING_LAYER=GNU MKL_INTERFACE_LAYER=LP64
export PYTHONPATH=../work/comparisons/meson
bash checkparent
bash blisbuild
taskset -c 6 python3 -B digitproof.py ../digit/src/complex.rs check6
taskset -c 6 python3 -B digseeds.py
taskset -c 0 python3 -B digistrun digit-fresh dig6 584117/256/2/3/new 2394441/340/2/3/new 706033/416/2/3/new 2468977/532/2/3/new >digit-fresh.csv
bash digitseries >digitseries.log
python3 -B digitreport.py digit-primary.csv digit-batch.csv digit-control.csv digit-fresh.csv
```

With the earlier protected/alternate build from reprojectrun, run
`bash digitnewaccuracy`, then `python3 -B digitinside.py >digit-inside.csv`
and `python3 -B digitbound.py >digit-bound.csv`. The latter reads the earlier
alternate-results, new-alt and inside directories. See [the report](DIGITS.md)
for eligibility, exact checks and limitations. The [build hashes](digit-build.sha256)
and [new input hashes](digit-inputs.sha256) supplement the previous manifests.
Compiler path or module changes may affect binary hashes. Re-check the actual
vendor path and runtime getters rather than relying on the fixed 24-thread label.

For BLIS set BLIS_DIR to the directory containing libblis.so.4 as well.
After the above tests, run the following in verify with the same environment.
Keep output paths fresh. The last three programs compare new estimates while
asserting that the captured bytes are unchanged. The separate estimates
never qualify the ordinary outputs for the strict timing gate.

```sh
export KB_BLIS="$BLIS_DIR/libblis.so.4"
bash digitrepeat >digitrepeat.log
python3 -B digitweak.py >digit-moderate.csv
python3 -B digitcrowd.py >digit-crowd.csv
python3 -B digitplateau.py >digit-plateau.csv
python3 -B digitweakbound.py >digit-threshold.csv
bash digitpathbuild
taskset -c 0 python3 -B digitpathsrun.py path-4096 4096 >digit-alternate.csv
bash digitadaptiverun
bash digitnormrun
taskset -c 0 python3 -B digitunseen.py >digit-unseen.csv
```

Use #2 at 9dcb75b for phase attribution. After the other comparisons finish,
run `taskset -c 0 python3 -B digitphase.py >digit-phase.csv`. The table
adapter logs one warmup, one measured call and the times of each stage.
The phase run checks the exact capture against the previously ranked run.

For the rejected local tile experiment update the sibling digit to d95e006.
Use `bash digitlocalrun` and then `python3 -B digitlocalcheck.py` in verify.
For the multiple-path diagnostics keep the paths/norm build and the path-norm
captures from the numerical snapshot. Run in this order.

```sh
taskset -c 0 python3 -B digitmany.py norm >digit-many.csv
taskset -c 0 python3 -B digitenergy.py >digit-energy.csv
bash digitaxisrun
bash digitcrossrun
```

These last checks overlapped a separate correctness build and only test accuracy.
The second and third scripts use the first script's inputs and original captures.

After digitcrossrun run `bash digitforcerun` for the diagnostic that recomputes
every pair. No measured reference enters the selection or computation.

To reproduce the combined correctness run, start with a clean copy of d95e006.
Apply only the diff of src/complex.rs from ffa60e1 to 54fbd45, then the diff
of src/dirac/solver.rs from ffa60e1 to 8306d74. Check digit-stack.sha256 from
the root of that copy. Run `cargo test --release --locked --offline` with
three build jobs, three test threads and single-threaded OpenBLAS.
