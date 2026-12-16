# Bismuth • BUW connected-table benchmark v5

16 December 2026 · private offline CPU kit · use only on an authorized allocation.
This tests the connected correlation table in the December report. The timing starts
with projected propagators and ready operator banks. No ensemble, proprietary data,
compiled programs or vendor runtime is included. Keep data and captures on site.

## 1. Smoke test first

Extract the ZIP on project storage and enter Bismuth-BUW-Em1-v5. Use Linux x86-64
with AVX2 and FMA, rustc 1.100.1 (20ddd0171, LLVM 23.1.5), a system linker,
Python 3.10+ and NumPy with extended precision. On Slurm, load the appropriate
local modules first. Set the paths to the actual LP64 shared libraries.
The runner uses GNU threading for oneMKL. Do not mix in ILP64 libraries or
set LD_PRELOAD. A single supported vendor is enough for a plumbing test.
The oneMKL question requires oneMKL. BLIS is optional and requires a verified
64-bit dim_t build with LP64 CBLAS and KB_BLIS_DIM64=1.

```bash
umask 077
sha256sum -c --quiet SHA256SUMS
export KB_OPENBLAS="$(realpath "$OPENBLAS_LIB_DIR/libopenblas.so")"
export KB_MKL="$(realpath "$MKLROOT/lib/intel64/libmkl_rt.so")"
sbatch run.sbatch smoke --out smoke-1 --quick
```

Paths vary by module. Set KB_MKL directly if the runtime is in lib/ or versioned.
Unset missing libraries. Wait for the first job to finish building before launching
another job in this folder. Use a new folder for a new build. The first job builds
seven bench_openblas executables. They use the same release flags and budget.
The default job requests four physical cores, 10 GiB and three hours.
Adjust time/account/partition to local policy. Run on compute nodes only.
On an already allocated, bound node use `bash build.sh` once and then
`python3 run.py smoke --out smoke-1 --quick`. No submission occurs on extraction.

Inspect smoke-1/return/results.csv and run `python3 review.py smoke-1/return`.
Quick mode has two opposite orders, one first call and one warm call each.
It always leaves the timing decision open. A smoke success cannot verify physics.
Run `python3 -B test_restore_tables.py` on an allocated node to test input conversions.

## 2. Establish what the input represents

Read SCIENCE.md with the data owner. Use absolute paths. HASHES must come from
the provider independently of this run. It is a JSON object mapping 21 basenames
to lowercase SHA-256 digests of the **original** seven blocks and fourteen bank
files. Never hash substitute data to label it original. ROOT is a fresh path with
an existing parent. Use either command below on a compute allocation.

```bash
python3 restore_tables.py --blocks "$BLOCKS" --operators "$OPS" --expected "$HASHES" --out "$ROOT"
# Alternative if both full source-time arrays are available
python3 restore_tables.py --tau "$TAU" --operators "$OPS" --expected "$HASHES" --out "$ROOT"
```

The two commands are alternatives. Choose one. Both use the hashes of the extracted
blocks. The runner rechecks all 28 files including derived reverses before and after timing.

## 3. Measure on two independent allocations

Use the same node type, physical CPU IDs, compiler, libraries and thread count.
Reserve nonoverlapping runs. Execute the following block once with R=1, then
again with R=2 after the first allocation finishes. Use the same physical node
for matching whenever possible. Run each job separately. For the report's
24-core budget use the example below. Run another series with different output
paths and four cores for scaling if desired. A BUW AMD host is a different cell
from the report's i9. Never divide times from different hosts.

```bash
R=1
sbatch --wait -c 24 run.sbatch single --data "$ROOT" --expected "$HASHES" --out "one-$R"
sbatch --wait -c 24 run.sbatch batch6 --data "$ROOT" --expected "$HASHES" --out "six-$R"
sbatch --wait -c 24 run.sbatch control --out "control-$R"
```

If original files are unavailable, run `sbatch -c 24 run.sbatch stress --out stress-1`
and the control instead. Stress uses generated cancellation-prone n=800 data.
Control uses the archived random n=1300 generator. Neither tests Em1.
Allow time for a single-thread extended-precision reference after timing,
especially for six tables. Keep each whole output directory, including raw
captures and reference.csv outside return/. A failed numerical test retains evidence.

## 4. Review the results

```bash
python3 review.py one-1/return one-2/return
python3 review.py six-1/return six-2/return
python3 review.py control-1/return control-2/return
python3 check_staging.py "$ROOT" one-1/return six-1/return
python3 check_staging.py "$ROOT" one-2/return six-2/return
```

For the optional independent site reference described in SCIENCE.md, run the
following for each R. This extra check detects layout, sign and operator mismatches
even if the local numerical implementations share a convention.

```bash
python3 site_check.py --data "$ROOT" --expected "$HASHES" --site "$SITE" \
  --single "one-$R/return" --batch6 "six-$R/return" --out "site-errors-$R.csv"
```

Review exit 1 means a failed check or exclusion. Exit 2 leaves evidence unresolved.
Missing thermal counters, changed hashes, inconsistent leaders and incomplete returns
cannot support a hardware verdict. Supplied data always needs independent provenance
review. A strict pass requires every complex entry within 1e-12 relative error.
At zero only exact zero passes. Review extremely small entries with a stronger
reference if extended precision is inconclusive. The December combined tolerance
and this strict rule answer different questions.

The integrated candidate is PR #31, commit ed741822a159459be7322b2c0131d30ba836e149.
Previous uses the numerical source of 4c86b70. Prior, candidate, related and stream
are historical checkpoints in revisions.json. Compensated is an experimental
algorithm. The separate instrumented previous run reports triggered components
and verification time. Its output must match previous exactly. Exclude its timing.

Read first_call_ms in each log for the first calculation including scratch growth.
median_ms is per whole job of one or six tables after warm-up. For full mode each
process has five timed calls in each of four alternating rounds. process_sec includes
startup, data loading, source conversion, computation and capture. Peak is process
high-water RSS, including runtime and input. Compare first calls separately from
warm calls, keep the fastest eligible vendor schedule per cell and inspect all
rounds. A ratio above one for vendor time divided by integrated time favors
integrated. Never count the reference calculation or profiling pass as production.

## Reconstructing from GitHub

The ZIP is ready to build. For a full local clone with the six revision objects
instead, run `python3 comparisons/em1/buw5/materialize.py . /new/kit` from the
repository root. This offline step restores the pinned source snapshots and
checks each digest. Use the resulting directory as the extracted kit.
