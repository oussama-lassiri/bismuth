# Bismuth | BUW CPU comparison kit

**Private research pilot, December 2026.** This archive contains Rust source from an
unmerged Bismuth PR and benchmark adapters. Share only with authorized collaborators.
No checkout, GitHub access, install, internet, privileged access or remote upload needed.
No vendor binaries or physics data included. Use an authorized allocation. The job
requests one node, one task and four physical CPU cores. It does not request GPUs.

## Start here

Use the [PLEIADES Slurm instructions](https://pleiadesbuw.github.io/PleiadesUserDocumentation/).
Check the partition and local rules if using another BUW system. Load Linux x86-64 or
Arm64 **rustc**, a system linker, Python 3.9+ with NumPy, taskset, ldd and a shared
**LP64 OpenBLAS** module before submission. Tested locally with rustc 1.100.1, Python
3.12 and NumPy 2.3.5. Use a recent stable Rust with edition 2021 support.
No compilation or benchmarking on login nodes. From a shared project directory run

```bash
unzip Bismuth-BUW-pilot.zip
cd bismuth-buw
sha256sum -c SHA256SUMS
sbatch run.sbatch
```

The smoke job checks the installation and the whole data path at small sizes.
It takes two Bismuth builds and one vendor build through projection, single-table
and six-table tests. **Smoke timings are unsuitable for performance claims.**
After it finishes, inspect the Slurm log and unzip the small result archive there.
A successful process exit does not mean every library passed the numerical check.
The small synthetic batch deliberately retains difficult cases. On the local x86 pilot
the candidate and previous build matched bitwise and both missed the strict target
on three batch entries. No tested vendor passed the whole batch. Keep these misses.

## Matched experiments

Load compatible LP64 oneMKL and BLIS if available. Request only engines actually
installed. The example fails if a requested library is missing. To select a module
with a nonstandard search path, export OPENBLAS_LIB, MKL_LIB or BLIS_LIB as the
absolute path to the specific shared object and make its dependencies visible.
MKL uses LP64 and GNU threading. Never substitute ILP64. No silent fallbacks.

```bash
sbatch --time=00:40:00 run.sbatch --mode full --suites projection --vendors openblas mkl blis
sbatch --time=00:40:00 run.sbatch --mode full --suites table --vendors openblas mkl
sbatch --time=02:00:00 run.sbatch --mode full --suites batch large --vendors openblas mkl
```

Use one job at a time. Time requests are estimates. Check local limits first.
Repeat on a fresh allocation of the same CPU model. Keep the same seed across builds
and use another seed as a holdout, e.g. --seed 913057. For scaling, request cores with
sbatch --cpus-per-task=16 and append --threads 1 4 8 16 to the script arguments.
Use --passes 8 for more paired trials. Record node sharing, thermal observations
and module versions separately. Keep repeated results even if they disagree.

Each engine gets a clean process for every pass. Pairs reverse order, subsequent
pairs rotate it. Every call uses the same matrices, affinity mask, thread ceiling,
precision and requested outputs. Actual worker utilization may differ. All builds use
the same Rust flags. Vendor libraries use their installed CPU dispatch. Timers include
workspace growth and packing. Cold is the first call, warm is the median of three calls
per process and then the median across passes. Inputs, output allocation, file I/O and
reference generation are outside the timer. Peak RSS includes the process and inputs.
Scratch is caller-retained table storage. Thermal counters are read-only and optional.

## What to return

Review and return only the bismuth-MODE-RANDOM.zip result for each job by an approved
channel. It contains summary.csv, raw.csv and run.json with hardware, versions,
checksums, masks, errors and timings. No inputs, solution arrays, user names, job IDs
or hostnames are intentionally collected. Input digests and failed entry indices can
still identify research data. Obtain permission before returning them.

Read the candidate and previous rows side by side for each case and CPU count.
Check failed=0, stable=True and matches_previous=True for the candidate.
Investigate any mismatch before accepting a speedup. The fastest passing vendor
is the lowest warm median among tested stable vendors with no strict errors.
NONE means no qualifying vendor. NA thermal data means unknown. Repeat any result
with a thermal warning. Inspect individual paired times, cold startup and memory.
The scripts never assert overall superiority or change a hardware gate.

## Data contract

Synthetic full mode uses a 200-mode Fourier basis with random phases, random
solution columns, synthetic signed-adjoint tables and an unrelated random 1300
control. The batch shares the first source bank. Each entry is compared against
NumPy complex extended precision with a 1e-12 relative threshold, no floor.
A zero reference requires exact zero. Extended precision is still finite.
For authorized existing arrays, keep the data on site and run only supplied suites

```bash
sbatch --time=02:00:00 run.sbatch --mode supplied --data /absolute/input/directory --suites table batch --vendors openblas mkl
```

Use a private executable temporary directory with space for inputs and binaries.
The runner snapshots data in a temporary directory, removed after a normal exit.
Use little-endian column-major files without headers. Complex values are pairs
of f64 real and imaginary parts. All files must be finite and immutable for the job.

| File | Expected contents |
|---|---|
| projection.bin | Complex 41472 × 200 basis then 41472 × 4 or 41472 × 64 solution. Tests width 4 and, when available, 64 with A†B. |
| table-800 | One 800-side table input as below. |
| batch-800.0 through batch-800.5 | Six 800-side files. Only file 0 supplies the source operators for all six. Supply the intended reverse matrix in every file. |
| table-1300 | Same table contract at n=1300, selected by --suites large. |

Table order is forward and reverse n × n matrices, then 28 complex blocks of
side n/2 (sink then source, seven Paired then seven Cross per bank), then 14 real
diagonal vectors of length n (seven sink, seven source). Paired applies the same
block to both halves. Cross maps (x,y) to (By,−Bx). The output is minus the
trace of sink × forward × source × reverse. Index = sink + 21 × source,
zero-based, with batch offset 441 × table. Validate physical conventions before use.

This pilot measures downstream CPU kernels. It does not run Dirac inversions,
openQCD, QUDA, distributed communication or a full Em1 configuration.
Supplied mode says where the data came from. It cannot certify ensemble provenance.
