# Stage 1 GPU comparison trial

[Original basis experiment](PROJECTION.md) and [input provenance](SOLVERS.md).
These changes apply to a disposable copy of the exact 4c86b70 CUDA source.
No GPU was available. No solve, convergence improvement, device memory measurement
or speedup on Hopper, RTX 5080 or QUDA is implied by a compile or an index test.

## Use the idle residual and pinned host space after each solve

The original host loop downloads one projected sink, synchronizes, then scatters
the result on the CPU. At 48 sinks by 50 batches this is **2400 result copies
and 2400 explicit post-copy stream synchronizations**. The second comparison
variant [groups those projections](group.py) in the solver's separate residual
and pinned staging allocations. The context lock is held, the full solve's
own stream has completed its residual check, the solution is separate, and the
last group is drained before starting another solve. The original maximum
residual, failure return path, solve order and solver tolerances remain in place.

Each existing allocation has 24 doubles per half-volume site per workspace
column. The maximum projected slice occupies 8 doubles per vector per active
column. With at least two time slices, at most three times the spatial volume in
vectors and workspace width at least the requested width, at least one result
fits. Use the smaller of the physical time extent and the computed capacity.
The last group and shorter final solve use their actual lengths. The [same
host code](projection_group.hpp) computes target offsets and scatters each
mode, spin, column and time in the [CPU test](groups.cpp).

[Results](groups.log) cover 102816 small layouts, 16384 capacity cases and
the full 48 × 800 × 800 coordinate array for one source. The large case uses
9,830,400 bytes of each 1,019,215,872-byte existing allocation. The schedule
would download 50 groups, still 491,520,000 bytes. It does not remove other
synchronizations, the host scatter or the solve cost. Basis upload accounting
remains 292,493,721,600 bytes at four slots vs 325,140,480,000 originally.
Extra device residency or delayed resource errors can still affect execution.

## What compiled

The initial machine lacked CUDA. A private, checksum-checked compiler setup
later built **objects only** for SM 90 and SM 120. [NVIDIA redistribution
manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.2.1.json),
[toolchain](toolchain.txt), [package hashes](cuda.sha256),
[object hashes](gpu-objects.sha256). The original, basis-only and grouped
versions each emitted both architectures. [Extracted device images](device.sha256)
were byte-identical across all three versions per architecture. The two
diagnostic variants were also compiled for SM 90 with identical device images.
This check does not exercise host synchronization, external cuBLAS work, memory
lifetimes or live solver behavior.

Reproduce from verify after the earlier steps. Use the unmodified benchmark
checkout for the GPU headers. The local compile used the NVIDIA 13.2.1
cuda_nvcc, cuda_crt, cuda_cccl, cuda_cudart, libnvvm and cuda_cuobjdump
Linux x86-64 packages plus the official NVIDIA linux-64
libcublas-dev-13.4.0.1-h7153656_0.conda headers. Set CUDA_ROOT, CUBLAS_INCLUDE
and CUOBJDUMP to the toolkit directory, header directory and executable.
The local scripts pin a single available CPU for compilation. Adapt to the
allocation. The test binary uses assertions.

```bash
python3 -B group.py ../em/gpu/dirac_gpu.cu group_trial
python3 -B audit_gpu.py ../em/gpu/dirac_gpu.cu audit_base
python3 -B audit_gpu.py group_trial/dirac_gpu.cu audit_group
mkdir grouped
g++ -std=c++14 -Wall -Wextra -Werror -pedantic -O2 groups.cpp -o grouped/bench_openblas
grouped/bench_openblas
bash gpucompile
bash auditcompile
bash elfcheck original trial_gpu group_trial audit_base audit_group
python3 -B testgpucheck.py
```

## Native run still needed

On a single allocated device, use a matching installation including the
runtime and cuBLAS library. Use SM=90 for Hopper or SM=120 for RTX 5080.
Build the checksum-matched host runner and original production library as
described in [REPRODUCE.md](REPRODUCE.md). Check node rules and CPU affinity,
ensure only one GPU is visible, check actual clocks and temperature before
each run, and keep GPU, CPU and NUMA placement fixed. The original CPU host
reached 100 °C and logged package throttling in every CPU leg. Reject a
throttled or noisy comparison. No system-setting changes.

```bash
SM=90 bash gpublink
python3 -B gpu_pair.py per charm results1
```

Default mode prints a plan after checking the field hash and runner. Only on
an authorized compute node, add --execute to the second command to run.
Repeat separately with per light, opn charm and opn light, using fresh output
directories and independent allocations. Keep the same driver, library versions,
batch width 16, solver mode 4, limit 1500, tolerance 1e-10, GPU budget and
source ordering. Two periodic source slices require 5,898,240,000 bytes of raw
results per comparison. One open slice requires half that. Keep inputs private.
The report's pinned basis requires about 5.93 GiB of host memory by itself.

[Driver](gpu_pair.py) runs two untimed diagnostic processes first. [Checker](gpucheck.py)
requires ordered full FP64 residuals for all 800 RHS per slice, status, batch maximum,
iteration and restart consistency and identical finite output bytes. It then
compares original, grouped, grouped and original in four new processes. Each
timed run also checks its output against the diagnostic baseline. Read cold and
warm slices separately. Keep transfer, setup, projection, file and solver times
distinct. Run on a quiet allocation, inspect missing telemetry and any competing
load. This script logs telemetry and does not enforce the original quiet-host gate.

Both dry-run shapes and the parser tests passed here. Dynamic linking, instrumented
execution, real convergence, CPU/GPU agreement, thermal checks and all device
timings remain open. The [QUDA](https://github.com/lattice/quda) comparison still
needs a matched gauge, phases, clover construction, sources and independent full
residual. Include multigrid tuning and setup and compare both one-use and reuse.
Do not require cross-library bit identity. The bit check here is specific to
changing only the scheduling of a fixed implementation.

## GPU file format to CPU tables

[Artificial fixture](bridgefixture.py) and [input extraction](tableinputs.py)
exercise the two independent periodic charm files. Each 800 by 800 matrix has
just one complex entry at (0,0), encoding both times. The independent
[check](bridgecheck.py) reads the regenerated operator diagonals, reconstructs
the rotated source and sink factors and evaluates their outer product times
the scalar pair. This distinguishes the independent reverse matrix in the
single case from conjugation in the batch. It cannot certify permutations
away from the origin. Use the full layout tests above too.

[All four engines](bridgecheck.csv) passed 441 single entries and 2646 batch
entries each. All 245 and 1470 expected zeros stayed zero. Largest nonzero
relative difference was below 2.45e-16. The two Bismuth versions produced
identical bytes. This checks host file exchange only. The sparse artificial
values are unsuitable for performance or physical conclusions.

Private offline package SHA-256 values for this check

- Bismuth-BUW-GPU-check.zip `e7c777cd9ec589baf372f9be79d2e4149fd2c4984335731453727228f2cb7250`
- Bismuth-BUW-Em1-CPU-v2.zip `6530a707101e70cb3e80779efd1cf59af73182dc2d9ff351fad93d3c86843f40`

## 15 December 2026 · Overlap basis upload with sink projection

[Lookahead generator](prefetch.py) and [host checks](prefetch_check.py).
This is a separate comparison candidate. It has not been compiled with
nvcc here or measured on a device. The earlier SM 90 and SM 120 builds
above apply only to their recorded revisions.

The grouped design streams into a single replaceable slot. When three or more
slots fit and the full basis does not, this variant pins the source and uses
two alternating replaceable slots. Reverse the variable part of the scan at
each batch boundary. That lets both last uploads serve as the first two
variable projections of the next batch. With 48 time slices and four slots,
50 batches still require 48 + 49 × 44 = 2204 basis uploads, 292,493,721,600
bytes. This equals the minimum for that slot count if every batch consumes
every slice once. The historical code uploaded 325,140,480,000 bytes.
Neither model measures bus activity.

Enqueue the next upload on a separate nonblocking stream. The next write
waits for all previous reads of its slot, then the current gather and GEMM
can run while that different slot is filled. The next gather waits for
the copy. [CUDA event semantics](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)
bind each submitted wait to the state captured at submission. Drain both
streams on cleanup. One or two slots and full residency use the original
grouped schedule. The solver, precision and residual checks remain unchanged.

On this CPU the extracted loop passed 178,880 schedules with immediate and
deferred copies, all sources, 1–64 slices and every legal capacity. The existing
scatter test passed 102,816 layouts, 16,384 capacity checks and the full
48 × 800 × 800 coordinate test with 50 downloads. Forcing both slots to the
same address failed the ordering test and the diagnostic header check.
The host simulation does not establish hardware overlap, device lifetime,
error handling, convergence, throughput or precision.

Use a separate clean copy of the comparison directory for each variant.
In the lookahead copy substitute this for the original group generation
and diagnostics. The directory name keeps the native runner's manifest
compatible. Keep this variant's results separate from the older grouped run.

```bash
python3 -B prefetch.py ../em/gpu/dirac_gpu.cu group_trial
python3 -B prefetch_check.py group_trial
python3 -B audit_gpu.py ../em/gpu/dirac_gpu.cu audit_base
python3 -B audit_gpu.py group_trial/dirac_gpu.cu audit_group
sha256sum group_trial/dirac_gpu.cu group_trial/schedule.hpp group_trial/projection_group.hpp audit_group/dirac_gpu.cu
```

Expected hashes in that order

```text
48a3d1e5dca485edbae3ab9b72a1f1e93ddc88de25fd8fa0d5f2483d430bc5ab
f4a6a9f83331ae3a9d46bc2e5f86c226fec623085bf0556c75b66e91ddb3f74e
49edab2016084921431aad420ae9883f328cf7504d80260d39ef99fadca6113e
7406c1c2b332a540cc18a5566c78075479efde4679a8705a610e1153ff3b0e74
```

Use the native link and paired driver steps above in each clean directory.
Check device residency, allocation fallback, transfer overlap and clocks on
the actual device. Repeat against both the previous grouped build and
QUDA under matched memory, solver and residual conditions before ranking.
