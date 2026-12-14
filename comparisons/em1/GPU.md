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
