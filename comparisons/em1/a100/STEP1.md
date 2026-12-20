# A100 Step 1 — does Bismuth deliver 16 fresh answers sooner?

Implemented screen, 17 December 2026. No new cluster result. One CPU
preparation job and two single-A100 jobs; no pooling across jobs. Keep production, Supervisor and Manager unchanged.
This is a full-equation solve test, not an 800-column distillation test.

## Decision and clocks

Rank the time from **16 new host inputs in a common layout to 16 complete,
checked host answers in that same layout**. Include layout conversion both
ways, transfers, solver, reconstruction and internal accuracy checks. Exclude
one-time setup, source generation, file I/O and the independent post-run
checker. Inputs must be ready in RAM; no hidden prepack or deferred copy.
Also report separately (a) solve API elapsed with native buffers ready,
(b) actual first delivery with setup, and (c) verification and process time.
Do not compare a device timer to a host timer. Do not construct a first-use
time by adding medians. A method can win one clock and lose another.

Job 23657072 measured repeated calls, not these fresh deliveries. Its
best tested QUDA widths were 16: 62.6848 vs 46.4439 ms/input for Charm,
177.4400 vs 185.2097 for Light (QUDA vs Bismuth). The old Light API gap
is 7.7697 ms/input. It is not the acceptance threshold for this new test.

## Allocations and provenance

- Build once on a CPU worker (short, 16 cores, 64 GiB, 20-minute limit).
  GPU job one runs a tiny preflight first, then diagnostics. GPU job two
  ranks only if preflight passed. A late diagnostic failure cannot erase
  a valid ranking. Jobs may get different cards: compare ranked methods
  only within the rank allocation, never against diagnostic times.
- For each GPU job reuse the proven request: zim_gpu, gpushort, one A100, one task, 16 CPU
  cores, 96 GiB RAM, 01:00:00. One MPI rank, one GPU process active at
  a time. Bind to the assigned CPUs. No simultaneous GPU workloads in
  the test. Capture model/UUID, free and total memory, driver, GPU sharing,
  clocks, power/thermal limits, PCIe link width and generation, CPU mask,
  NUMA layout, memory-lock limit, module list and Slurm job record.
- Export Bismuth a6025adcb013e7e336016ea53e12cea1e58495c5 with git archive.
  Compile the library and CUDA shared object from the same export for sm_80.
  Do not link the earlier d10eafb library from HOME. Use a private runtime
  directory. Record hashes of source archive, driver, build commands,
  shared objects, executables, schedule, configuration and linked libraries.
  Verify loaded library paths in the running process. Use a separate hash
  for diagnostic timer instrumentation; never label it the clean build.
- QUDA c1224c5881a3cd947952de7ebf817319b9a6af61, same sm_80 MPI build
  and test-utility link flags as the retry. Check the runtime via the actual
  mpirun environment, including GCC 14.3 libstdc++ path (not /lib64);
  CUDA 12.9.1, OpenMPI 5.0.8, Rust 1.88. Record deviations. One fresh,
  job-private QUDA_RESOURCE_PATH, shared sequentially, not one per width.
  Report initial tuning separately. Do not time a tuning miss as warmed work.
- Create a unique private work directory. Write JSON lines, flush per
  trial, keep partial logs and all failures. No automated resubmission.
  Rehearse locally and rerun on site before ranking. Exercise all nine
  Charm rivals, three Light rivals, both clean Bismuth masses and all four
  diagnostic buffer/packing variants on 16×8³. Use a separate tuning directory
  with tuning disabled for this correctness-only exercise. Verify sign and
  layout controls, runtimes, NaNs, permuted lanes and CPU worker count.

## Physics and fresh inputs

- Two distinct generated 48×24³ fields: Bismuth GaugeField::thermalized
  with beta 5.8, 12 sweeps and the two independent seeds in the schedule.
  Write each once in periodic openQCD format. Both programs read the same
  bytes. Record SHA-256 and plaquette. Reject repeated field digests.
  No gauge transformations of the same field counted as independent.
  An authorized real ensemble would be a separate validation, not a silent
  replacement. These seeds do not establish physical Light behavior.
- Wilson–clover, mass +0.15 or −0.33, cSW 1.769, periodic space and gauge
  links, antiperiodic fermion time (apply sign once). OpenQCD spin basis,
  no initial guess, no recycling between sources, full double-precision
  inputs and outputs, relative tolerance 1e-10, iteration limit 1500.
  Log iteration conventions; Bismuth polynomial applications and QUDA
  iterations are not interchangeable units. Mode 4 is a requested policy:
  gpu/dirac_gpu.cu:1156 can switch to FP32 on stagnation. Count mode
  transitions in the instrumented build. The clean ABI does not expose
  them. Never describe a requested mode as proof all steps used it.
  Keep that production policy, not an external retry with another solver.
- Use deterministic time-slice sources, not prior solutions. For each
  batch_id form four complex spatial color vectors with independent ±1
  real and imaginary parts. For vector j=0..3, SHA-256 the ASCII string
  "BI266:<batch_id>:<j>" without quotes or newline. Interpret the first
  eight digest bytes little-endian as the initial gauge::Rng seed. Visit
  x,y,z,color,real/imag in that order (last fastest); draw one u64 per
  component, high bit 1 gives +1, else −1. Scale by 1/sqrt(2*3*24^3).
  Use time slices 8, 16, 24 by scored block; diagnostics use slice 16.
  Lane 4*j+s puts vector j into spin s=0..3 and zero elsewhere.
  These are synthetic inputs, NOT computed eigenvectors. Hash actual
  ordered bytes per lane and batch. Require equality across methods in
  a block, distinct scored lanes and no reuse in later scored blocks.
  Warmups use slice zero and prepend W to the batch ID. Never score them.
  Tiny checks divide scored slice indices by four. Batch fingerprints are
  SHA-256 of the concatenation of the 16 binary lane SHA-256 digests.
- Before ranking each field and mass apply both full operators to the
  same nontrivial dense test vector spanning the temporal seam. Require
  finite relative L2 disagreement <=1e-10. Verify the direction mapping,
  clover normalization and temporal sign. A sign-flipped negative control
  must fail. Test the reference on permuted and nonfinite outputs too.

## Matched layout and memory

Canonical host arrays: FP64 [16][663552][4][3][2], real then imaginary.
Even sites then odd; index = parity*331776 + floor((((t*24+z)*24+y)*24+x)/2).
The traversal in src/dirac/mod.rs and the paired QUDA driver agree. This
is not openQCD disk order. Convert files outside both clocks. Verify the
permutation and both round trips bit-for-bit with distinct site/lane tags.

QUDA gets sixteen pointers directly to these arrays, QUDA_DIRAC_ORDER,
CPU input/output location. Bismuth gets parity halves of [site][24][16].
Pack and unpack by non-overlapping site ranges across at most 16 CPU
participants including the caller. Use blocked transposes writing contiguous
output, not independent writers to adjacent lanes. Include all worker joins.
If a GPU transpose is tested later, charge every upload and conversion.
Do not add a pointless transpose to QUDA.

Allocate canonical and native buffers before scoring, initialize every page,
record allocation cost and actual memory type. Use the same allocation policy
for both libraries' host-facing arrays. Rank page-locked buffers, including
QUDA's caller pointers. Use dirac_gpu_alloc_pinned / dirac_gpu_free_pinned
or the same cudaHostAlloc flags. Keep the buffers alive through the final
stream completion. Do not form Rust references to uninitialized doubles.
A failed pin is a recorded failure, not permission to label pageable results
as pinned. QUDA may use internal staging; do not assume direct DMA.

One array is 2,038,431,744 bytes. Input plus output is 4,076,863,488 bytes.
With separate native and canonical pairs Bismuth may need 7.594 GiB pinned
before runtime staging. Measure high water marks, free staging before
the next process, and keep the original input immutable for validation.
A 50 ms one-way CPU transpose needs at least 81.54 GB/s aggregate reads
and writes, before write allocation. Neither this goal nor the transfer
savings are measured. Check a copy-only loop at the exact sizes in each
direction with the same buffers, verify a round trip, and report it outside
the ranking. Do not subtract a modeled bandwidth from measured solves.

## Methods and execution order

Use the companion A100-schedule.csv verbatim (order defined below). Each row handles ALL 16 sources, not just
one tile. Rotate method order across three blocks; reverse it for the
second field. Alternate mass order. Use the same input bytes for every
method in a block. Bismuth is not timed once and reused for all blocks.

Reconstruct the schedule without the companion files:

- Fields f=0,1 use seeds 0x526601, 0x526602. Loop over k=0,1,2 then
  f=0,1. Visit charm then light when k+f is even, light then charm
  otherwise. Batch ID is R followed by f, lowercase mass initial, k
  (example R0c0). Start with Poly8, then for widths 1,4,16 in order
  append MG, BiCGStab, GCR (Light: MG only). Rotate left by
  floor(k × list_length / 3), then reverse if f=1.
- Diagnostic IDs use D0, mass initial, k=0..3. Visit Charm then Light,
  all four blocks per mass. Number the (native memory, conversion)
  choices 0..3: pageable-serial, pageable-parallel, pinned-serial,
  pinned-parallel. Order is (0,1,3,2) plus k modulo four. The extra
  repeatability calls are nested in the k=0 pinned-parallel visits,
  logged with distinct repeat IDs, not separate scored rows.

Solver contracts:

- Both masses: Bismuth Poly8 mode 4 width 16; QUDA two-level GCR + MG
  at widths 1, 4 and 16. Preserve the previous default MG setup, record
  resolved values including levels, vectors, blocks, cycles and precision.
- Charm additionally: QUDA BiCGStab AND GCR without MG, each at widths
  1, 4 and 16. QUDA FP64 outer, FP32 sloppy/refinement, FP16 MG
  preconditioner only. GCR restart 8; reliable delta 0.1. No claim about
  untuned alternative precisions or the fastest possible QUDA configuration.
  Light comparisons are specifically vs two-level MG.
- Use a fresh process for each method visit to avoid parameter leakage and
  competing GPU allocations. Both QUDA paths use DIRECT_PC, MAT_SOLUTION,
  even-even, mass normalization, no reconstruction at high precision,
  reconstruct-12 for sloppy links, full clover and inverse. Non-MG must
  call setInvertParam, not setMultigridInvertParam. Set inv_multigrid
  false, choose the solver explicitly, disable inner preconditioning,
  and skip every hierarchy creation, setup and destroy call. Restore the
  openQCD gamma basis after the helper. Report actual resolved parameters.
  Use invertQuda at 1 and invertMultiSrcQuda at 4/16, no split grid,
  num_src and num_src_per_sub_partition both equal width. Check every
  tile immediately; do not rely on residuals from only the last tile.
- Before each scored visit complete setup and one unscored warm delivery
  on disjoint data in the same process, then run one scored fresh batch.
  Keep setup and warmup on record. Count all 84 ranked batches (60 Charm,
  24 Light), or 1,344 returned answers. These are 12 distinct matched
  batches, not 1,344 independent observations. Each rival gets six pairs.
- In the diagnostic allocation run a separate unranked 2×2 trial on field one for both masses:
  ordinary vs pinned native buffers crossed with serial vs blocked-parallel
  conversion. Keep canonical buffers and solver fixed. Allocate and pre-touch
  all buffers. Use the same diagnostic data across four variants in each
  block, balanced order over four blocks. 32 diagnostic batches. Compare
  pinned vs ordinary holding conversion fixed and conversion vs serial
  holding memory fixed. Count input and output conversion separately.
  Log first-touch costs of the old harness separately if reproduced.
- Budget check: use measured compilation, tuning, setup, warmup, full
  validation and per-method pilot costs to project remaining work. Reserve
  five minutes for log collection. The old 12:44 job does not prove this
  larger matrix fits one hour. Reassess after the first complete block
  of both masses. Measure verification cost with independent sources
  assigned across the allocated CPU pool. Do not write every full spinor
  to shared storage. An orderly run has 116 scheduled visits plus four
  nested repeats, and one separate warmup per visit: 236 batch deliveries
  to validate, 3,776 solutions, excluding preflight. With five minutes
  reserved the ranking has 39.29 s/visit on average including tuning.
  Log verification for each visit and remaining time estimates after the
  first complete pair of mass blocks. Estimates retain setup (even cold
  tuning) and are not guarantees. Never start another visit in the reserve.
  If time runs out, preserve the partial data and report
  INCOMPLETE. Never shrink the grid, skip a rival or drop answer checks
  to claim a complete screen. Separate ranking and diagnostic completeness.

## What to time and verify

1. Use a monotonic wall clock. Drain previous work before timing. Start
   when canonical inputs are ready; end only after canonical outputs are
   ready for CPU use. Record pack, solve API, unpack, and complete elapsed
   directly per batch. For QUDA count every tile and its required status
   checks. Report seconds to first identical delivery including setup
   separately. Record preparation, allocation, file I/O and validation
   outside these clocks. Do not sum medians.
2. In a separate diagnostic build place CUDA event pairs on the actual
   Bismuth stream around H2D, input scaling/RHS formation, Schur solve,
   odd reconstruction, full D application plus residual reduction and
   any unscale, and D2H. Keep the solver's existing inner clock nested,
   not additive. Reuse events, resolve after required synchronization;
   no added synchronization between stages. Time host copy calls too:
   pageable stalls may occur on the host. Record wall time not covered
   by events; do not equate it with PCIe. For QUDA report its host clock
   and available profiler components, unavailable fields as null.
3. Record Bismuth mv, rst, return code, max error and internal time for
   each batch. Record QUDA iter, true_res per tile and status. Check
   nonfinite values before any maximum. Repeat one identical diagnostic
   input three times per mass with the same pinned-parallel variant outside
   the scored schedule to assess variation; reuse its first diagnostic
   observation plus two extra calls (four extra batches across masses).
   Record counts, answer differences and residuals. Do not infer the
   cause of variation from a timer alone.
4. Independently recompute ||b-Dx||2 / ||b||2 for each original input
   and returned full solution, outside the clock, with the CPU FP64 full
   operator (src/dirac/solver.rs true_rel_residual), never the projected
   output or solver's internal estimate. Validate finite, nonzero b and
   finite answers before reduction. Check all 16, including warmups and
   diagnostics; require <=1e-10 and successful status. Check the input
   digest after the call. Keep initial guesses zero and reject fallback,
   missing, duplicate, reordered, unfinished or failed records. Retain
   failure details; a failed rival is not a Bismuth win.
5. For each visit log phase, field/source hashes, mass, block, order,
   method, width, precision, allocation type, device, timing fields in
   milliseconds per batch, counters, all residuals, memory peaks, answer
   hashes and validity. Keep raw samples and worker stderr. Record a
   final manifest of versions, binaries, logs and expected vs actual IDs.

## Decision rule

Divide each full delivery by 16. For each mass, field and fixed QUDA
method/width, take the median of the three within-block ratios
Bismuth/QUDA. Publish raw times, medians, ranges and every comparison.
The largest ratio is the hardest rival. Never select a different fastest
time per individual pass. Report the same analysis separately for API time.
A screen lead requires every required ratio <1 on both fields; a 10% time
lead requires every ratio <=0.90. A split outcome stays field-dependent.
Do not convert this small screen into a statistical or production claim.
Mark a mass INCOMPLETE if any required row or independent check is missing.

Only then design the resident 800-input comparison: identical vectors,
formation, solves, projection, return and checks on both sides. Keeping a
basis on the GPU does not prove equivalence of inputs, solver or projection.
No CPU campaigns, adaptive management, new solver or automatic job submission
are part of this design.
