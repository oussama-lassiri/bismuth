# Campaign 268: resumable GPU distillation

The unit of recovery is a **projected strip of source columns**, not an entire calculation or a CUDA kernel. One worker can finish a strip and stop; a different process can use the result. No duplicated requests or simultaneous start are required. No MPI service, broker or watcher runs between jobs.

## Which build?

* [bismuth-core](../core/Cargo.toml) defaults to the numerical engine. The scheduler is not in its default module graph. It owns the CPU pool, passive thread-local timers, Dirac operators and column projection.
* [bismuth-campaign](Cargo.toml) depends only on that local core, re-exports its numerical types and adds [supervisor](../src/supervisor/mod.rs). The dependency is one-way. No new external crates. Source is shared with the legacy façade, not copied. The repository's root package still enables its legacy façade by default. Existing code compiling core directly can use `--features supervisor` for the older namespace. For new clients use `bismuth_campaign::supervisor`; do not combine separate scheduler instances expecting them to share in-memory state.
* CUDA remains a separate shared library. [run.sh](../comparisons/supervisor/run.sh) compiles it, rejects reported nonzero spills and links the optional Cargo binary. No CUDA requirement for the Rust library tests. The kernel math is unchanged from the 267 experiment.

From the repository or extracted kit root:

```bash
cargo test --manifest-path core/Cargo.toml --release --locked --offline -- --test-threads=1
cargo test --manifest-path campaign/Cargo.toml --release --locked --offline -- --test-threads=1
# Only inside an allocated GPU environment with CUDA and a compatible host compiler:
bash comparisons/supervisor/run.sh --build-only
python3 comparisons/supervisor/recovery.py
```

The Python test force-stops only its own new GPU child and writes only temporary test records. It exercises restart, bit damage, a clean rerun, concurrent producers and the CPU reference. The [Rust tests](../src/supervisor/manager/campaign/tests.rs) also exercise short tail columns, an interrupted child process, missing workers, a rejected inspection and reuse by the original graph.

## Data path and invariants

1. Construct one immutable `Series`, then `Campaign::new(&series)`. The fingerprint covers the input values and both operator precisions, geometry, boundaries, neighbors, basis, logical width and iteration budget. A changed input produces a new identity, not a stale hit. Use `Job.id` to separate algorithm or reproducibility contracts. Exact tolerance, dimensions and strict CPU/GPU route are part of the task identity. A team, timing hint, device ordinal or rank is not.
2. [Campaign::checkpoints](../src/supervisor/manager/campaign/checkpoint.rs) takes a private directory, start times and a Job. It uses the same Graph and Plan as `run` and `stream`. Every unique solve leaf is selected once in first-request order. Downstream gathers and contractions remain available through the normal graph; they are not computed on every producer. For a strict GPU job use `preferred: Route::Gpu, flexible: false`. Production uses the preferred route only; it does not substitute a fallback.
3. `produce(Assignment { rank, workers, deadline }, open_gpu, inspect)` visits indices where `index % workers == rank` first, then missing work elsewhere. Rank is zero-based. It checks the optional monotonic deadline between strips. A single worker can finish everything even if others start late. The GPU context is opened only on the first miss. The basis stays resident while memory permits. The worker does not collect every other rank's answers.
4. Under a lease it rechecks the exact stored record. Valid locally assigned hits and new answers must pass the supplied strip inspector. On a miss the worker solves and checks the full equation before projection. A nonfinite result, wrong dimensions, failed residual or rejected strip cannot be published. A report inspector **cannot** reconstruct a full spinor residual from the projection. The supplied launcher trusts the numerical worker for that check. The generated fixture additionally compares every projected real/imaginary component with the CPU result (absolute error below 1e-9).
5. `Progress.completed` counts newly published strips, `stolen` is a subset, `restored` counts checked hits. Busy and deferred entries are **not verified**. A producer's successful return is never a completion certificate. `verify(visitor)` is a streaming reader of the expected set. Only its successful return proves all records were present and passed the structural checks and visitor. A failed visitor may have consumed a prefix; use idempotent downstream writes. `records()` lists expected names, not validity. See [the complete client](../comparisons/supervisor/resume.rs).
6. Each part describes `start, first, count`. For dimension D = 4 × vectors, the complex value at sink time t, source column first+j and sink row r is `values[(t*count+j)*D+r]`. The file is the same tolerance-prefixed, SHA-256-protected BISMES01 record as the manager uses. A strip is flattened as one column. The final verifier prints the record map. A verified strip can feed another campaign request with the same operator, job contract, width and store.

For 48 × 24³, 200 vectors, 48 starts and logical width 16: 38,400 sources, 2,400 strips of 9,830,400 bytes of values each. Allow 23,592,960,000 payload bytes plus 100 bytes per record, filesystem overhead, builds, scratch and any downstream reports. One verifier holds a strip at a time in addition to inputs and decoding buffers. This is sizing arithmetic, not a measured full-scale run.

**Stored strips do not name the build.** Their names hold the inputs, shape, tolerance and route, not the library's revision, and neither the launcher nor the verifier checks it. After updating Bismuth or unpacking a new kit, use a new directory; an old one returns the old results as current ones.

## Who may take over?

[Lease](../src/supervisor/manager/lease.rs) stages a directory containing a unique owner token, then renames it onto the record's .lease path. It requires atomic same-filesystem rename that cannot replace a nonempty directory. A losing worker defers. Removal targets only the exact old token; removal of the directory works only if empty. A delayed cleanup cannot remove a new owner's marker. No distributed flock or elapsed-time ownership assumption is used.

On Linux, same boot and PID namespace plus an absent process or changed process start tick establishes local death. Ambiguous owners stay blocked. That includes this same machine after a reboot or power failure: the boot ID has changed, and an ID of the machine would not settle it, because cloned machines and container images share one. A run that fails for this reason names the `.lease` folder, its process and its host. Once you know that the owner no longer runs, delete that one folder; a lease with wave `-` is never freed otherwise. Foreign workers are reclaimable only after retirement of their unique wave. The supplied launcher records the array and final job IDs; Slurm's afterany dependency on the **whole array** fences the final repair even after worker failure or cancellation. On later submission it checks earlier job records and chains unresolved dependencies. Do not manually create retired markers, reuse wave IDs, run the batch script out of sequence, or mix legacy writers into this directory. Unsupported legacy .busy entries block rather than being guessed stale. The generic replicated manager backs off on busy work; the independent producer simply moves on.

[Storage](../src/supervisor/storage.rs) writes a unique temporary file, syncs it, renames and syncs the directory on Unix. A crash can leave unpublished staging files. They are never answers. An interrupted uncommitted strip may run again. This is not exactly-once execution, authenticated storage or backup. Use one trusted account and private volume, keep a separate backup, and confirm the filesystem implements the required rename/sync semantics. Do not clean up a live store.

## Learning without changing the result key

[GPU session](../src/supervisor/manager/campaign/gpu.rs) tests physical widths 16 and 8 for a logical width of 16. The first cold invocation and short tails do not train. Three ordinary and three split strips are measured; a greater than 10% median reduction selects the split. After 24 uses it reconsiders. The [114-byte history](../src/supervisor/manager/campaign/gpu/history.rs) stores a scope digest, phase, choice, six measurements and a digest over the other fields. Partial trials survive a restart and skip another cold measurement. Corrupt or mismatched hints are ignored. Concurrent writers can lose timing samples, never numerical checks. History writes are best effort.

Normal persistent managers use environment ID and device index; change environment when hardware or code changes. Explicit `Gpu::remember_width` overrides that default. The array runner derives platform from GPU model/driver, kit source manifest, compiler and architecture. The campaign fingerprint, basis budget and tolerance further partition the history. No transfer of a choice to an unrelated field. Disable adaptive width and version the job identity for bitwise contracts. A width win is not proof of scheduling speedup.

## PLEIADES

Use the self-contained kit with REVISION and SHA256SUMS. On the login node, from its extracted root, choose **one** submission:

```bash
# Generated 16 × 8³, 12 vectors, three distinct starts, no duplicate demand.
bash comparisons/supervisor/submit-resume.sh "$PWD/store"
```

For external data instead, supply STORE GAUGE BASIS N M0 CSW. Example invocation with caller-defined absolute paths and parameters:

```bash
WORKERS=3 bash comparisons/supervisor/submit-resume.sh "$store" "$gauge" "$basis" 200 "$mass" "$csw"
```

The external path reads a periodic openQCD gauge file, uses anti-periodic temporal fermion boundaries, Poly8, iteration budget 600, tolerance 1e-10, and all starts. BASIS is headerless little-endian pairs of f64 real,imaginary values in [time][vector][spatial lexicographic site][color] order, color fastest. Input owners must validate orthonormality, conventions and physical provenance. File length, gauge format, finite inputs, checksums and residuals do not establish that the eigenvectors belong to the desired field. The external path reports cpu_reference=false; this is not an independent physics certificate. Do not edit inputs between allocations.

The [submitter](../comparisons/supervisor/submit-resume.sh) schedules two array members by default, then one [repair/verifier](../comparisons/supervisor/resume.sbatch). Each requests one A100 for up to 59 minutes, 16 CPU cores and 32 GiB host memory. No synchronized start. A clean final check needs no GPU solves but still reserves the GPU allocation. If records are missing or damaged, the final job makes one repair pass, then verifies again. A failed final check is incomplete. If that allocation also dies or runs out of time, repeat the original submit command against the same directory. There is no unlimited resubmission. Use a fresh directory for a different build; retain all wave records for restart.

```bash
cat store/wave-*.job
squeue -u "$USER"
grep -hE '^(PRODUCED|INCOMPLETE|COMPLETE)' store/*.log
```

Require a successful final job and its own COMPLETE line. Do not infer completion from an old log or an empty queue. The generated test must say `COMPLETE verified=9 cpu_reference=true`. No A100 scaling, multi-node storage throughput, production representativeness or solver superiority is established by the local replay.
