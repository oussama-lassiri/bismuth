# The Bismuth supervisor

For the current opt-in crate, checkpoint records, automatic restart and array jobs, see [campaign 268](../../campaign/README.md).

For an implementation handoff, read [Bismuth cooperative runtime](COOPERATIVE_SYSTEM.md). It traces a four-team physics calculation through the scheduler, defines the Rust and CUDA contracts, and includes two runnable Rust clients.

For the coordinating manager, see [adaptive teams](MANAGER.md) and [the historical 263 cluster replay](PLEIADES-MANAGER.md). The earlier 262 package below tests the local supervisor only.

An optional part of the application, not a background service. The old Rust and CUDA entry points still work without it. The campaign manager can also divide a report into groups of columns. It does not schedule individual GPU instructions.

## Use it

Create one `Supervisor::new(retained_answer_bytes, optional_private_directory)` per machine and GPU environment. Use the same instance across departments. Call `submit(mode, job, compute, inspect)` on the calling thread. The computation returns an `Output` or an error. Check the numerical contract on **every** delivery in `inspect`. The library also rejects non-finite entries and wrong lengths. A caller-held answer is immutable; `view()` borrows the whole table and `select(rows, cols)` returns a smaller analysis without repeating the parent calculation.

- **Observe** runs the requested worker without joining, storing, switching or replaying anything. **Advise** also records what it would suggest, not a claim of time saved. `events()` holds the last 256 attempts. Elapsed time includes waiting, inspection and any file publication. Transfer counts are worker-reported, not measured bus utilization. Retained bytes are sampled before admitting a new answer.
- **Auto** starts in observation. After three successful matching samples on the preferred route, it enables active management. It can also join a pending or retained active result. **Active** opts in directly. Change back to Observe at any time. No other callers are silently opted in.
- For interchangeable workers set `flexible`. Provide normal examples on **both** CPU and GPU; the manager never runs a second calculation just to train itself. It compares recent median costs, with a 10% margin and an estimate for a busy worker. It tries the other route once on failure. Mark hardware-dependent or bit-exact work inflexible and put the implementation in the ID.
- One active CPU job and one active GPU job may run at once from separate calling threads. Identical pending requests wait for inspection. A failure or panic releases the reservation and wakes waiters; a panic still unwinds on its original thread. Don't call submit recursively or create circular waits. Call `project` for dependencies: list prerequisites before their consumers. The earliest deadline propagates to prerequisite work. Ties prefer shared work, then input order. The project driver calls each stage in order on the calling thread and stops on failure. Use independent threads for independent projects. No new thread pool or service to install.

## What counts as identical?

Supply the 32-byte digest of a canonical immutable input manifest. Include actual data or their content digests, the operation, dependency identities, ordered sources, geometry, mass, precision, boundaries, conventions and reproducibility contract. Do **not** substitute a pointer, filename, time index, job number or label. The manager additionally keys on shape and exact tolerance bits. A timing class groups comparable costs, **never** results. Start fresh when the hardware or allocation changes. The example's fixed IDs are valid only inside its private, single-fixture, non-persistent runs.

The byte budget limits retained answer payloads, not caller-owned answers, temporary files, in-flight work, solver memory or all RAM. It keeps at most one answer per KiB of budget, and at least 256 if their payloads fit: each costs a few hundred bytes of bookkeeping beside its payload. Eviction removes the least recently used cache reference, never a reader's copy. Optional disk files contain tolerance bits and a checked MesonTable record with input ID, dimensions and checksum. Publishing uses a temporary file and rename. A missing, damaged or rejected file is recalculated. Once both routes are measured, expensive reads can be skipped. Use a private, trusted directory with a disk quota; this is neither authentication nor an automatic disk cleaner. Coordination of pending work is within one instance, not across processes.

## GPU experiment

See [bench_openblas.rs](bench_openblas.rs) for CPU and CUDA workers and [the C API](../../gpu/distill_series.h). Bind the series symbol to the matching live context via `Cuda::new`. The series borrows one fixed set of patterns. Device allocations are scoped to that call under the context lock. The old entry point never assumes the host pointer is unchanged. Set `basis_budget=0` to force one slice at a time. Optional `group_returns` uses at most 64 MiB per grouped buffer and falls back to one delivery at a time when space is tight. The measurement of delivery time includes GPU work that the CPU waited for; the counter is not the number of GPU stalls.

On an allocated CUDA machine with Rust, Cargo and nvcc, run from the project root:

```sh
bash comparisons/supervisor/run.sh
```

The runner inherits CPU affinity. It builds for sm_80 by default, checks the compiler spill reports and runs two generated fields, each with starting times 0 and 3. It tests a partial final batch, streaming, changed data at the same address, failed solves and independent CPU agreement. Six rounds alternate forward and reverse order. Each timed trial creates and destroys a fresh GPU context; CUDA driver initialization, field generation and reference generation are outside timing. Legacy/observe/share/group each deliver **one** two-start report. Twice/reuse each deliver **two** identical reports with both checked against the CPU result. Only the latter pair tests the benefit of duplicate demand. These are not measurements of a research group's reuse rate, openQCD, QUDA or a production ensemble.

## Optional PLEIADES replay

The standalone `pleiades-supervisor.tar.gz` for f4604bb contains the source, checksums and a one-A100 job. It was extracted and its runner tested locally, not submitted. Save it in Downloads, then in Windows PowerShell:

```powershell
$cluster = '<user>@<pleiades-login-node>'
$file = Join-Path $HOME 'Downloads\pleiades-supervisor.tar.gz'
if ((Get-FileHash -Algorithm SHA256 $file).Hash -ne 'adeadcef5ca69f52559a1ec1994d0e23d9e8316dd88aac3cdd57c0c76d081de2') { throw 'Download missing or changed' }
scp $file "${cluster}:~/pleiades-supervisor.tar.gz"
if ($LASTEXITCODE -eq 0) {
    ssh $cluster 'set -e; cd ~; echo adeadcef5ca69f52559a1ec1994d0e23d9e8316dd88aac3cdd57c0c76d081de2  pleiades-supervisor.tar.gz | sha256sum -c; w=$(mktemp -d ~/supervisor.XXXXXXXX); tar -xzf pleiades-supervisor.tar.gz -C $w; cd $w/supervisor; sha256sum --quiet -c SHA256SUMS; sbatch --output=$HOME/bi-supervisor-%j.log profile.sbatch'
}
```

Look for two `SUPERVISOR PASS` lines and `SUPERVISOR COMPLETE` in the resulting job log. Don't treat this as the original 200-vector job.
