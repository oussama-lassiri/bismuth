# The manager: how to use it

For independent allocations and a single final reader use [campaign 268](../../campaign/README.md). This page describes the in-process task graph and its replicated cluster mode.

This is an opt-in library service, not a system daemon. The original APIs stay available. Use [Campaign](../../src/supervisor/manager/campaign/mod.rs) when departments want different physics reports from one field. It splits a calculation into column groups, not individual GPU threads.

## One campaign, different orders

1. Build the operator and immutable basis once. Call `Campaign::new(&series)` once per input set. It fingerprints the actual operator (including both precisions, clovers, neighbors and boundary flags), basis, geometry, width and iteration limit. Hash stripes have a fixed order independent of the number of threads. The request list replaces `Series.starts`. Use a stable `Job.id` for additional build and reproducibility conventions.
2. Submit `Request::Slice` for every sink from one start, `Sink` for one ordered pair, or `Connected` for a meson table from two ordered operator banks. The last request needs **both** propagation directions. The manager builds the dependency list: solve and project strips → gather requested matrices → contract on CPU. Overlapping requests share the same strips even if their final reports differ. A single-sink request still projects the other sinks in each strip.
3. Give `Campaign::run` a CPU team for assembly and the permitted GPU workers. For CPU-only work use `run::<()>` with a CPU job and `|_| unreachable!()` as the unused GPU initializer. See the [complete CUDA caller](campaign.rs) and [CPU examples](../../src/supervisor/manager/campaign/tests.rs). The worker enforces the full equation tolerance before handing back projected data. The manager checks size and finiteness. Your inspector runs on each requested final report, including disk hits. It cannot infer a full spinor error from a projection.
4. Use `run` for all-or-error results in request order. For large jobs use `stream` with a fallible callback on the coordinator thread. It receives (request index, checked report) in completion order; previous deliveries stand if a later one fails. With zero retention, final payloads go away after delivery and any last dependent. Live parents, queued outputs and scratch are separate from the admission budget.
5. The GPU worker owns its uploaded basis for one dispatch session. A small budget or low free space selects streaming. `Gpu::new` is unsafe: bind the matching operator, current device, context, function and owning guard. Never move a live upload to another context. The C interface is in [distill_series.h](../../gpu/distill_series.h). Existing slice and series interfaces never keep uploads across calls.
6. In Auto or Active, each GPU starts at the configured width unless it restores a compatible width history. For complete strips wider than eight, it excludes the first measurement, compares three ordinary strips with three done in half-width groups, and adopts the smaller grouping only if its median elapsed time is over 10% lower. It revisits this after 24 more complete strips. These are real solves, not extra training jobs; probes still have a cost. Tails do not train. `Stats.operations` records full and half calls. To require a fixed width disable `Gpu.adaptive_width`, pin the route and change the reproducibility ID. Workers never interrupt a running kernel.
7. For 48 times and 200 vectors, one 16-column strip is 9,830,400 bytes; a full start is 491,520,000. The default 1 GiB pool admits two complete starts, not eight. `max_item_bytes` independently limits a single answer (default unlimited within the pool). Use streaming rather than asking to hold all 48 outputs.

### How much demand actually overlaps?

Set `manager.capture_demand = true` before dispatch. On success call
`stats.write_demand(writer, |d| d.leaf)?` for one run and analyze the CSV with
`python3 comparisons/workload.py trace.csv`. This counts original requests for
solve strips, including ones combined across teams. The identifiers are hashes,
not the field data. Treat them as private. This measures demand, not time saved:
it records acceptance times, not individual solve or transfer intervals. Do not
count copies of the same request list from different machines as extra demand.

For a single-process demo after building, set `BISMUTH_STRIP_TRACE=trace.csv`
on the `bench_openblas --campaign --medium` invocation only. Use a fresh filename.
The first automatic run writes the trace; the timed comparisons do not.

### Cooperating machines

Use `Manager::slurm(environment, retained_bytes, directory)` inside an srun step, or `Manager::cluster(environment, retained_bytes, directory, rank, size)`. Each participating process runs the same plan, with a different timing writer ID and the same **trusted, private** directory. It favors its own part, limits advance claims to twice its local worker count and can pick up unclaimed work. Each participant gets all requested outputs; this costs shared reads and does not divide a single spinor across machines. The service does not reserve nodes, read unrelated files, or bypass the cluster scheduler.

Busy claims retry with jitter, backing off from roughly 20 ms to at most 2 s. The next busy result after the default 600 s timeout fails the group, also if the owner is alive and still computing: set `peer_timeout` above the longest single task. Time alone never authorizes takeover. A SHA-256 trailer now covers the exact tolerance and complete encoded table, including its CRC. This detects accidental damage, not hostile edits. Older records lack the trailer and are cache misses. Use a fresh shared directory for a new build. Nothing checks this: stored results are named after the task, not after the build, so after any update of Bismuth the old directory returns old results as current ones. Another environment ID is not enough, it only separates the timing files.

The packaged [Slurm replay](campaign.sbatch) defaults to a single A100. Submit from the unpacked kit with `sbatch comparisons/supervisor/campaign.sbatch`. To test two allocated nodes instead use `sbatch --nodes=2 --ntasks=2 comparisons/supervisor/campaign.sbatch`. The two-node test checks the sum of performed work across ranks. Neither test runs a rival or uses production data.

## From requests to teams

1. Give each requester a team number. Use `manager::matrix::Matrices` for column-major complex inputs, ordered sums, products and selections. This builder names input matrices by their actual contents. Or provide `Task` records to `Manager::run`: `job.id` must identify the operation, its version, conventions and **all** immutable inputs outside the plan. Use `digest` or stream a canonical encoding through `Manifest`. Never use an address, filename, display name or source time as a content ID. Length-prefix variable fields.
2. List prerequisite indices in operand order. The manager combines their identities with the operation ID, shape, exact tolerance bits and interchangeability contract. Earlier indices only. A task may have several consumers. Deadlines travel back to shared prerequisites. All terminal results and explicit `deliver` results return in original order.
3. Identical work sets share a lead supervisor. As remaining work halves, the manager looks for newly equivalent teams and retires redundant leads without cancelling active inspections. Partial overlap shares only the common steps. Two consecutive backlog observations above current staffing add one CPU helper, up to the configured cap. Three empty observations can park an idle helper. The manager releases remaining helpers at group completion. Workers only receive new assignments after completing the previous one. An isolated slow calculation does not by itself earn more inspectors.
4. CPU supervisors load saved answers ahead of the compute queue, inspect new or restored answers, and publish them. Inspection runs for **each** requester, including shared reports. A stalled or failed worker cannot publish an unchecked result. A failed flexible attempt may retry on another device. An unwinding worker cancels the group and releases claims. Failures are not training samples.
5. For a live application use `inbox(capacity)`, clone its Department handle for independent producers, and call `serve` on the owner thread. The queue is bounded. The manager collects requests up to the chosen count and delay; indices in each envelope are local. Replies in a group are all-or-error. A request with a task that cannot run at all (invalid, over the admission budget, or for a worker that is not there) gets its error alone and leaves the others in the group unharmed. Close all senders to stop. No detached threads remain. The service keeps answers and learning between groups; device contexts belong to their worker thread for one group.

### Example: two analyses, one shared prefix

The first analysis asks for (A+B)+C, the second for (A+B)+D. There is no need to identify the common addition manually.

```rust
use bismuth::supervisor::{Mode, manager::{Manager, matrix::Matrices}};
let mut requests = Matrices::default();
for (team, tail) in [(1, &[[5., 0.]]), (2, &[[7., 0.]])] {
    let a = requests.input(team, 1, 1, &[[1., 0.]]).unwrap();
    let b = requests.input(team, 1, 1, &[[2., 0.]]).unwrap();
    let c = requests.input(team, 1, 1, tail).unwrap();
    requests.sum(team, &[a, b, c]).unwrap();
}
let mut manager = Manager::new(1, 1024, None);
let expected = [1., 2., 5., 3., 8., 1., 2., 7., 3., 10.];
let result = requests.run(&mut manager, Mode::Auto, |i, z| {
    z == [[expected[i], 0.]]
}).unwrap();
assert_eq!(result.stats.avoided, 3); // A, B and their sum
assert_eq!(result.reports.len(), 2);
```

This does not regroup floating-point expressions. (A+B)+C is not assumed to be A+(B+C). The manager cannot look inside an arbitrary opaque callback. Expose useful reusable steps in the plan. The `monitor::watch` helper records counts and inclusive times for high-level Bismuth calls on its thread, including nested calls. It does not inspect raw operands, redirect arbitrary in-place operations, or monitor unrelated processes.

## Device and memory policy

- Observe and Advise execute preferred-route work without joining or caching answers. Their statistics expose common steps. Auto can immediately coalesce proven duplicates, but normally keeps the requested device until there are at least three verified timing samples on both alternatives. It can fail over if a device fails or is unavailable. Active permits immediate distribution, including to unmeasured devices. **Use Auto for ordinary work.** During calibration pass real examples on each eligible device. The manager does not manufacture extra numerical jobs for training.
- Use one Device per independently available CPU team or GPU. The worker initializer must select the correct device and create its context on that thread; arbitrary device numbers do not allocate hardware. CPU libraries may already use their entire thread pool. Use one CPU team unless other resources really are independent. GPU and CPU results may differ within the requested tolerance. For bitwise reproducibility use a fixed implementation and include all relevant settings in the identity.
- Recent successful per-task times (median of up to nine of the last 512 samples) guide device choice. The manager considers outstanding work and requires a 10% margin before switching. Timings exclude device initialization and separate inspection. A short job can still lose. Use separate environment IDs for hardware/build/allocation combinations. Timing snapshots are checksummed; a damaged one is ignored. Use distinct writer IDs for simultaneous peer processes to avoid overwriting timing histories. The result directory may be shared.
- Only declare a group when the worker supports batching the jobs together. The maximum batch defaults to eight. A separate admission budget (default 1 GiB) caps unverified result payloads; a larger single job is refused before execution. Change `max_in_flight_bytes` if needed. Retained answer payloads have their own budget; it keeps at most one record per KiB of budget, and at least 256 if their payloads fit, because each record also costs a few hundred bytes of bookkeeping. Neither limit covers all resident memory: live dependencies, final answers, worker scratch and GPU buffers still need space.
- Use a private, trusted directory with atomic directory creation and rename visible across machines. The first process claims a step; others can move on to other ready work and recheck later. Readers validate identity, accuracy, dimensions, checksum, finite values and application inspection. Existing files are not authentication. A hard process kill can leave a claim. The manager times out rather than taking ownership from a potentially live peer, and the error names the claim, its process and its host. After a reboot or power failure, delete that `.lease` folder once you know that its owner no longer runs. Same-boot, same-PID-namespace owners proven dead are reclaimed. Foreign owners need a retired wave from the array launcher. Legacy .busy claims remain blocked. Files are not automatically pruned. No network listener, cluster credentials or external scheduler is required.

## Real distillation and replay

`Manager::run_series` takes one team ID per requested starting time. Its common input ID must cover the exact field, operator, boundary conditions and immutable basis. The manager adds ordered geometry, vector count, batch size, iteration limit and individual source starts. Distinct starts can share an upload when assigned together. Each worker returns an independently checked column. See [the replay](manager.rs) for CPU and CUDA initialization and comparison against a CPU solve.

Run `bash comparisons/supervisor/run.sh` inside a GPU allocation. This runs the previous controls, then:
- `--manager` on two generated fields: three departments ask for 12 reports covering six unique starts. The forced cold split and calibration runs are logged separately. Six rotating trials compare ordinary single-GPU calls, observation, and Auto. No completed-answer cache or disk. Multiple visible GPUs are used when available. Compare the single-GPU control only on a one-GPU allocation.
- `--peer`: two independent processes must deliver all 20 tasks each while their combined computation count is 20. Delays force contention. This is a correctness test, not a speed estimate.
- `--staff`: compare one inspector with up to four on the same 64 unique 48×48 complex products requested twice. Every returned entry is independently recomputed with small integer arithmetic. Reported useful product GFLOP/s counts each unique product once (8N³), not repeated checks. This deliberately inspection-heavy workload is not representative of all jobs.

The campaign controls compare independent requests, hand-shared full starts and automatic scheduling. Each timed arm creates a context, handles four final requests and checks them against the same CPU results. Six rotated rounds follow one warmup. The initial fingerprinting time is separate. The passive strip control counts transfers without retention; it is **not** the timed independent arm, which already groups all uploads in one call.

Success requires two SUPERVISOR PASS lines, two MANAGER PASS lines, two CAMPAIGN PASS lines, PEER PASS and STAFF PASS. Nothing here measures production duplication, openQCD or QUDA.
