# The manager: how to use it

This is an opt-in library service, not a system daemon. The original APIs stay available. The manager schedules whole operations, not individual multiplies or GPU threads.

## From requests to teams

1. Give each requester a team number. Use `manager::matrix::Matrices` for column-major complex inputs, ordered sums, products and selections. This builder names input matrices by their actual contents. Or provide `Task` records to `Manager::run`: `job.id` must identify the operation, its version, conventions and **all** immutable inputs outside the plan. Use `digest` or stream a canonical encoding through `Manifest`. Never use an address, filename, display name or source time as a content ID. Length-prefix variable fields.
2. List prerequisite indices in operand order. The manager combines their identities with the operation ID, shape, class, exact tolerance bits and interchangeability contract. Earlier indices only. A task may have several consumers. Deadlines travel back to shared prerequisites. All terminal results and explicit `deliver` results return in original order.
3. Identical work sets share a lead supervisor. Partial overlap shares only the common steps. Two consecutive backlog observations above current staffing add one CPU helper, up to the configured cap. Three empty observations can park an idle helper. The manager releases remaining helpers at group completion. Workers only receive new assignments after completing the previous one. An isolated slow calculation does not by itself earn more inspectors.
4. CPU supervisors load saved answers ahead of the compute queue, inspect new or restored answers, and publish them. Inspection runs for **each** requester, including shared reports. A stalled or failed worker cannot publish an unchecked result. A failed flexible attempt may retry on another device. An unwinding worker cancels the group and releases claims. Failures are not training samples.
5. For a live application use `inbox(capacity)`, clone its Department handle for independent producers, and call `serve` on the owner thread. The queue is bounded. The manager collects requests up to the chosen count and delay; indices in each envelope are local. Replies in a group are all-or-error. Close all senders to stop. No detached threads remain. The service keeps answers and learning between groups; device contexts belong to their worker thread for one group.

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
- Only declare a group when the worker supports batching the jobs together. The maximum batch defaults to eight. A separate admission budget (default 1 GiB) caps unverified result payloads; a larger single job is refused before execution. Change `max_in_flight_bytes` if needed. Retained answer payloads have their own budget, at most 256 records. Neither limit covers all resident memory: live dependencies, final answers, worker scratch and GPU buffers still need space.
- Use a private, trusted directory with atomic directory creation and rename visible across machines. The first process claims a step; others can move on to other ready work and recheck later. Readers validate identity, accuracy, dimensions, checksum, finite values and application inspection. Existing files are not authentication. A hard process kill can leave a claim. The manager times out rather than taking ownership from a potentially live peer. Use a fresh directory after a confirmed crash. Files are not automatically pruned. No network listener, cluster credentials or external scheduler is required.

## Real distillation and replay

`Manager::run_series` takes one team ID per requested starting time. Its common input ID must cover the exact field, operator, boundary conditions and immutable basis. The manager adds ordered geometry, vector count, batch size, iteration limit and individual source starts. Distinct starts can share an upload when assigned together. Each worker returns an independently checked column. See [the replay](manager.rs) for CPU and CUDA initialization and comparison against a CPU solve.

Run `bash comparisons/supervisor/run.sh` inside a GPU allocation. This runs the previous controls, then:
- `--manager` on two generated fields: three departments ask for 12 reports covering six unique starts. The forced cold split and calibration runs are logged separately. Six rotating trials compare ordinary single-GPU calls, observation, and Auto. No completed-answer cache or disk. Multiple visible GPUs are used when available. Compare the single-GPU control only on a one-GPU allocation.
- `--peer`: two independent processes must deliver all 20 tasks each while their combined computation count is 20. Delays force contention. This is a correctness test, not a speed estimate.
- `--staff`: compare one inspector with up to four on the same 64 unique 48×48 complex products requested twice. Every returned entry is independently recomputed with small integer arithmetic. Reported useful product GFLOP/s counts each unique product once (8N³), not repeated checks. This deliberately inspection-heavy workload is not representative of all jobs.

Success requires two SUPERVISOR PASS lines, two MANAGER PASS lines, PEER PASS and STAFF PASS. Nothing here measures production duplication, openQCD or QUDA.
