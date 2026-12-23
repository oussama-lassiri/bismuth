# Bismuth technical manual

**Revision 263 · Linux x86-64**

This manual is about the manager for shared and repeated work, its storage and its checks. For matrix routines in Rust and C see the [README](README.md), for context the [project guide](BISMUTH_GUIDE.md), and for runs that survive interruptions the [campaign package](campaign/README.md).

**Revision note, 23 December 2026:** section 6 describes the present claims in shared directories. The results in section 11 date from 16 and 17 December. The [races of 20 December](comparisons/em1/final-20261220/results-final-20261220/RESULTS.md) replace them.

## 1 · System boundaries

Bismuth is a numerical library. The manager is an opt-in Rust component inside the caller. It does not intercept existing library calls, run a system service, allocate cluster nodes or automatically distribute one solve across GPUs.

| Layer | Entry point or source | Responsibility |
|---|---|---|
| Dense mathematics | [src/lib.rs](src/lib.rs), [include/bismuth.h](include/bismuth.h) | Matrix products, factorization, solves, inversion and C/Fortran interfaces. |
| Physics | [src/dirac](src/dirac), [gpu/dirac_gpu.cu](gpu/dirac_gpu.cu) | Build the operator, solve, project and check results. |
| One environment | [src/supervisor/mod.rs](src/supervisor/mod.rs) | Time, inspect, join or reuse matching work through one instance. |
| Several requesters | [manager/mod.rs](src/supervisor/manager/mod.rs) | Build a dependency graph, choose teams and workers, coordinate delivery. |
| Storage | [storage.rs](src/supervisor/storage.rs), [table.rs](src/complex/table.rs) | Read and publish validated immutable reports. |
| Evidence | [comparisons/supervisor](comparisons/supervisor), [BENCHLOG.md](BENCHLOG.md) | Replays, baselines, test conditions and limits of each claim. |

## One request through the manager

```text
Departments -> ordered task plan -> CPU preparation
                                        |
              saved answer (lookup) <---+---> CPU or GPU calculation
                         |                         |
                         +----> inspect for each requester
                                            |
                         release dependent work or deliver reports
```

## How to use this manual

- **Sections 2–3:** build the core, run the tests and integrate the manager.
- **Sections 4–6:** task identity, scheduling, persistence and recovery.
- **Sections 7–8:** CPU numerical contracts, GPU series and memory accounting.
- **Sections 9–13:** admission, API reference, measurement and continuous use.

> **Deployment status:** experimental. The existing public solvers do not switch to shared solving or managed reuse by default. Local tests establish behavior for their test cases, not a production speedup.

---

# 2 · Build and test

Run in Bash from the repository root on a development machine or compute allocation. The independent core requires a Rust toolchain, not OpenBLAS or CUDA. Tested cluster toolchain: Rust 1.88.0. Use a separate target directory to avoid mixing binaries.

```bash
export CARGO_TARGET_DIR="$PWD/target/manual"
cargo build --manifest-path core/Cargo.toml --release --locked --offline
cargo test --manifest-path core/Cargo.toml --release --locked --offline \
  -- --test-threads=1
```

For a Rust consumer next to the repository, use the local package. The library import is `bismuth`, not `bismuth_core`.

```toml
[dependencies]
bismuth = { package = "bismuth-core", path = "../bismuth/core" }
```

## C and Fortran compatibility

Enable the C exports explicitly. This Linux example tests the built library, including both triangular orientations and the 256-column dispatch boundary. Keep assertions enabled.

```bash
cargo build --manifest-path core/Cargo.toml --release --locked \
  --offline --features capi
out="$CARGO_TARGET_DIR/release"
cc -std=c11 -O2 -Wall -Wextra -Iinclude tests/capi_test.c \
  -L"$out" -Wl,-rpath,"$out" -lbismuth -lm -pthread -o "$out/check_c"
"$out/check_c"
```

Expect `CABI_CONFORMANCE_PASS`. These exports do not install the Rust manager into a Fortran process. Use the [header](include/bismuth.h) for supported symbols and storage conventions.

## What this does not test

The root manifest requires the audited OpenBLAS installation. Its reference checks, CPU spill scan, timing suite and CUDA compilation are separate. See [reproduction notes](DOMINANCE.md) and [build notes](README.md). Run performance tests through `bench_openblas` on the intended hardware, not on a login node. Never interpret a shorter core test count as the result of the full gate.

---

# 3 · A working integration

Two departments request (1 + 2) + 5 and (1 + 2) + 7. The builder names input matrices by their contents and records the additions in order. This example uses a single CPU device, no disk and no retained answers. It isolates sharing within a single call.

Save as `example.rs`. The manager is an optional part of the core, so build it with the feature `supervisor`.

```rust
use bismuth::supervisor::{
    manager::{matrix::Matrices, Manager},
    Mode,
};

fn main() -> Result<(), &'static str> {
    let mut plan = Matrices::default();
    let tails = [[[5., 0.]], [[7., 0.]]];
    for (team, tail) in tails.iter().enumerate() {
        let team = team as u64;
        let a = plan.input(team, 1, 1, &[[1., 0.]])?;
        let b = plan.input(team, 1, 1, &[[2., 0.]])?;
        let c = plan.input(team, 1, 1, tail)?;
        plan.sum(team, &[a, b, c])?;
    }
    let mut manager = Manager::new(1, 0, None);
    let expected = [1., 2., 5., 3., 8., 1., 2., 7., 3., 10.];
    let d = plan.run(&mut manager, Mode::Auto, |i, z| {
        z == [[expected[i], 0.]]
    })?;
    assert_eq!(d.stats.avoided, 3);
    assert_eq!(d.reports.len(), 2);
    assert_eq!(d.reports[0].view().2, &[[8., 0.]]);
    assert_eq!(d.reports[1].view().2, &[[10., 0.]]);
    println!("PASS: two answers, three repeated steps avoided");
    Ok(())
}
```

```bash
cargo build --manifest-path core/Cargo.toml --release --locked --offline --features supervisor
rustc --edition 2021 example.rs -o "$CARGO_TARGET_DIR/example" \
  --extern bismuth="$CARGO_TARGET_DIR/release/libbismuth.rlib"
"$CARGO_TARGET_DIR/example"
```

The three avoided steps are the two repeated inputs and their sum. The inspector sees original indices, including intermediate steps. Exact equality is appropriate for these small integers, not general floating-point solves. The [builder](src/supervisor/manager/matrix.rs) also supports products and row/column selections.

---

# 4 · Identity and dependency contracts

## Choose the narrowest interface

- `supervisor::monitor::watch(f)` returns the result and a per-thread trace of instrumented calls. Nested durations are inclusive; adding them double-counts work. It captures no operands.
- `Supervisor::submit(mode, job, compute, inspect)` runs a whole operation on the calling thread. Share the instance across requesters. `project` orders dependent stages, one at a time. Recursive submission on the same thread is rejected.
- `Manager::run(mode, tasks, devices, initialize, inspect)` runs a graph of tasks. Keep the manager between runs to retain history. `run_series` adapts physics workloads. `serve` gathers independent requests.

## Build a safe identity

`Job.id` is a 32-byte identifier for the immutable operation. Use `manager::digest` or feed canonical bytes to `Manifest::update` and call `finish`. Use a version tag, fixed byte order and length prefixes for variable-length fields. Include input content, conventions and any settings that can change the required answer. Never use an address, path, display name or time slice alone.

| Field | Contract |
|---|---|
| `rows`, `cols` | Positive dimensions. One complex result is two f64 values. |
| `tolerance` | Finite and nonnegative. Matching uses the exact bit pattern. |
| `class` | Timing and batching bucket only. No longer partitions Manager results. |
| `preferred`, `flexible` | CPU or GPU preference. Enable flexibility only for interchangeable implementations. |
| `Task.needs` | Earlier indices in operand order. Forward references and cycles are invalid. |
| `team`, `group` | Requester ID and optional batch compatibility tag, not result identifiers. |
| `deadline`, `deliver` | Soft priority and explicit delivery of an intermediate result. |

In `src/supervisor/manager/plan.rs` the manager hashes the operation ID, dimensions, tolerance, route contract and ordered parent identities. Different timing classes can share an exact result. Never substitute class for a full content ID. A fixed route distinguishes CPU from GPU, not individual device numbers. The standalone supervisor key is only ID, dimensions and tolerance. Put implementation-specific requirements in the ID itself. The manager never treats (A+B)+C as A+(B+C).

**Real counterexample:** two saved cases shared forward data and time labels but had different reverse inputs. Every one of the 441 entries differed beyond the comparison threshold. Include both directions and the ordered operator banks. See [row 246](BENCHLOG.md).

---

# 5 · Execution and staffing

The [planner](src/supervisor/manager/plan.rs) records repeated tasks, propagates early deadlines back to prerequisites and prioritizes ready work by earliest deadline, then ready consumers, local rank preference, direct dependent count and original order. This guides dispatch, not completion order. Inspected results unlock children. Terminal and explicitly requested reports return in original request order.

## Four modes, two different Auto policies

| Mode | Behavior |
|---|---|
| Observe | Execute preferred-route work independently. Collect evidence; no answer reuse. |
| Advise | Passive execution. The standalone supervisor records a suggested route. The manager exposes repeated steps in its statistics. |
| Auto | Manager can join identical steps immediately. Standalone supervisor normally waits for three verified preferred-route samples, unless a matching retained or pending result exists. |
| Active | Permit reuse and distribution immediately, even before timing data exists. Fixed contracts still apply. |

**Device choice.** Register one `Device` per independent CPU team or GPU. The [runtime](src/supervisor/manager/runtime.rs) starts a worker thread per device and initializes its context lazily. IDs do not reserve hardware. The initializer must select the correct GPU. A CPU worker may already use the full library pool.

Auto normally requires three verified samples on each preferred device and on the alternative before diverting flexible work. A missing or failed preferred route can allow an earlier fallback. The manager keeps 512 samples, uses up to nine recent matches and compares estimated costs with a 10% margin. It can wait for a busy faster worker. It never schedules duplicate training work on its own.

**Batching.** Workers receive ordered `Work` items containing an original index and parent reports. Return exactly one `Output` per item, in order. Active management can combine compatible items with the same nonempty group, class, dimensions, tolerance and selected worker. The group is the caller's promise that this is valid.

**Staffing.** Teams with identical work sets share a lead, subject to the cap. Auto and Active re-evaluate remaining work at successive halvings. Two consecutive backlog observations above current staffing add one inspector. Three empty observations can park an idle helper. The backlog counts pending checks and, with disk enabled, a bounded share of waiting loads. These are scheduling observations, not seconds. A slow kernel alone is not a staffing signal.

---

# 6 · Storage, limits and recovery

`Manager::new(environment, retained_bytes, directory)` separates timing history from result identity. Change the environment ID when hardware, allocation or build changes. Use separate timing writer IDs for simultaneous processes. A shared private directory can still hold common answers.

| Control | Default or rule |
|---|---|
| `max_supervisors` | Available parallelism capped at four; must be positive. |
| `max_batch` | Eight compatible tasks per worker call at most by default. |
| `max_in_flight_bytes` | 1 GiB of reserved answer payloads. A single larger task fails admission. |
| `max_item_bytes` | Optional independent single-answer ceiling; by default only the total pool limits it. |
| Retention | Caller-supplied byte limit and at most 256 records. Zero disables retention, not same-plan sharing. |
| `peer_timeout` | 600 seconds. Jittered backoff from about 20 ms to at most 2 seconds; see below. |

These are **not a process memory limit**. Count live parents, returned reports, retained answers, worker scratch, GPU buffers and temporary copies separately. A disk quota and file cleanup policy are external to this code.

## Disk format and ownership

A `.bismes` file starts with eight little-endian tolerance bytes. Next comes `MesonTable::encode`: `BISMES01`, a 32-byte input ID, two little-endian u64 dimensions, column-major complex f64 pairs (real then imaginary) and a CRC-32 of the table bytes before the checksum. A final 32-byte SHA-256 covers both the prefix and encoded table. Total: `100 + 16 × rows × cols` bytes. Older cached files are misses. The reader separately checks it bit for bit against the requested tolerance. Neither check authenticates the file. Only use trusted storage.

To claim a report, a process prepares a directory with a token that names it and renames that directory to the report's `.lease` path. A rename cannot replace a directory that holds something, so one process wins. The winner checks for an existing report after acquiring the claim. It writes verified output to a new temporary file, syncs and renames it. Other processes defer and try again. After 600 s from the first blocked observation, another busy result fails the group, and the error names the claim, its process and its host. Retries back off independently. Avoid high-contention shared storage until measured. A hard kill can leave a claim behind. On the same machine and boot, Linux shows that the owner is gone, and the next process takes the claim over. In every other case the claim stays: verify that the owner stopped, then delete that one `.lease` directory. See [who may take over](campaign/README.md#who-may-take-over).

## Failure semantics

Missing, damaged or rejected saved reports require recomputation. Fresh outputs must be finite, correctly sized and accepted for every consumer. An eligible flexible task can retry on an untried device in Auto or Active. A fixed task cannot switch. An error may leave earlier verified files on disk, but does not deliver a partial group. Treat a worker panic or publication failure as an error, not a timing sample for the failed computation.

---

# 7 · Numerical acceptance on CPU

## Dense systems

`solve_f64_auto` can try Jacobi iteration for qualifying single-column systems. Otherwise it calls `solve_f64_ir`. The latter uses single-precision LU with double-precision corrections where suitable and can retry in double precision. Inputs are packed column-major. A low residual is a backward-error check, not a forward-error guarantee on an ill-conditioned matrix.

For column j, compute the infinity norm of `b_j − A x_j` divided by `||A||∞ × ||x_j||∞ + ||b_j||∞`. Report the maximum column error, not an average. A large column must never hide a lost tiny one. The acceptance bound is `1e-13 × sqrt(n)`. See [refine.rs](src/refine.rs) for scaling, zero denominators and rejection conditions.

The C/Fortran path can use aligned packed operands directly. Strided storage and overlaps need routine-specific handling. Preserve untouched padding and unstored triangles. In particular, do not generalize an overlap case accepted by `getrs` to `gesv`.

## Lattice solves

The regular CPU entry point is `dirac::solver::solve_mrhs_bicgstab`. It returns solutions and `SolveStats`. The inner iteration uses f32 working data, with f64 checks and corrections. Eight-source packed work can use AVX2/FMA, with a portable fallback on older x86-64 CPUs.

- For each nonzero source require a finite `||b − D x||₂ / ||b||₂ ≤ 1e-10` on the original full equation and returned, unscaled solution. Check `converged` and `max_true_rel_res`. Handle zero sources separately; never divide by zero.
- Subnormal scaling prevents an infinite reciprocal. It cannot restore information that a rounded solution cannot represent. Failure to meet the tolerance must be reported.
- The [shared solver](src/dirac/shared/README.md) is optional. Keep one workspace per fixed operator. Put four spins of each spatial vector together; an eight-source tile holds two groups. Test sharing, recycling and two-level correction separately.
- `dirac::solver::solve_mrhs_fast` is the optional faster entry, with the same arguments. It returns `FastStats`: the usual `SolveStats` and the number of right-hand sides that needed BiCGStab. The fast path is the Duet solver ([src/dirac/duet](src/dirac/duet)), for x86-64 Linux with AVX2 and FMA and `Lt >= 8`; see [fast.rs](src/dirac/fast.rs) for how it checks and falls back.
  - It solves the even half of the clover system as `x = K x + c` by repeating `S = c + K (a K S + (1 - a) S)`, eight right-hand sides at a time, one worker per core, tied to it if the workers fill all of the process's cores. A worker that loses its core to another program stops the others, so second hardware threads stay free for such programs. On cores without one, two busy programs on the eight cores of a solve made it about 2.7 times slower than `solve_mrhs_bicgstab`. The step size `a` comes from three mass brackets; a second, smaller one is tried before the fallback. No step sums over the lattice, so the number of workers does not change the bits.
  - Every answer is accepted only on `true_rel_residual`. An answer that misses `tol` with an error below 1e-2 is corrected by BiCGStab. What still misses it, and anything else, is solved by BiCGStab from zero on the original source. A column that misses `tol` in the end gets the best of the answers that these solvers ended with.
  - It needs about 5 KB per site besides the operator, the right-hand sides and the answers, for any number of them. For 16 right-hand sides on generated fields it took 28 to 52% of the time of `solve_mrhs_bicgstab` on an i9-14900KF (BENCHLOG row 285); the race figures belong to the raced program.
- A failed shared trial may invoke the standard solver from zero. Count the fallback and its time. A successful answer after fallback does not prove that the experimental algorithm worked.

One packed working field at 48 × 24³ uses 486 MiB. This is not the memory footprint of a full solve. Concurrent processes each hold additional fields and scratch.

---

# 8 · GPU series and data layout

A distillation series solves multiple source times using one immutable basis. For each sink time it projects the solution onto that sink's basis. See [Rust bindings](src/supervisor/distill.rs), [C interface](gpu/distill_series.h) and [CUDA implementation](gpu/distill_series.cuh).

The [campaign API](src/supervisor/manager/campaign/mod.rs) borrows one operator and basis, shares checked strips across different requested results and schedules final assembly and meson contractions on CPU. Its separate strip session can retain the uploaded basis until worker teardown. See [execution, streaming and multi-node controls](comparisons/supervisor/MANAGER.md).

## Optional Duet2 solver (C only)

`dirac_gpu_solve_duet_f64` in [bismuth_gpu.h](gpu/bismuth_gpu.h) takes the arguments of `dirac_gpu_solve_full_f64`, a policy and a fallback count. It runs the engine of the race of 20 December 2026 first: half precision polynomial corrections, 16 right-hand sides wide, with double precision defects on the full equation ([source](gpu/dirac_duet.cuh)). `dirac_gpu_solve_full_f64` and everything else in the library still use the present solver.

- **What is accepted:** a right-hand side counts as solved by the f64 residual of the full equation, on the context's neighbour tables, at the solution as it is handed back. The others go to the present solver, from Duet2's iterate if that is better than zero. `fallbacks` reports how many.
- **Policy:** weight `a`, the longest correction in step pairs `cap` and the expected drop per pair `rate`. The defaults (2.0, 20, 0.2) are **not tuned** to any field or mass. A first correction that gains less than half of what the policy promises ends Duet2 for its block of 16. Of the promise at most e^6.6 counts, which is what half precision can give, so a factor of e^3.3 (27) is always enough. After that Duet2 goes on for up to 20 corrections as long as each one gains anything. The policies raced for particular cases are in the [engine notes](comparisons/em1/final-20261220/gpu278-dev/engine/README.md), which also give some a `margin` of extra pairs that this call does not have; choose and check your own.
- **Memory:** the workspace holds at least 16 right-hand sides, also for one, and the context keeps the Duet2 tables, and room for one more solution after the first fallback, until `dirac_gpu_release_workspace`, `dirac_gpu_destroy` or a call that needs a larger workspace.
- **Limit:** `max_iters` bounds Duet2 for each block of 16 and then the fallback for the whole batch, which can exceed an odd limit by one application.
- **Speed:** on an RTX 5080, for 16 right-hand sides on generated fields, it took 53 to 91% of the time of `dirac_gpu_solve_full_f64` in mode 4 (Poly8) with its defaults and 45 to 75% with the policies of the race (BENCHLOG row 285, host time of the whole call). The other modes were not timed. It has not been timed on an A100. The race result does not transfer to this function.

`scripts/build_gpu.sh --run` runs its functional test, [gpu_duet.c](tests/gpu_duet.c), on small random fields.

## Rust and C contract

`Series` borrows the operator, start indices and basis. Supply a batch of 1–32, a nonnegative iteration limit, valid starts in `0..Lt` and a positive vector count no larger than `3 × X × Y × Z`. The GPU mode has additional solver-specific restrictions. The Rust wrapper selects precision mode 4 (Poly8).

- `Series::submit` uses one report for the entire ordered series. Include the starts and all immutable conventions in the caller's ID.
- `Manager::run_series` uses one team per start. Identify the common field, operator, boundary conditions and immutable basis. The manager adds ordered geometry, vector count, batch, iteration limit and each start. The inspector receives a projected report, not a spinor. See section 9.
- `Cuda::new` is unsafe: the operator must match the live context and function symbol. Select the CUDA device and keep its owning guard alive on the worker thread. The call locks the context. Give each start a distinct writable output buffer. Discard **all** outputs on any nonzero return.

## Shapes and units

Let V = X × Y × Z and n = vector count. A complex value is two f64 numbers, 16 bytes. Each per-time matrix is column-major.

| Object | Layout or formula | At 48 × 24³, n = 200 |
|---|---|---:|
| Host basis | [time][vector][3V spatial/color values] | 6,370,099,200 bytes |
| Report per start | Lt × (4n)² complex values | 491,520,000 bytes |
| Matrix row or column | spin × n + vector index | 0–799 |

Policy 0 runs independent calls; 1 shares a basis within this call; 2 additionally attempts grouped returns. Zero basis budget forces streaming. Grouped buffers are capped at 64 MiB apiece. No pointer survives for reuse by a later series. `basis_bytes` measures requested copies, not bus speed. `delivery_ms` includes waiting for earlier GPU work.

---

# 9 · Size and verify a series

## Admission is not retention

For 200 vectors and 48 times, one report is 491,520,000 bytes (468.75 MiB). The Manager uses one shared pool of reserved answer bytes for all its devices. A single item larger than the pool fails before dispatch with `task exceeds admission budget`. Otherwise additional ready tasks wait for capacity. There is no separate per-device allowance.

| Interface | What the 1 GiB default means |
|---|---|
| `Manager::run_series` | One task per distinct start in Auto. Two reports fit (983,040,000 bytes); a third can run after capacity is released. Eight is a batch ceiling, not a reservation. |
| `Manager::run` with a custom combined task | Three starts as **one** item require 1,474,560,000 bytes. This item fails admission at the default. |
| `Series::submit` directly to `Supervisor` | No Manager admission check. Three starts are not automatically rejected. The result still requires memory. A retention limit determines what can be kept for later. |

To admit eight distinct starts at once, set `manager.max_in_flight_bytes = 8 * 491_520_000;` only if there is room for **at least** 3,932,160,000 bytes of reserved payload plus other live allocations. The setting does not force an eight-item batch. With 48 distinct starts, returned payloads alone can total 23,592,960,000 bytes. Submit smaller groups and consume or release their outputs before the next group when memory is limited.

## Who checks the physics?

1. **Worker:** `gpu/dirac_gpu.cu` computes the full f64 equation error on both halves of each spinor. When rescaling is used, it measures before final unscaling and then only rejects an answer that is no longer finite. This is not a second check of the rounded unscaled output. The series accumulates the maximum. `src/supervisor/distill.rs` rejects a failed return code, a nonfinite maximum or a value above tolerance.
2. **Inspector:** the Manager checks shape and finiteness. The application's callback checks each projected report against its own contract, such as a trusted reference or a known symmetry. It cannot reconstruct the full residual from a projection.
3. **Replay:** a saved report does not include spinors or a residual certificate. If an independent full-equation audit is required, retain the original sources and solutions for rechecking, or repeat the solve. Do not equate a valid checksum with scientific acceptance.

---

# 10 · Rust API at a glance

Import `Job, Mode, Output, Route` from `bismuth::supervisor`, `MesonTable` from `bismuth::complex` and the remaining library types from `bismuth::supervisor::manager`. Standard types: `Arc`, `Instant`, `Duration` and `PathBuf`. Public signatures below omit attributes, derives and method bodies.

```text
pub struct Job {
    pub id: [u8; 32], pub rows: usize, pub cols: usize,
    pub tolerance: f64, pub class: u64,
    pub preferred: Route, pub flexible: bool,
}
pub struct Task {
    pub job: Job, pub needs: Vec<usize>, pub team: u64,
    pub deadline: Option<Instant>, pub deliver: bool,
    pub group: Option<u64>,
}
pub struct Device { pub route: Route, pub index: usize }
pub type Report = Arc<MesonTable>;
pub struct Work { pub index: usize, pub parents: Vec<Report> }
pub struct Output { pub values: Vec<[f64; 2]>, pub transferred: u64 }
pub type Batch = Result<Vec<Output>, &'static str>;
pub struct Delivery { pub reports: Vec<Report>, pub stats: Stats }

impl Manager {
    pub fn new(environment: u64, retained_bytes: usize,
        directory: Option<PathBuf>) -> Self;

    pub fn run<F>(&mut self, mode: Mode, tasks: &[Task],
        devices: &[Device],
        initialize: impl Fn(Device) -> Result<F, &'static str> + Sync,
        inspect: impl Fn(usize, &MesonTable) -> bool + Sync,
    ) -> Result<Delivery, &'static str>
    where F: FnMut(&[Work]) -> Batch;

    pub fn serve<F>(&mut self, inbox: Inbox, mode: Mode,
        devices: &[Device], max_requests: usize, delay: Duration,
        initialize: impl Fn(Device) -> Result<F, &'static str> + Sync,
        inspect: impl Fn(&Task, &MesonTable) -> bool + Sync,
        mut on_delivery: impl FnMut(&Stats),
    ) -> Result<(), &'static str>
    where F: FnMut(&[Task], &[Work]) -> Batch;
}
```

**Errors are static strings, not enum variants.** `run` fails on invalid tasks, duplicate devices, missing routes, budget violations, failed checks, worker or storage errors. Examples: `required worker unavailable`, `wrong worker batch size`, `answer rejected`. Callbacks can return their own errors. Do not rely on exhaustive string matching.

`serve` returns `empty gathering limit` for zero capacity per group. Otherwise group failures go to reply receivers; the service continues. `Department::submit` separately rejects invalid parent indices, empty plans or a stopped manager. See `src/supervisor/manager/inbox.rs`.

---

# 11 · Results and release decisions

> **Out of date since 20 December 2026.** A new CPU solver then took 44% to 51% of openQCD's time in all four tests, and the GPU solver about a third of QUDA's ([record](comparisons/em1/final-20261220/results-final-20261220/RESULTS.md)). Both were research code outside the library. The GPU engine has since been added as an optional call (section 8), which has not been timed; the CPU solver is not in the library. The tables below show the earlier library solvers.

## PLEIADES: matched CPU259 medians

Seconds per 32 generated inputs, three rounds. Method setup included. Common file handling and extra checks excluded. The [measurement log](BENCHLOG.md) has all three rounds for placement and the direct-test medians. The file `CPU259.csv` with all 87 transcribed run times is not in this repository.

| Implementation | Light | Em1 setting | Charm |
|---|---:|---:|---:|
| Bismuth batch | 74.2947 | 33.0493 | 14.1331 |
| Bismuth shared | 89.8015 | 37.7647 | 15.6013 |
| Bismuth wide | 76.9319 | 33.8588 | 15.2075 |
| Bismuth grid12 | 94.7651 | 52.8059 | 29.2829 |
| openQCD SAP | 39.9814 | 18.4964 | 6.7250 |
| openQCD SAP3 | 41.3050 | 17.8806 | 7.1245 |
| openQCD deflated | 38.4800 | 29.7060 | 21.7211 |
| openQCD deflated12 | 42.2960 | 24.7917 | 13.8825 |

Best Bismuth / best openQCD paired ratios: **1.9307, 1.8483, 2.1052** in column order. Do not pool with the separate CPU placement test. A single A100 run measured 33.94 and 168.79 ms per input for Charm and Light streaming, 64 inputs. No QUDA comparison. Ignore the obsolete 5080, 24-core and Poly4 labels in that historical build.

**CPU261 follow-up:** the separate 32-input Light comparison measured 45.09756 s for shared-spread vs 38.54744 s for openQCD deflated (paired ratio 1.1702). All 18 external batches met tolerance; the excerpt omitted fallback counts. See [CPU261.csv](comparisons/em1/light-20261217/CPU261.csv) and the [runbook](RUNBOOK-2026-12-17.md) for GPU results. Do not combine independent builds into one speedup.

## Local validation is separate

On an allocated CUDA machine from a clean checkout, run `ARCH=sm_80 bash comparisons/supervisor/run.sh` for A100. Requires Rust, nvcc and cuBLAS. The runner builds its own library and driver and writes under `target/rsi/supervisor`. Use an isolated copy to preserve earlier logs.

`BENCHLOG.md`, row 263, recorded 138 full-gate tests, 25 CPU kernels and 73 CUDA spill reports with zero spills. The cumulative formatter check still flagged older benchmark lines. The historical +3% same-host, same-suite rule for changes above 50 net code lines has not been demonstrated for the new service. No promotion. Keep the frozen references and independent CPU/GPU checks intact.

---

# 12 · Continuous applications

Use `manager::inbox(capacity)` when independent departments submit work over time. Clone the sender for each producer. Each envelope uses local parent indices. The bounded sender can block: start the receiving loop before filling the queue or submit from separate threads. Drop every sender to let `serve` return.

The owner calls `Manager::serve` with the inbox, mode, devices, maximum requests per group, gathering delay, worker initializer, inspector and statistics callback. A zero delay collects only already-waiting requests. A group can share common work. Each requester receives its own outputs in order or an error. A rejected group does not end the service.

The [manager's tests](src/supervisor/manager/tests.rs) contain a complete example: search for `.serve(`.

## Operational checklist

1. **Keep the same catalog.** Worker callbacks receive the combined task list and `Work.index`. Interpret each index against this list. The inspector must accept each original consumer independently. Never wait for another request to the same supervisor in its callback.
2. **Choose independent resources.** Use one CPU team unless separate capacity really exists. Workers own device contexts for one group. Manager history and retained reports can outlive the group. Two peer processes on a single machine are not a multi-node deployment.
3. **Record useful work.** Log `requested`, `common_steps`, `avoided`, `cpu`, `gpu`, `batches`, `memory_hits`, `disk_hits` and `failed_attempts`. A shared step and a disk hit are different events. Do not convert counts into saved seconds without a timed control.
4. **Watch pressure.** Compare `peak_supervisors`, `helpers_added`, `helpers_released` and `peak_in_flight_bytes` with elapsed time and measured memory use. Worker times divide a batch duration by item count; they omit device initialization and separate inspection. Include those costs in end-to-end decisions.
5. **Keep a control.** Compare ordinary calls, Observe and Auto on identical requests, then repeat without duplicates. Include calibration and cold start separately. Validate on new fields and allocations before changing a default.

## Evidence map

[Rows 231–243](BENCHLOG.md): numerical and interface safeguards. Rows 246, 249, 252, 255–256 and 260–261: workload, CPU history and final screens. Rows 262–263: local service tests. [Manager guide](comparisons/supervisor/MANAGER.md): API walkthrough. [Test driver](comparisons/supervisor/manager.rs): real worker initialization and reference inspection.

---

# 13 · Measure before changing defaults

## Collect real work without changing routing

Export one CSV per reuse scope from the application's timing records. A scope is one run whose outputs can legally and scientifically be shared. Use a common clock in integer nanoseconds. Instrument the application boundaries, not every arithmetic operation. Record actual completed transfers and GPU operations, not just launch times. Do not export private arrays.

```text
stage,start_ns,end_ns,team,work_id,status
run,0,100,,ledger,ok
solve,5,55,,,ok
project,55,80,,,ok
request,5,80,A,report-1,ok
request,10,80,B,report-1,ok
```

- One `run` interval spans the measured workflow. `work_id` on this row is ignored. Add intervals for `gauge`, `basis`, `setup`, `solve`, `project`, `contract`, `io`, `check`, `wait` and `other` as available. Mark failed intervals `failed`; their elapsed time still counts. Unmeasured stages are unknown, not zero.
- Log one `request` per order at a single granularity, including repeats. Use opaque team names and a stable ID for the complete mathematical contract from section 4, not a timing class, source number or file path. The example uses short stand-ins. Exclude synthetic calibration and retry attempts from demand.
- Run `python3 comparisons/workload.py trace.csv`. The offline tool reports time covered by each stage, parallel overlap, uncovered time and duplicate demand among successful requests. It counts every request after the first for each ID. IDs requested by several teams are reported separately. Missing request records mean unknown demand.
- Stage coverage may overlap. The sum of stage percentages is not elapsed time. The request count is not a time-saving estimate. Measure actual verification, read, write and coordination costs against a no-reuse control.

## Unified validation after the CPU and GPU screens

Freeze one clean Bismuth commit and record rival versions, build options, equipment, placement and input digests. Repeat the winning CPU and GPU paths on held-out fields with consistent checks. Rotate order, record cold and warm runs, count failures and fallbacks, and preserve output checks. Compare ordinary, observation-only and managed runs with both unique and representative mixed requests. Publish paired ratios and end-to-end wall time, including setup and calibration. Never sum speedups from different builds.
