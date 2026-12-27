# Bismuth cooperative runtime

**Engineering handoff · Campaign 267 · 17 December 2026**

**Snapshot 267 only.** [Campaign 268](../../campaign/README.md) supersedes the package, lease, restart, width-learning and Slurm instructions below.

Bismuth schedules *verified units of numerical work*. Its goal is to deliver all requested physics results with less duplicate computation, less data movement and less idle time. It does this by exposing intermediate results to a CPU coordinator instead of treating every final report as a separate GPU program.

The central distinction is **identity versus cost**. Exact input and operation identities authorize sharing. Observed timings influence who computes a result. A fast match, similar filename or identical shape never authorizes reuse.

### Status and scope

This describes an **opt-in, unmerged working snapshot**, based on commit `a6025adcb013e7e336016ea53e12cea1e58495c5`. Checking out that commit alone will not reproduce it. The handoff includes the exact campaign build tree, two runnable Rust clients, CUDA code, tests, raw local evidence and independent checks. Paths below are relative to `campaign/` in the bundle or the repository root unless explicitly prefixed by `examples/`.

```text
SHA-256 of campaign/SHA256SUMS (source manifest)
ba9cbf20b387f87d9608c4f15969e0ef07026cd4dc2b4afe2469f067694f3e05
```

### Reading routes

| If your assignment is… | Start here |
|---|---|
| Understand the intended system and reproduce a result | 01–04 · architecture, physics, traced requests |
| Change sharing, priorities or team assignment | 05–08 · identities, queues, staffing, routing |
| Change GPU code, memory use or validation | 09–11 · ABI, lifetimes, budgets, error bounds |
| Integrate several producers or machines | 12–14 · peers, persistence, transactions |
| Interpret performance or audit claims | 15–16 · observability, controls, measurements |
| Run examples and extend the system | 17–22 · clients, replay, roadmap, design history and integration |

> **Evidence boundary.** Local CPU and RTX 5080 tests include two processes sharing one GPU. They do not establish A100 performance, scaling across physical nodes, production overlap or superiority to QUDA or openQCD. No release or merge approval is implied.

---

## 01 / Architecture and design intent

The original request was to observe work, identify repeated operations across teams, let CPU supervisors handle coordination and inspection, and change staffing and GPU grouping as demand evolves. The implementation separates **three independent control loops**: plan-level sharing, event-level staffing and routing, and per-GPU execution width.

```text
Application: ordered requests + immutable inputs + acceptance contract
        |                                  |
        | Campaign::run / stream           | Manager::run / serve
        v                                  v
   physics expansion -----------> original Task list (dependency order)
                                           |
                                      Plan::new
                                           |
                       unique nodes + consumers + output aliases
                                           |
                      Dispatch::drive  <----+----> Roster / Model
                        |            ^                  |
             prepare / check         | events      assignments
                        v            |                  v
                CPU supervisors -----+------ CPU or CUDA worker threads
                   |       |                  each owns its own context
              RAM hits   disk claims
                   \       /
                   accepted report -> unlock children -> deliver / emit
```

### What is managed

- **Team:** a logical requester identified by a `u64`. It is not a GPU, a fixed CPU set or an OS process. Several teams can consume one node.
- **Supervisor slot:** a scoped CPU thread that prepares or checks packets. The coordinator decides which slots receive work. A slot is not a private thread pool for a department.
- **Compute worker:** one scoped thread per supplied `Device`. A CPU worker may call the library's existing parallel kernels. A GPU worker selects its device and constructs its context on that same thread.
- **Manager:** one mutable coordinator per submitting process, not a global leader across the cluster. It shares immutable reports locally and optionally coordinates with peers via a private filesystem.

### What is outside its control

The runtime does not intercept arbitrary applications, observe GPU instructions, control hardware caches, migrate a running kernel, allocate Slurm nodes or distribute one Dirac solve across machines. The smallest campaign assignment is a projected group of source columns. Scheduling decisions happen between assignments, not inside a running CUDA kernel.

---

## 02 / Choose the right interface

All Rust paths start at `bismuth::supervisor`. The implementation is under `src/supervisor/`. Below, `M/` means `src/supervisor/manager/` and `C/` means `M/campaign/`. These are source-path abbreviations, not Rust modules to import.

| Interface | Ownership, input and useful boundary |
|---|---|
| `Supervisor::submit` | One opaque job on the caller's thread. Active callers can join the same in-process computation. Caller supplies identity, compute and inspection. |
| `Supervisor::project` | Serial topological driver over `Stage` prerequisites. The callback may submit jobs. Not the concurrent manager. |
| `Manager::run` | Ordered `Task` list, devices, worker factory and inspector. Returns `Delivery { reports, stats }`. Use for explicit graphs. |
| `manager::matrix::Matrices` | Typed CPU graph for complex input, ordered sum, product and selection. Exposes common prefixes without inspecting arbitrary callbacks. |
| `manager::inbox` + `Manager::serve` | Bounded producer queue; coalesces compatible generic graphs in a gathered group. Not a network listener or a typed campaign server. |
| `Manager::run_series` | One task per start. Caller identifies the common operator and basis. Compatible starts may share an upload in one series call. |
| `manager::campaign::Campaign` | Fingerprints borrowed inputs, creates projected strips and downstream CPU nodes for different requests. `run` retains reports; `stream` calls a consumer. |

### Contracts common to graph clients

```rust
// Actual type aliases, M/mod.rs
pub type Report = Arc<MesonTable>;
pub type Batch = Result<Vec<Output>, &'static str>;
```

`Job` supplies `id: [u8; 32]`, `rows, cols: usize`, `tolerance: f64`, `class: u64`, `preferred: Route` and `flexible: bool`. The generic API requires nonzero dimensions. Typed physics builders overwrite shape from the geometry. Only `Cpu` and `Gpu` are compute routes. `Memory`, `Disk` and `Join` describe local supervisor deliveries.

`Task` adds ordered `needs: Vec<usize>`, `team`, optional soft `deadline`, `deliver` and optional `group`. `Work.index` denotes the original representative's index, **not** a compact graph index. `Work.parents` follows operand order. The worker must return exactly one `Output { values, transferred }` per work item, in order. A group can be shared only when its operation catalog and callbacks agree on semantics.

---

## 03 / Mathematical and memory contracts

Let `T` be the number of time slices, `S = Lx Ly Lz` the spatial volume, `n` the number of basis vectors per time, and `d = 4n`. Let `V(t)` be a complex `3S × n` basis, and `D` the configured Wilson–clover Dirac operator. Bismuth stores a complex double as `[f64; 2]` in real, imaginary order. All offsets below count complex values, not bytes or doubles.

For source time `s` and column `j = spin_src · n + k_src`, inject basis vector `k_src` on that spin and time, zero elsewhere. Solve `D x_j = b_j`. For every sink time `t` and spin `a`, compute `V(t)ᴴ x_j(t,a)`. Stack the four projected spin blocks to form column `j` of the perambulator `τ(t,s)`. Only the projected columns flow through the task graph.

```text
basis(t,k,xyz,c)           = ((t*n + k)*S + xyz)*3 + c
row i                      = spin_sink*n + k_sink
slice(t,j,i)               = (t*d + j)*d + i
strip(t,j_local,i)         = (t*count + j_local)*d + i
global j                   = first + j_local
sink(j,i)                  = j*d + i
connected(sink_i,source_j) = sink_i + number_of_sink_ops*source_j
```

| Request | Inputs and returned `MesonTable` shape |
|---|---|
| `Slice { team, start }` | All sink times for one start, flattened `(T·d², 1)`. |
| `Sink { team, start, end }` | Only `τ(end,start)`, `(d,d)`. Still computes all sink times in each contributing strip. |
| `Connected { team, start, end, sink, source }` | Both directed matrices and two ordered operator banks. Shape `(sink.len(), source.len())`. |

For a connected table, `F = τ(end,start)` and `R = τ(start,end)`. The returned element is `−Tr((sink[i] F)(source[j] R))`, with no additional conjugation or factor of two. Do not infer the reverse from the forward. Each bank must be nonempty. `Diagonal` holds `d` reals; `Paired` and `Cross` each hold `d²/2` complex entries. Bank type, order and values affect identity.

**Read:** `src/dirac/distill.rs::stream_columns`, `C/plan.rs::Op::finish`, `src/complex.rs::meson_correlators`, `src/complex/table.rs::MesonTable::view`.

---

## 04 / Trace four departments end to end

The replay fixture in `comparisons/supervisor/campaign.rs::run` constructs a generated `16 × 8³` field at mass `+0.15`. Four requests share one immutable operator and basis. Identical final reports are **not** required for sharing.

```rust
// Equivalent request list. bank contains one real diagonal operator.
let requests = [
    Request::Slice { team: 1, start: 0 },
    Request::Sink { team: 2, start: 0, end: 3 },
    Request::Connected {
        team: 3, start: 0, end: 3, sink: &bank, source: &bank,
    },
    Request::Slice { team: 4, start: 5 },
];
```

```text
start 0 strips --+--> gather all at 0 -------------------> report 0
                 +--> gather 0 -> 3 ---+-----------------> report 1
                                       +--> contract -----+-> report 2
start 3 strips -----> gather 3 -> 0 -------/
start 5 strips -----> gather all at 5 -------------------> report 3
```

### Reconstruct the counters before benchmarking

For `n=7` there are 28 columns. At logical batch 8 each start needs ranges `[0,8), [8,16), [16,24), [24,28)`. Independent requests require starts `0,0,0,3,5`. That is 20 strip requests, five gathers and one contraction. The unique graph has 12 strip nodes, four gathers and one contraction.

| Statistic | Seven vectors | Twelve vectors, batch 16 |
|---|---:|---:|
| Original tasks: five starts plus six downstream tasks | 26 | 21 |
| Unique strip tasks / unique CPU tasks | 12 / 5 | 9 / 5 |
| Avoided tasks, including repeated gather | 9 | 7 |
| Distinct nodes shared across teams | 5 | 4 |
| Final deliveries | 4 | 4 |

For the first fixture, four shared strips each have three consumers and one gather has two. Thus `shared_between_teams=5`, `avoided=9` and `8/20` repeated strip requests are all consistent. The physical GPU sub-batch count may exceed the logical strip count. Counts assume successful first attempts, no cache hits and the fixture's fixed GPU route for strips.

---

## 05 / Identity and deduplication

`C/identity.rs::fingerprint` borrows the actual data once, rather than trusting a pointer or a path. Geometry, volume, half-volume, vector count, configured batch and iteration limit enter the fingerprint along with neighbor and parity maps, wrap flags, mass, clover coefficient, both link precisions, both clover and inverse-clover precisions, and the basis. Nonfinite numeric inputs are rejected. Validation assumes structurally sound operator objects; it does not prove basis orthonormality or physical provenance.

### Hash construction

`M/identity.rs::Manifest` streams SHA-256. Campaign import uses one logical stripe below volume 1024, otherwise 64. Each stripe hashes deterministic contiguous ranges of each array with metadata in fixed order. The root hashes the stripe digests in index order, not worker completion order. This tree hash is **not** SHA-256 of a raw concatenated file. Use the source implementation when interoperating.

```text
H = SHA-256; || = concatenation; u64 fields little-endian
strip_op    = H("strip/v1" || campaign_id || Job.id || start || first)
gather_op   = H("gather/v1" || end_or_T)
contract_op = H("bismuth/connected/v1" || encoded ordered operator banks)
node_id     = H("bismuth/task/v2" || op_id || rows || cols ||
                tolerance_bits || route_byte || ordered parent node_ids)
route_byte  = 0 flexible, 1 CPU-only, 2 GPU-only
```

`C/plan.rs` derives strip length from the geometry and remaining columns. The gather and contraction inherit field and build identity through their parents. Bank encoding uses u64 lengths and one-byte tags 0/1/2 for Diagonal/Paired/Cross, followed by ordered little-endian scalar bytes. `M/plan.rs` carries full parent multiplicity: `[A,A]` is not `[A]`.

**Deliberate exclusions:** team, deadline, display name, timing class and batching group do not establish mathematical identity. Flexible CPU/GPU preferences may coincide; pinned routes do not. Exact tolerance bits participate after canonicalizing signed zero (`-0.0` to `+0.0`).

**Caller obligation:** namespace `Job.id` by version, implementation constraints and all immutable non-parent inputs not already fingerprinted. Hardware timing IDs do not isolate results. The legacy `Supervisor` key lacks the manager's route byte. Include route restrictions yourself there. Never persist an example's constant ID for arbitrary jobs.

---

## 06 / Dependency compilation and dispatch

`Campaign::run` expands requests via `Graph::build`; `Manager::schedule` validates devices, constructs `Plan`, checks admission and route availability, then invokes `Manager::execute`. The plan is topological by construction. A dependency on the current or a later index fails before execution.

### Original tasks versus physical nodes

`Plan::new` indexes nodes by digest. In Active/Auto, a repeated task adds a consumer and possibly advances a deadline, not another compute node. The representative retains the first task's class, grouping and preferred route. Original terminal tasks and explicit `deliver` tasks keep output aliases in request order. No algebraic rewriting is performed: `(A+B)+C` can share `A+B` with `(A+B)+D`, not with `A+(B+C)`.

Each node tracks ordered parents, children, unsatisfied incoming edges, remaining readers, attempted devices and optionally a checked report. Deadlines propagate backward. The ready heap compares, in order: earliest specified deadline, non-leaf first, local partition preference, more outgoing edges, then lower node index. These are selection hints, not execution or completion guarantees.

```text
waiting --admit--> prepare --miss/claim--> prepared --> compute
   ^                |                                    |
   |            busy peer                         Finished event
   |                v                                    v
   +----------- delayed                          queue for Check
                    memory / disk hit --+       /          |
                                        v      v        rejection
                                     accepted          retry / error
                                        |
                    emit, retain, regroup, publish, release reservation
```

`M/runtime.rs::Dispatch::drive` processes completions through a single event receiver. Each compute thread lazily initializes its worker after the first assignment. `Finished` releases its compute slot **before** inspection. Supervisors can check previous outputs while new compute is running. `Processed` drives admission, hit, retry or publication. No-directory, known-miss tasks can enter `prepared` without a loader.

`Plan::publish` decrements parent readers and unlocks each child only when all edges have arrived. Outputs count as additional readers unless streaming. A parent's value remains live until its consumers publish, not merely until they are launched. A repeated operand has repeated edges. Keep multiplicity and original delivery aliases intact when changing the planner.

---

## 07 / Supervisor assignment and rebalancing

The staffing policy is deterministic, not a trained neural model. `M/roster.rs` maps each team to its ordered set of pending unique node indices. Equality of entire remaining demand sets shares a lead. Partial overlap only shares nodes. With more groups than available slots, primary slots are reused modulo capacity. An idle non-primary slot can take a duty.

### Re-evaluation points

For `N` unique nodes, review after remaining work reaches `floor(N/2)`, then halve that threshold again. A 17-node plan can regroup at 8, 4, 2 and 1 remaining nodes. Two teams with sets `{p,x,y}` and `{q,x,y}` can merge once private tasks `p,q` finish and a review occurs. Equal remaining sets cannot later diverge within the same fixed plan. New requests belong to another group.

### Pressure signal

`Dispatch::staffing` samples the number of pending checks plus, when a directory is configured, `min(waiting.len(), 2 × devices.len())` potential loader duties. Samples are event-loop observations, not seconds. The pressure is global, not an attribution of delay to a single team.

```rust
// Roster::adjust, excerpt after updating the pressure and quiet counters
if self.pressure >= 2 && self.active < busy.len() {
    self.active += 1;
    self.pressure = 0;
    stats.helpers_added += 1;
    stats.peak_supervisors = stats.peak_supervisors.max(self.active);
}
if self.quiet >= 3 && self.active > self.base && !busy[self.active - 1] {
    self.active -= 1;
    self.quiet = 0;
    stats.helpers_released += 1;
}
```

Two consecutive samples with backlog strictly above active staffing add one helper. Three consecutive empty samples allow parking one idle trailing helper. No running check is revoked. Capacity is `min(max_supervisors, unique_nodes)`; the default maximum is available parallelism capped at four, or one if detection fails.

**Interpretation:** activation changes which pre-created threads receive work. A slow GPU with no inspection queue does not trigger extra supervisors. `merged_teams` describes initial equivalence, `regrouped_teams` later convergence and `leads_released` declining base demand. Helpers released at group shutdown count too. These counters do not measure CPU utilization or prove a speedup.

---

## 08 / Routing and batched execution

There are two distinct policies. `src/supervisor/policy.rs` belongs to the single-job supervisor. `M/runtime.rs::choose` and `M/model.rs` govern the concurrent manager. The enum comment on `Mode::Auto` describes the former, not every behavior of the latter.

| Mode | Concurrent manager | Single-job supervisor |
|---|---|---|
| Observe | Preferred route; no joins or result cache. Records accepted timings. | Runs preferred callback and records events. |
| Advise | Same passive graph execution; no separate per-node recommendation API. | Records a suggested route without applying it. |
| Active | Deduplicate, reuse and allow immediate flexible distribution. | Pending joins, storage, route policy and flexible retry. |
| Auto | Share exact nodes immediately. Gate normal diversion on measured alternatives. | Starts passive unless a pending/ready match or sufficient preferred-route history exists. |

### Cost model and selection

The manager keeps 512 recent accepted compute samples per history, keyed by class, shape, tolerance bits, route and local device index. Initialization and inspection are excluded. Batched time is divided equally among members. With at least three matching samples, sort the newest nine or fewer and take `times[len/2]`, the upper middle when even. Memory and disk hits do not train compute cost.

1. Reject tried or ineligible devices. A pinned task cannot change route. Auto normally requires known preferred-device costs and a known candidate cost for cross-route use. Missing preferred hardware or a failed attempt relaxes that rule for flexible jobs.
2. Start from an idle preferred worker if available. If its cost is known, a measured idle alternative can replace it when estimated time is below 90% of the current best. Unknown costs can preserve the ordinary choice. With no preferred slot idle, the first eligible idle alternative may be chosen directly.
3. A busy eligible worker can justify deferral when estimated remaining batch time plus its cost times the prepared and waiting queue length beats the idle candidate by that margin. This is a heuristic, not a deadline guarantee.

`send_workers` bundles only matching nonempty group tags, class, shape, tolerance and selected worker. Its target is ceil(ready prepared count / idle devices), capped by `max_batch` (default eight). `run_series` supplies a group; campaign tasks do not. Campaign **strip width** is a different mechanism. The GPU campaign fixture pins strips to GPU and assembly to CPU; it does not demonstrate learned CPU/GPU switching.

---

## 09 / CUDA execution and adaptive width

The strip interface is declared in `gpu/distill_series.h` and defined in `gpu/distill_series.cuh`, included from `gpu/dirac_gpu.cu`. The worker bridge is `C/gpu.rs`. The companion files `comparisons/supervisor/{bench_openblas.rs,campaign.rs}` show creation, device selection, the function pointer and ownership guard.

```c
int dirac_gpu_distill_strip(struct DiracGpuCtx *ctx, double **resident,
    int start, int n, int first, int columns, int width, double tolerance,
    int iterations, const double *basis, double *output, uint64_t limit,
    struct DistillStats *stats);
```

### Ownership and execution contract

Select the CUDA device before creating the context. Bind it to the exact operator and one immutable basis. The caller initializes `*resident = NULL` and preserves this state on its worker thread. Never transfer that pointer to a different context, device or basis. `Gpu::new` is unsafe because Rust cannot prove those properties. The C wrapper serializes via the context mutex. `columns=0` frees the retained allocation and clears the pointer. `Gpu::drop` attempts release before the owning guard drops; destructor errors are not propagated.

For a normal call, `0 ≤ start < T`, `0 ≤ first`, `first+columns ≤ 4n` and `1 ≤ width ≤ 32`. `distill_locked` ensures workspace, uploads or reuses the basis, constructs even/odd sources on-device, requests precision mode 4 (Poly8; see section 22), and projects via complex-double `cublasZgemm` with conjugate transpose on the basis. The output buffer holds `T·columns·4n` complex doubles. Host offsets are local to the strip even when source construction uses a nonzero `first`.

### Width experiment local to one worker session

For full strips with batch above eight in Auto/Active and `adaptive_width=true`, ignore the first measurement. Time three full groups, then three logical strips executed with width `ceil(count/2)`. Adopt half width if its median is strictly below `0.9 × full_median`. Use the decision for 24 eligible strips before probing again. Incomplete tails do not train or split. Widths ≤8 are not tested because the GPU already uses an eight-lane minimum on this path.

These are real assignments, not repeated inputs. Different column difficulty can bias the decision. State resets with the GPU worker; it is not the persisted device model. Disable probes, pin the route and version the ID for a fixed execution contract.

---

## 10 / Memory ownership and admission

The system manages explicit buffers. It cannot reserve CPU cache lines or promise that the GPU has enough memory based on the host admission setting.

| Resource | Scope and limit |
|---|---|
| Operator and host basis | Immutable borrows for the campaign. Fingerprint once per import. CPU strips borrow rather than duplicate the entire basis. |
| Unverified output payloads | `max_in_flight_bytes` defaults to 1 GiB. Each item must also fit `max_item_bytes`, initially `usize::MAX`. No automatic subdivision of oversized generic nodes. |
| Retained answers | `Manager::new(environment, retained_bytes, directory)`; zero disables RAM retention. Up to one record per KiB of budget (at least 256 if their payloads fit), evicting the least recently used for space; the few hundred bytes of bookkeeping per record are not counted. |
| Live dependencies / results | Separate `Arc` references. Output aliases, callback copies, queues, workspaces, disk serialization and user allocations are outside the admission bound. |
| Device basis | At most one resident upload per active campaign GPU worker/session. Each GPU needs its own copy. No retention across separate dispatches. |

### Scale arithmetic: 48 × 24³, n = 200

```text
T=48; S=13,824; d=800; B=16; 50 logical strips per start
host basis       16*T*3*S*n  = 6,370,099,200 bytes
one sink matrix  16*d*d      =    10,240,000 bytes
one strip        16*T*B*d    =     9,830,400 bytes
one full slice   16*T*d*d    =   491,520,000 bytes
all 48 slices    48*slice    = 23,592,960,000 bytes
```

Two full-slice output reservations fit 1 GiB, three do not. A single combined three-start output fails; separate eligible tasks can proceed in waves. A full gather still needs its live strips plus its result. Streaming releases final references after delivery and last use, not all parents eagerly. A blocked top-priority reservation can defer smaller items.

On GPU, `distill_alloc_basis` tries full residency only when the configured budget permits it and free memory leaves a **512 MiB reserve**, not a 512 MiB basis cap. Allocation pressure can force one-slice streaming. At fixed width 16 that means 50 source-slice uploads plus 50 complete sink sweeps: `50·(T+1)·132,710,400 = 325,140,480,000` bytes versus one full upload. Halving width changes this count. Grouped returns require residency, enough free space and at most 64 MiB combined projection scratch for the group.

---

## 11 / Numerical acceptance is layered

**A projected matrix is not a full spinor.** The final inspector cannot recover the unprojected solution or certify the Dirac equation from projection data alone. Separate the following three obligations in code, tests and reports.

### 1 · Worker: full equation for each source

For nonzero source `b_j`, require finite `r_j = ||b_j − D x_j||₂ / ||b_j||₂` and `max_j r_j ≤ tolerance`. For zero source, zero residual is accepted; a positive residual with zero denominator fails. The fixture uses `1e-10`. This is a relative residual, not forward error, and not a norm over the whole batch.

- CPU: `Series::cpu_columns` → `stream_columns` → `src/dirac/solver.rs::solve_mrhs_bicgstab` → reconstruction and `true_rel_residual`. The wrapper rejects failed convergence, nonfinite maxima and over-tolerance results before returning solutions for projection.
- CUDA: `gpu/dirac_gpu.cu::solve_full_dev_locked` reconstructs both parities, applies the full double-precision operator and reduces squared norms per lane. Extreme inputs may be internally rescaled. The norm calculation is on the corresponding scaled equation in that path, not a second independent check of the returned unscaled bytes.

```rust
// C/gpu.rs::Gpu::solve, after the synchronous call
if rc != 0
    || !stats.worst_residual.is_finite()
    || stats.worst_residual < 0.
    || stats.worst_residual > tol
    || !values.iter().flatten().all(|v| v.is_finite())
{
    return Err("GPU strip failed verification");
}
```

`-1` denotes invalid arguments/state, `-2` execution or resource failure, `-3` nonfinite residual and `1` failure to converge. Some nonzero paths can write projections before returning. **Discard the entire output on nonzero return.**

### 2 · Supervisor: structural validity

`MesonTable::from_checked` requires a nonempty payload of exactly the declared product of dimensions with finite real and imaginary parts. Restored disk records undergo format and digest checks too. A finite but scientifically wrong result can satisfy these structural checks.

### 3 · Application: report-level validity

Campaign invokes the supplied inspector for each original final report, including reuse. Internal-only nodes receive no application-specific physics check. In the replay the inspector checks every component against CPU output with strict absolute difference below `1e-9`. This is not a second independent solver implementation. Stored projections contain no residual vector or signed attestation.

---

## 12 / Cross-process cooperation

`Manager::cluster(environment, retained, directory, rank, size)` validates a nonempty path and `rank < size`. `Manager::slurm` reads `SLURM_PROCID` and `SLURM_NTASKS`. Each participant submits the same ordered plan. The rank is a scheduling hint, not part of result identity. Supply a trusted shared directory and distinct environment IDs for concurrent timing writers.

### Claim protocol

1. A ready node prefers its owner stripe `node_index % size == rank` after deadline and non-leaf priorities. A peer can still take unclaimed work. Each partitioned process limits outstanding packets to twice its local device count, including CPU compute devices. Unpartitioned lookahead is `2 × devices × min(max_batch,64)`.
2. `Packet::process(Duty::Prepare)` tries local memory and inspection first. On a miss it atomically creates the sibling `.busy` directory. The creator owns the lease. A peer that encounters an existing directory yields the packet rather than computing speculatively.
3. **After** acquiring the lease, inspect the disk file. A prior owner may just have published it. Valid reads avoid compute; otherwise compute, inspect and publish via same-directory rename.
4. The lease is attached to the packet, including ordinary retries. Its destructor attempts directory removal. A busy peer releases its admission reservation, enters the delayed queue and can process other work.

```text
A: mkdir busy -> load miss -> compute -> check -> rename -> drop lease
B: mkdir busy fails -> requeue -> mkdir busy -> load -> check -> hit
```

`M/cluster.rs::Wait` starts at 20 ms, subtracts up to 25% jitter, doubles the nominal interval to a 2 s maximum and caps each wait by the remaining budget. A still-busy response at or after the 600 s default budget returns `peer did not publish before timeout`, followed by the claim and its owner. This is not a watchdog on a CUDA call. A late successful acquisition is not rejected merely because the clock passed the deadline.

**Failure boundary:** hard termination may leave a lease. Never steal one based only on age. Confirm the owner is gone and use a fresh directory for recovery. Publication requires shared, coherent create-directory and rename semantics. There is no distributed transaction, guaranteed exactly-once execution across crashes, automatic garbage collection or remote GPU memory access.

Each participant receives all outputs. This can trade duplicated arithmetic for substantial filesystem traffic. The local process test proves protocol behavior on one host, not network-filesystem performance.

---

## 13 / Persistence wire format

`src/supervisor/storage.rs` wraps `MesonTable::encode` from `src/complex/table.rs`. The inner table alone is not a complete cache file. Let `P=16·rows·cols`. All integer and floating fields below are little-endian. Ranges are half-open; IDs and SHA-256 digests are byte arrays, not ASCII hex within the file.

| Byte range | Contents |
|---|---|
| `[0,8)` | Tolerance as one f64, compared exactly. |
| `[8,16)` | ASCII `BISMES01`. |
| `[16,48)` | 32-byte result ID. For Manager this is the derived node ID. |
| `[48,56)`, `[56,64)` | Two u64 dimensions, rows then columns. |
| `[64,64+P)` | Column-major f64 real, imaginary pairs. |
| `[64+P,68+P)` | CRC-32 over `[8,64+P)`, reflected polynomial `0xedb88320`. |
| `[68+P,100+P)` | SHA-256 over `[0,68+P)`, including tolerance and CRC. |

The filename is `{id_hex}-{rows}x{cols}-{tol_bits:016x}.bismes`. The whole file must be exactly `P+100` bytes. Old `P+68` records are misses. Do not silently accept them under the same validity assumptions. A failed disk load is treated as a miss; failure to save a newly computed result is an error for Manager, unlike the best-effort save in the standalone Supervisor.

```python
# Diagnostic only: integrity is not numerical acceptance or authentication.
from hashlib import sha256
from struct import unpack_from
from zlib import crc32

def inspect_frame(raw):
    assert len(raw) >= 100 and raw[8:16] == b"BISMES01"
    rows, cols = unpack_from("<QQ", raw, 48)
    assert rows and cols and len(raw) == 100 + 16 * rows * cols
    assert sha256(raw[:-32]).digest() == raw[-32:]
    assert crc32(raw[8:-36]) == unpack_from("<I", raw, len(raw)-36)[0]
    return raw[16:48].hex(), rows, cols
```

The production reader also checks the expected ID, dimensions, tolerance, finite components and inspection callback. A writer creates a unique temporary file, writes and syncs it, closes it, then renames it. This prevents reading partial reports; it is not a parent-directory fsync or protection from a malicious writer.

Timing snapshots are separate: `rates-v1-{environment:016x}` begins with a 32-byte SHA-256 of the remainder followed by at most 512 seven-u64 records. Corruption discards hints; it does not change answer equivalence.

---

## 14 / Application integration and failure semantics

### Finite graphs and streaming

`Manager::run` takes a `Sync` factory producing a mutable per-device batch function. The factory can be shared; the resulting function stays on its worker thread. `inspect(index, table)` can run concurrently and must be safe to repeat. It must not depend on execution order or block on a request to the same manager. Use immutable captures or synchronization with no circular waits.

`Campaign::run` returns all reports in original order on success. `Campaign::stream` instead calls a fallible `FnMut(index, table)` on the coordinator thread after acceptance, in completion order. An emission error stops the group. Prior emissions stand. Slow emissions block the coordinator. Keep the receiver idempotent and copy data if it must escape the callback.

### Continuous service

`Department::submit(Vec<Task>)` sends one nonempty envelope and returns a reply receiver. Parent indices are local to the envelope. `serve` waits for the first envelope, gathers up to `max_requests` within `delay`, rebases indices, runs a common graph and splits ordered outputs by per-envelope count. A zero delay drains only already queued requests. The queue capacity limits envelopes, not tasks or bytes. If producers fill it before the consumer starts, they can block.

The worker here receives the combined catalog and `&[Work]`, while `inspect` gets `&Task`, not the original envelope offset. Drop every producer handle to terminate the service. Separate groups retain the manager's model and configured answer cache, **not** per-group CUDA contexts.

| Failure | Effect in this snapshot |
|---|---|
| Bad parent, invalid device list, oversized task or required route absent | Reject before running the graph. |
| Initialization or compute error, wrong batch length | Failed packets retry only in Active/Auto when flexible and an untried device remains. A malformed batch fails all its packets. |
| Computed output invalid or inspection fails | `Outcome::Retry`; no child unlock for that answer. Consumers are checked with short-circuit `all`, so some may not run on rejection. |
| Rejected or unreadable cached report | Try another source, then recompute if necessary. A valid memory hit bypasses disk. |
| Worker unwinds, publication fails or no eligible worker | Abort the group. Worker panics are caught under unwinding, not process abort. Caller callbacks on the coordinator are a separate boundary. |

Group error means no successful aggregate reply. It **does not** roll back individually published files, accepted model samples, callback effects or earlier stream deliveries. Scoped threads are joined; cancellation is not GPU preemption. The service forwards a group error to that group's receivers and can continue.

---

## 15 / Instrumentation and accounting

Three measurement systems answer different questions. Do not add their durations or assume one can reconstruct another.

| Signal | Measurement boundary |
|---|---|
| `monitor::watch` and `Stats.operations` | Thread-local inclusive counts and times from instrumented calls on compute threads. Nested calls overlap. The manager aggregates them; this is not a GPU hardware trace. |
| `Stats.elapsed` | Entry to `Manager::schedule` through model persistence and report collection. Excludes `Campaign::new` and earlier physics graph expansion. |
| `Stats.demand` | Opt-in records for successful original submissions, including aliases. Acceptance times relative to scheduling start, not per-stage active time. |

### Interpret the counters

`requested` counts input tasks, not user reports. `common_steps` counts repetitions the planner recognized even in passive modes. `avoided` is the decrease in graph size. `shared_between_teams` counts nodes with consumers in different teams. A reused node may contribute both to deduplication and to a memory/disk hit.

For a successful ordinary dispatch, check `requested − avoided = cpu + gpu + memory_hits + disk_hits`. The right side counts accepted nodes, not attempts. `batches` counts assignments; `failed_attempts` counts failed packet attempts. `transferred` sums worker-reported bytes on correctly sized returned batches before final inspection. It can include rejected outputs and excludes unreported setup, CPU memory traffic and shared-file reads. `peak_in_flight_bytes` is reservation accounting, not RSS. `learned_samples` is the history length at dispatch entry.

### Collect real demand before making reuse claims

```rust
// Set this flag before run; d is the successful Delivery.
manager.capture_demand = true;
// ... run the campaign ...
d.stats.write_demand(writer, |entry| entry.leaf)?;
```

For campaigns, leaf entries represent solve strips, not gathers or final tables. The CSV schema is `stage,start_ns,end_ns,team,work_id,status`. Use one granularity, one coordinator's record per group and a fresh output file. The writer emits one overall run and request rows, not solve or transfer intervals. The included trace consequently has no stage coverage. Treat the IDs as private metadata.

```bash
python3 comparisons/workload.py evidence/demand.csv
```

Observed fixture: 20 successful strip requests, 12 unique IDs, four IDs shared by multiple teams. Repeated demand is `(20−12)/20=40%`. This is neither a time saving nor a production estimate. Across long workflows also measure reuse distance, cache pressure, stage intervals, failures, field changes and the cost of the uniquely requested work.

---

## 16 / Local evidence and its limits

**Design.** One RTX 5080, CPU affinity 0–5, generated `16 × 8³` field, two basis sizes, four final requests. Each timed arm creates a fresh GPU context, shares one basis upload within the arm, assembles and contracts reports and checks all four against CPU results. Six rotated rounds follow one warmup. The same CPU reference and generated inputs are outside all clocks. Initial campaign fingerprinting is separately charged.

| Median elapsed, ms | 7 vectors · width 8 | 12 vectors · width 16 |
|---|---:|---:|
| Independent: starts 0,0,0,3,5 | 100.342 | 203.703 |
| Hand-shared: starts 0,3,5 | 61.802 | 124.827 |
| Managed: automatic sharing and width policy | 63.093 | 108.905 |
| One-time campaign import, separate | 17.323 | 18.591 |
| Time change, managed vs hand-shared | +2.1% | −12.8% |

**Interpretation.** Versus independent execution, managed elapsed time fell 37.1% and 46.5%. Hand-sharing removes the duplicate starts too. On the smaller case management then costs 1.291 ms. On the wider case the warm difference is 15.922 ms in favor of management. It does not isolate a scheduler effect: GPU sub-widths can change and the code paths differ. The passive strip `CONTROL` line is not the timed independent series arm.

For `K` identical repeated dispatches, a simple estimate is `import + K·managed` versus `K·hand_shared`. The larger example crosses at two calls; adding import to one warm median gives 127.496 ms, above 124.827 ms. This arithmetic is not a measured cold-start or production forecast. The smaller example has no positive crossover under that model.

### Supporting checks in campaign/evidence

- `campaign.log` and `campaign-wide.log`: all raw times. `kit-demand.json` and `demand.csv`: separate overlap run.
- `kit-rank-0.log` and `kit-rank-1.log`: local processes split nine GPU nodes 5/4 and five CPU nodes 4/1, with 14 combined disk hits. `kit-restart.log`: 14 disk hits and zero campaign compute nodes. The test still constructs a CPU reference.
- `kit-tests.log`: 108 library, 22 integration and one documentation test passed. `kit-memcheck.log`: wide CUDA replay, zero reported errors or leaks. `ptxas.log`: 73 zero-spill entries for the compiled target. These checks cover the tested paths, not all shapes or architectures.

No production data, rival timing or successful multi-node run follows from these artifacts. Prior manager and supervisor measurements on other revisions are not combined with this snapshot.

---

## 17 / Runnable client: campaign on CPU

`examples/campaign_cpu.rs` is a complete Rust 2021 client. With `T=4` and `d=8`, sink 2 occupies complex offsets `128..192`. Width 3 tests two full strips plus a two-column tail. The ordinary series serves as a layout reference; this is not independent validation of its solver.

```rust
use bismuth::dirac::{distill::DistillationBasis, op::DiracOp, GaugeField, Lattice};
use bismuth::supervisor::{
    distill::Series,
    manager::{campaign::{Campaign, Request}, digest, Device, Manager},
    Job, Mode, Route, Supervisor,
};

fn main() -> Result<(), &'static str> {
    let g = GaugeField::thermalized(Lattice::new([4, 2, 2, 2]), 5.8, 2, 77);
    let op = DiracOp::new(&g, 0.15, 1.769);
    let v = DistillationBasis::random_orthonormal(&g.lat, 2, 111).vecs.concat();
    let s = Series { op: &op, starts: &[0], basis: &v, vectors: 2,
                     batch: 3, iterations: 600 };
    let job = Job {
        id: digest(b"example/cpu/v1"), rows: 0, cols: 0, class: 8,
        preferred: Route::Cpu, flexible: false, tolerance: 1e-10,
    };
    let baseline = s.submit(&Supervisor::new(0, None), Mode::Observe,
                            job, None, |_| true)?;
    let full = baseline.view().2;
    let c = Campaign::new(&s)?;
    let q = [Request::Slice { team: 1, start: 0 },
             Request::Sink { team: 2, start: 0, end: 2 }];
    let mut m = Manager::new(1, 1 << 20, None);
    m.capture_demand = true;
    for (mode, compute, hits) in [(Mode::Observe, 8, 0),
                                  (Mode::Auto, 5, 0), (Mode::Auto, 0, 5)] {
        let d = c.run::<()>(
            &mut m, mode, &q, job, &[Device::cpu(0)], |_| unreachable!(),
            |i, t| {
                let want = if i == 0 { full } else { &full[128..192] };
                let got = t.view().2;
                got.len() == want.len() && got.iter().flatten()
                    .zip(want.iter().flatten()).all(|(a,b)| (a-b).abs() < 1e-9)
            },
        )?;
        let a = d.stats;
        assert_eq!((a.cpu, a.memory_hits, d.reports.len()), (compute, hits, 2));
        assert_eq!(a.demand.iter().filter(|x| x.leaf).count(), 6);
        println!("{mode:?}: cpu={} hits={} avoided={}", a.cpu, a.memory_hits, a.avoided);
    }
    Ok(())
}
```

The first dispatch runs six strips plus two gathers. The second merges three strips, then computes three strips and two distinct gathers. The third obtains all five nodes from RAM. It still runs the final inspectors. `Series.starts` selects the baseline; campaign requests select their own starts. The CPU-only route makes the unused GPU factory unreachable.

---

## 18 / Runnable client: service and aliases

`examples/serve.rs` uses a constant worker to isolate the service contract. Two producers request the same operation. The manager must deliver two replies but execute one computation. Both requests fit before the consumer starts. Dropping the handles ensures `serve` terminates.

```rust
//! Two departments submit identical work before the owner drains its inbox.
//! No CUDA, no filesystem, no timers required. Capacity holds both requests.
use bismuth::supervisor::{
    manager::{digest, inbox, Device, Manager, Task, Work},
    Job, Mode, Output, Route,
};
use std::time::Duration;

fn main() -> Result<(), &'static str> {
    let (a, inbox) = inbox(2);
    let b = a.clone();
    let job = Job {
        id: digest(b"constant/v1:42+0i"),
        rows: 1,
        cols: 1,
        tolerance: 0.,
        class: 1,
        preferred: Route::Cpu,
        flexible: false,
    };
    let first = a.submit(vec![Task::new(job, 1)])?;
    let second = b.submit(vec![Task::new(job, 2)])?;
    drop((a, b));

    let mut manager = Manager::new(1, 0, None);
    let mut groups = 0;
    manager.serve(
        inbox,
        Mode::Auto,
        &[Device::cpu(0)],
        2,
        Duration::ZERO,
        |_| {
            Ok(move |catalog: &[Task], work: &[Work]| {
                work.iter()
                    .map(|w| {
                        if catalog[w.index].job.id != job.id {
                            return Err("unrecognized operation");
                        }
                        Ok(Output {
                            values: vec![[42., 0.]],
                            transferred: 0,
                        })
                    })
                    .collect()
            })
        },
        |task, table| task.job.id == job.id && table.view().2 == [[42., 0.]],
        |s| {
            groups += 1;
            assert_eq!((s.requested, s.avoided, s.cpu), (2, 1, 1));
            assert_eq!((s.teams, s.merged_teams), (2, 1));
        },
    )?;
    assert_eq!(groups, 1);
    for reply in [first, second] {
        let answers = reply.recv().map_err(|_| "missing reply")??;
        assert_eq!(answers.len(), 1);
        assert_eq!(answers[0].view().2, &[[42., 0.]]);
    }
    println!("PASS: two departments, one calculation, two deliveries");
    Ok(())
}
```

---

## 19 / Reproduction and fault isolation

The bundle contains a source snapshot, not an installed package. The CPU path uses Rust 2021, Cargo and the standalone `core/Cargo.toml`, without the vendor validation harness. The example runner verifies both supplied campaign manifests, builds in a temporary directory, runs both clients and removes its build directory.

```bash
# From the extracted handoff root, on Linux with Rust and Python 3:
sha256sum --quiet -c SHA256SUMS
bash examples/run.sh
python3 examples/check_evidence.py
cd campaign
cargo test --manifest-path core/Cargo.toml --release --locked --offline \
  -- --test-threads=1
```

### GPU path

On an allocated CUDA machine, from `campaign/`, run `bash comparisons/supervisor/run.sh` for the full local replay. It requires `nvcc`, cuBLAS, GPU access, the CUDA runtime, Rust and host compiler compatibility. Set `ARCH` for the target; the script defaults to `sm_80`. The two campaign flags select the measured workloads. The earlier series, peer and staffing checks are separate controls.

```bash
# Single-process, non-timing trace after the build. Use a fresh path.
lib="$PWD/target/rsi/supervisor"
export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
BISMUTH_STRIP_TRACE=trace.csv "$lib/bench_openblas" --campaign --medium
python3 comparisons/workload.py trace.csv
```

`comparisons/supervisor/campaign.sbatch` is PLEIADES-specific. It expects the shipped source manifest in the kit root and a shared writable submission directory. One node runs two timing comparisons. Two nodes run a different distributed correctness check with one process per node. A successful two-rank run must total nine GPU and five CPU nodes, fourteen disk hits and one `CAMPAIGN PASS` per process. Do not mix these tests or submit them just to read the documentation.

### Diagnostic sequence

1. **Wrong answers:** compare CPU series → CPU strips → GPU strips → gather → contraction. Test a nonzero `first`, a partial tail and distinct source/sink times. Inspect original indices and operand order, not just output lengths.
2. **No reuse:** check mode, ID namespace, exact tolerance bits, shape, pinned route and requested ranges. Distinguish within-plan avoidance from cross-run hits.
3. **Stalls or memory exhaustion:** inspect claim ownership, queues, separate budgets, parent lifetimes, retained results, CUDA scratch and per-rank duplication. Bounded reservations alone do not prove bounded process memory.
4. **Regression:** inspect raw trials, import, route changes, full/half calls, bytes and cache state. Compare to hand-sharing as well as independent calls.

---

## 20 / Handoff: what to preserve and what to build

### Non-negotiable invariants for future edits

- Preserve ordered parent multiplicity, output positions, per-consumer inspection and the distinction between cost class and answer identity. Version identity domains when changing a numerical convention or serialized layout.
- Keep the CPU and GPU equation checks per source. Never convert a worker error into a finite placeholder, accept a failed batch's partial buffer or authorize an answer using timing alone.
- Keep each CUDA context and retained upload with its device owner. Make failure and shutdown release leases. Do not wait synchronously for work submitted back to a supervisor or coordinator that must process that wait.
- Test cold, warmed, no-overlap, partial-overlap and fully repeated requests. Include import cost, memory high-water marks and tail behavior. A faster graph is not evidence that the underlying solver improved.

### Unimplemented scope and decision criteria

| Proposed extension | Evidence or design needed first |
|---|---|
| Long-lived GPU sessions across dispatches | Measure repeated uploads across groups. Define context invalidation on device, basis or operator change, cancellation and memory pressure. |
| Avoid projecting unrequested sink times | Measure sparse sink demand. Key sink coverage explicitly and compare against a full slice followed by selection. Preserve exact ordering. |
| Team-specific adaptive staffing | Attribute pending inspection and load time to each team, control starvation, and compare with the current global backlog policy at equal CPU capacity. |
| Distributed throughput | Run physical peers with the same source and field manifests. Measure shared reads, claim waits, storage growth and per-rank work; repeat after restart. |
| Production workflow benefit | Capture authorized real demand, solve/projection intervals and an optimized hand-shared baseline. Reproduce on held-out fields with real basis vectors and independent output checks. |

### Code review entry points

`M/tests.rs` covers grouping, pressure, fallback, deadlines, crash timeout, inbox grouping and peer behavior. `C/tests.rs` covers typed identity changes, streamed failure, operand layout and comparison with CPU series. `C/gpu.rs` tests width decisions. `src/supervisor/tests.rs` covers corrupt records and concurrent joins. `comparisons/supervisor/campaign.rs` contains the end-to-end CUDA fixture, not a production workload driver.

**Release boundary:** this bundle is for reproducibility and review. Use the actual repository governance and frozen verification scripts before promotion. Local correctness tests, fixture speed and compiler diagnostics are separate evidence; none substitutes for a release gate.

---

## 21 / Implementation sequence and trade-offs

This is a dependency-ordered reconstruction of the design, not a commit history. The source bundle contains the resulting implementation, not separate Git trees for each intermediate milestone.

### A · Establish a checked value boundary

The local supervisor wraps a coarse-grained callback instead of modifying every arithmetic kernel. `Job` declares semantics; `Output` moves owned values out of the computation. A checked `Arc<MesonTable>` lets consumers borrow one immutable allocation. Concurrent local requests use a mutex-protected register, condition variable and pending `OnceLock`. The owner releases the register lock before compute. An armed claim publishes an error to joiners on unwind.

**Why change that design?** It recognizes repeated whole jobs. It cannot see that two different final reports both require `τ(3,0)`. Nor can a single local CPU/GPU busy pair describe several devices.

### B · Extract graph semantics from execution

The manager builds a unique ordered graph before dispatch. `Plan` owns dependency bookkeeping; `Roster` owns service slots; `Model` owns rate history; `Dispatch` owns the mutable scheduling state. Compute and service threads communicate via channels rather than mutating the graph. That keeps inspection and I/O off the GPU context owner and gives the coordinator a single place to release dependencies.

Splitting a graph into tiny jobs has overhead. The typed matrix builder exposes useful intermediate arithmetic. The series builder uses whole starts to favor upload reuse. Neither discovers shared physics subproblems hidden in opaque user code.

### C · Lower physics requests to reusable strips

`Campaign` separates operator/basis import from request expansion. `Graph::build` emits Solve → Gather → Contract nodes. The CPU implementation borrows time blocks and accepts a column range. The CUDA implementation adds `first`, `columns` and an optional resident pointer to the internal path, preserving the existing whole-series ABI. That separation lets a partial tail share the same code as a full group.

### D · Extend coordination without global mutable GPU state

A worker owns the upload; peers exchange only checked immutable reports. The initial local peer experiment exposed excessive advance claims. In partitioned mode the lookahead now depends on worker count rather than maximum batch size. The observed 5/4 GPU split is evidence that both peers participated, not an enforced load balance.

The design intentionally favors reuse and auditability over speculative algebra. The consequences are visible: hashing has real cost, a cached terminal report does not prune its entire prerequisite graph, and a narrow sink request still projects every sink. Measure these costs before adding more scheduling policy.

---

## 22 / Integration signatures and review checklist

These are the public signature shapes from `M/mod.rs` and `C/mod.rs`. They are declarations for reference, not a standalone program. `'a` binds the borrowed campaign inputs and GPU wrapper; `G` is the worker's ownership guard. The Rust client in section 17 uses `G = ()` with no GPU.

```rust
pub fn run<F>(
    &mut self,
    mode: Mode,
    tasks: &[Task],
    devices: &[Device],
    initialize: impl Fn(Device) -> Result<F, &'static str> + Sync,
    inspect: impl Fn(usize, &MesonTable) -> bool + Sync,
) -> Result<Delivery, &'static str>
where
    F: FnMut(&[Work]) -> Batch,
```

```rust
pub fn stream<G>(
    &self,
    manager: &mut Manager,
    mode: Mode,
    requests: &[Request],
    job: Job,
    devices: &[Device],
    open_gpu: impl Fn(usize) -> Result<Gpu<'a, G>, &'static str> + Sync,
    inspect: impl Fn(usize, &MesonTable) -> bool + Sync,
    mut emit: impl FnMut(usize, &MesonTable) -> Result<(), &'static str>,
) -> Result<super::Stats, &'static str>
```

`Campaign::run<G>` takes the same arguments through `inspect` and returns `Result<Delivery, &'static str>`. In a generic manager callback, the index is an original **task**. In the typed client it is an original **request**. In `serve` the worker receives the rebased task catalog. Do not mix these index spaces. Errors are static strings, not a stable versioned enum.

### Before relying on the counters

- A `Stats.gpu` increment means a GPU worker returned an accepted node. It does not imply a particular inner solver path. `solve_schur_dev_locked` can switch from mode 4 to mode 0 after poor restart progress. Manager retries do not count such internal changes.
- `Stats.operations` exposes `gpu.strip.full` versus `gpu.strip.half` calls, not every sub-batch, iteration or precision transition. To attribute numerical speedups, collect solver-level counters separately.
- `M/service.rs` runs structural checks and calls the inspector, but user-defined `Output` has no mandatory residual field. A custom worker is responsible for failing closed. Do not label generic job output “residual-verified” unless its actual computation establishes that property.
- The example GPU binder is specific to its generated geometry and assumes successful context creation. Production adapters should surface initialization failure as `Err` so a flexible job can retry.
