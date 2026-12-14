# What changed and what the tests show

**Update.** [The two-pass comparison](GAPS.md) separates Bismuth and native workers into different processes. Use it for current per-case rankings. The earlier paired timings below can be sensitive to competing worker pools.

14 December 2026 · Compared with `astra-interim` at `0267ec7`. The measurements below are local experiments on a shared Xeon. The repository's acceptance machine is a Core i9-14900KF. The frozen gate, 120-line ticket cap and complexity rule remain in force. This multi-part proposal exceeds the ticket cap and has no acceptance run or qualifying BENCHLOG entry.

## Two wrong answers fixed

| Input | Previous result | New result |
|---|---|---|
| Two diagonal operators with cancelling complex contributions | 256i | i |
| A = [1] and three independent right-hand sides [1, 1e−50, 0] | [1, 0, 0] | [1, 1e−50, 0] |

Both failures were reproduced against the unmodified interim source. [Precision tests](../tests/precision.rs) also exercise reordered columns, subnormal inputs, nontrivial corrections and cancellation across chunk boundaries.

The first fix checks both components against an input-based scale, then recomputes suspect diagonal contributions using the existing exact accumulator. Products with the diagonal weights still round. The trigger is a heuristic. Extremely ill-conditioned dense projections and overflow remain outside this guarantee.

The second fix keeps one LU factorization, scales each right-hand side separately, and uses the worse of the whole-matrix and largest individual backward error to select an iterate. `solve_f64_ir_report` exposes both, the column index, the chosen iterate's correction count and the fallback flag. For the identity example both errors were zero and no fallback or correction was needed. A small backward error alone does not bound the solution error for an ill-conditioned matrix.

## Where the memory went

For the generated 21 × 21 table at side 1,300, the original path stored 42 full projections. Generating the 14 diagonal contributions on demand reduced this to 28. Holding 14 dense sinks while reusing space for at most six dense sources brought it to 20. The chunk partials add 413 × 441 complex entries. Caller scratch fell from **1,138,594,128 to 543,714,128 bytes**. The first source batch fills the last lanes of a six-column panel. Later batches reuse the same storage. A failed check in the last batch leaves the output untouched.

### Final comparison in one executable

Four allowed logical CPUs, separate processes, one cold call then the median of three repeats. Peak is process memory, including inputs and retained buffers. The ordinary oneMKL implementation is an independent control using this project's three-source streaming algorithm. Its speed depends on that implementation.

| Side | Implementation | Cold ms | Repeated ms | Peak KiB |
|---:|---|---:|---:|---:|
| 800 | Bismuth default | 765.4 | 537.1 | 381,552 |
| 800 | Bismuth low memory | 630.9 | 537.9 | 381,368 |
| 800 | oneMKL control | 691.9 | 552.4 | 351,040 |
| 1,300 | Bismuth default | 3,635.7 | 2,103.4 | 1,565,784 |
| 1,300 | Bismuth low memory | 2,663.5 | 2,238.2 | 782,280 |
| 1,300 | oneMKL control | 2,751.1 | 2,154.0 | 900,136 |

At 1,300, low memory cut peak usage by **50.0%** with **6.4% longer** repeated calls than the default. In a separate build against unmodified interim the penalty was 15.7% at four CPUs and 12.2% at eight, with peak down 50.1% and 56.0%. The smaller layout is opt-in. The spread between trials is large enough that small timing leads should be treated as unresolved.

[All table trials](evidence/tables.csv) include output hashes, scratch bytes, first and repeated times. The six sizes 800, 1,024, 1,040, 1,296, 1,300 and 1,312 matched the interim table byte for byte. The largest absolute real or imaginary difference from oneMKL was 5.98e−10 at 800 and 1.93e−9 or less at 1,300. The exact-integer fixture checked 441 entries with an independently expanded dense trace. None of these synthetic inputs establishes agreement on research data. The next acceptance test needs a real configuration, independently agreed tolerances and the total pipeline cost.

## Where Bismuth stands on this CPU

One identical suite per vendor process. Each case contributes one median from six timings for each implementation, including both execution orders. A win means a strictly lower median. These 19 cases are four real rectangular products and real, complex and symmetric products at five square sizes. Exclude native batches, alternative complex algorithms and solves from this count.

| Competitor | Bismuth wins on one CPU | Bismuth wins on four CPUs |
|---|---:|---:|
| Intel oneMKL | 0 / 19 | 5 / 19 |
| OpenBLAS | 4 / 19 | 0 / 19 |
| BLIS | 9 / 19 | 15 / 19 |
| faer | 1 / 19 | sequential control only |
| OxiBLAS | 3 / 19 | sequential control only |

The Rust entries use the oneMKL process to avoid counting the same cases three times. faer won 18 in all three vendor processes. OxiBLAS won 14 to 16. The alternative OpenBLAS and oneMKL three-product complex calls each beat Bismuth on all five single-CPU sizes. These comparisons cover the stated APIs, compiler, host and inputs. They cannot establish a ranking across architectures. The historical i9 results involved a different CPU and test mix.

**Batching.** In the four-CPU run of 1,024 products at side 32, the Bismuth and oneMKL native calls took 0.918 and 0.965 ms. With a one-thread BLAS loop spread over four application threads they took 0.866 and 1.069 ms. The latter includes launching the control's threads. On one CPU, native oneMKL took 1.520 ms against 2.572 ms for Bismuth. A large win over a serial loop is poor evidence of a faster individual kernel.

**Solves.** On one CPU in the oneMKL process, the automatic method took 0.531 ms on the dominant 373 system, 2.479 ms on the rotation case and 2.794 ms on the wide case. The corresponding direct Bismuth solves took 2.428, 2.595 and 2.354 ms. The first automatic solve used Jacobi, the second mixed precision, the last full f64 fallback. For multiple solutions from a fixed matrix, reuse the factors. The reuse measurement omits factorization.

**Thread scheduling.** Trying a one-thread default for square f64 LU through side 384 improved 21/21 small multi-worker cases in the first ordering and 14/21 with the binaries reversed. Two larger controls, 512 at two threads and 1,838 at four, regressed more than 5% in both orders of both trials. The cause remains open. The experiment was discarded. Use scoped `with_max_threads` after measuring the intended workload.

## Evidence and limits

- [One CPU](evidence/one-cpu.csv) and [four CPUs](evidence/four-cpu.csv) contain 3,192 checked timings from the isolated runner. Odd sample numbers run forward and even ones reverse. Each row gives the worst error across those calls. [Binary hashes](evidence/binaries.sha256) identify the local controls. See [reproduction instructions](README.md).
- [Exploratory products](evidence/products.csv) and [solves and worker sweep](evidence/solves.csv) include earlier trials with all control runtimes in one process. Their worker teams can interfere. Do not combine them with the isolated results. [Scheduling experiment](evidence/schedule.csv) retains the ordinary LU rows from the four passes in old, candidate, candidate, old order.
- In the table log, `preliminary` compares intermediate builds, `control` uses the packed version before source streaming, `matched` uses the same direct rustc settings on interim and the streaming variant, and `final` uses the comparison executable with both Bismuth layouts. The direct builds used one code generation unit, optimization level 3 and 64-byte function alignment. The comparison crate was built in release mode from outside the root Cargo configuration with its own lockfile.
- Linux x86-64 on an Intel Xeon Platinum 8573C VM. Rust 1.100.1, OpenBLAS 0.3.34 Haswell CBLAS and 0.3.29 LAPACK, BLIS 1.1, oneMKL 2026.2.2 LP64 GNU threading, faer 0.24.4 and OxiBLAS 0.2.4. Final masks were CPU 3 and CPUs 0–3. The worker sweep allowed CPUs 0–7. The VM exposed nine logical CPUs. These are allowed masks, with no assurance of exclusive physical cores. Some runs overlapped builds, including builds on a disjoint mask. Multi-worker results were particularly noisy. Some oneMKL solve timings varied by an order of magnitude.
- The Arm64 checks used a scalar Linux build and QEMU user-mode emulation. The isolated pool test ran directly in its child mode with serial test scheduling because emulation cannot re-execute a foreign binary through the host kernel here. No native Arm, GPU, hybrid i9 or end-to-end research run was performed. No public package name or distribution license was assigned.

Run `python3 -I comparisons/check_evidence.py` from the repository root to recalculate the counts, memory figures and timing medians from the archived samples.
