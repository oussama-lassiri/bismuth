# Beating openQCD on fresh Light solves · 17 December 2026

**Decision:** keep two 32-core teams and distributed initialization as the experimental control. Spend the next solver experiment on **fewer trips through the full problem**, not scheduling more people. Test the cost of the same mathematical work separately. No new default, Manager feature or claim of victory.

## The clock we need to beat

[CPU261.csv](CPU261.csv) records all 21 times from PLEIADES job 23637847, wn21205, one generated 48×24³ field, 32 smoothed synthetic inputs at time 16, four spins per spatial vector, mass −0.33, clover coefficient 1.769, antiperiodic fermion time boundary. Each program got the same 64 cores in turn. Scores include method-specific preparation but exclude common construction, input/output and separate verification. Bismuth's score is the slower team's sum of timed sections, **not** elapsed time to receive all files. openQCD's is setup plus 32 times its per-source solve timer.

| Three rounds, seconds | Round 1 | Round 2 | Round 3 | Median |
|---|---:|---:|---:|---:|
| openQCD 2.4.3, deflated | 38.5393 | 38.5474 | 38.7508 | 38.5474 |
| Bismuth shared-spread | 45.0976 | 44.8462 | 45.8955 | 45.0976 |
| Bismuth grid12-spread | 54.0859 | 53.0261 | 54.2742 | 54.0859 |

Bismuth lost all three. Median of paired ratios: 1.17017. Difference of medians: **6.550 s**. Cut 14.52% of our time to tie or **10.405 s (23.07%)** for a 10% time lead. The 34.693 s planning target moves if openQCD improves. A separate steady-state race must charge preparation once over many unique sources, not reset openQCD every 32.

All 18 Bismuth batches passed openQCD's independent check of 32 saved answers each, worst 8.013e−11 rounded up. This is 576 checks, not 576 independent inputs. The follow-up supplied all six CHECKED and PAIR records for shared-spread and grid12-spread: **zero fallbacks** in both methods across all three rounds. The other four methods' fallback counts and the input digest were not in the excerpt. The three openQCD batches passed Bismuth's check, worst 7.416411e−11.

## Three different clocks

| Median over three rounds | Shared-spread | Grid12-spread | openQCD deflated |
|---|---:|---:|---:|
| Process launch through exit, including files (s) | 57.482 | 66.148 | 59.960 |
| Algorithm-specific preparation (s) | 0.595 | 4.286 | 10.345 |
| Calculation after that preparation (s/input) | 1.391 | 1.554 | 0.883 |
| Sum of process peak memory (GiB) | 19.32 | 24.80 | 16.07 |

Bismuth shared-spread finished the **process** first in every pair (3.28% less time by median paired ratio). This is narrower than a production workflow. The process clocks in kit/compare.py and kit/runs.py include different launchers, common construction, input reads and saved outputs, not the extra verification. The timing gap outside the algorithm cannot be attributed to one component such as disk. Keep the 17% algorithm loss as the primary result.

For Bismuth, subtract build_s from solve_s on the slower team in each round and divide by 32 simultaneous-batch inputs, not 16. Do not subtract setup_s: that field is outside the score. For openQCD use the reported per-input solve_s. These are throughput costs on this batch, not single-input latency or a measured long stream. Each row is a separate median. Summed peaks are not simultaneous memory use. Removing the setup advantage exposes a **57.5% longer** post-setup time for shared-spread. A 10% lead at that rate requires about 0.795 s/input, a 42.9% cut. Reusing the same map longer is not enough on these numbers.

Recheck the [two-team records](CPU261-detail.csv) and [launcher and rival times](CPU261-clocks.csv) with [check_clocks.py](check_clocks.py) using Python 3 without -O. These are selected fields transcribed from the supplied records. Times are seconds. start is the team's first input index, not its socket. projection means combining solver corrections, not distillation.

## Where to look first

The earlier CPU259 placement run (23636651, wn21250) reduced shared from 86.614 to 45.884 s. **That gain is already in the new control.** The kit's touch.py changes how large working arrays are initialized in a private source copy; it does not prove which memory links were slow. Preserve that copy's hash or implement its behavior explicitly before rebuilding. A plain checkout is not the measured control.

CPU261 round 0 contains both Bismuth median scores. The team handling inputs 0–15 set the pace in all six runs, even as the assignment rotated. Its lead over the other team's time was at most 1.004 s for shared-spread. Merely making the slower team match the faster one cannot recover 10.405 s.

| Slower team, non-overlapping seconds | Shared-spread | Grid12-spread |
|---|---:|---:|
| Build method-specific workspace and map | 0.595 | 4.370 |
| Inside regions, including outgoing copies | 22.448 | 11.939 |
| Apply neighboring updates | 7.673 | 4.172 |
| Intermediate error checks | 1.286 | 0.418 |
| Transfer between full and reduced problems | 0 | 5.988 |
| Solve reduced problem | 0 | 7.186 |
| Other local work, by subtraction | 2.071 | 2.603 |
| Combine corrections | 4.931 | 11.215 |
| Other work, by subtraction | 6.094 | 6.193 |
| **Total before rounding** | **45.098** | **54.086** |

The map cuts region and exchange time by 14.010 s (378 → 202 sweeps). But transfers and the small solve alone consume 13.174 s; combining corrections adds 6.284 s (34 → 52 outer steps, window 2 → 4), and building adds 3.775 s. The net loss is 8.988 s. The local timer already contains all rows from inside regions through other local work. No separate addition. Even eliminating the small solve entirely with no other changes gives 46.899 s in this round, still worse than shared. A more useful correction must reduce later work too.

## What the other building does differently

The winning [openQCD release](https://luscher.web.cern.ch/luscher/openQCD/index.html) first makes a small map of mistakes that neighborhood repairs tend to leave behind. It consults the map, then performs three rounds of local repair. Inspect the released modules/dfl/dfl_sap_gcr.c, dfl_subspace.c and ltl_gcr.c. Its small solver eliminates alternating regions and treats stubborn global patterns separately. Its main/ms4.c solves one source at a time; it does not depend on duplicate requests. This is the principle behind [Lüscher's local deflation](https://arxiv.org/pdf/0706.2298#page=14).

Our winning shared-spread path has **no such map**. It works on eight inputs at once and combines the four spins within each half, remembering two earlier corrections. The optional [grid path](../../../src/dirac/shared/coarse/mod.rs) does have a map, but it costs more overall. In the actual configurations:

- openQCD: 663,552 sites / (6×6×4×4) × 20 = **23,040** complex unknowns per reduced system.
- Bismuth grid12: 663,552 / 4⁴ × (12 probes × 2 spin halves) = **62,208**. That is 2.7 times as many unknowns, **not** 2.7 times the time. The spaces, arithmetic, batches and solvers differ. Our [small solver](../../../src/dirac/shared/coarse/solve.rs) keeps one previous direction and stops at 16 steps or an estimated 2% remaining norm.
- CPU261 grid12-spread, every round: one team used 830 of 832 possible small steps, the other 797 of 800. Reaching the cap does not prove a miss. Log actual small errors and subsequent full corrections on the spread build. Making only the small solve free cannot by itself justify a change if the rest stays expensive.

[Frommer et al.](https://arxiv.org/pdf/1303.1377#page=18) use information from difficult errors to improve the map. [Espinoza-Valverde et al.](https://arxiv.org/pdf/2205.09104#page=8) study scaling each local block in the reduced equation. These motivate a better correction, not a promise of the same speedup here.

## New local tests, not PLEIADES results

[All local trials](light-local.csv) use the CPU259 archive at ccfaf30 with its distributed initialization patch. Rust 1.88, optimized bench_openblas, i9-14900KF CPUs 16–19 and 20–23, two concurrent teams; swap halves of the inputs in round two. Fixed operator parameters as above, synthetic seeds 0x5017 and 41832, 32 inputs per trial. Each screen alternates the order, then rotates it. Slower team's timed sections include workspace/map setup. Counts of passes and corrections sum both teams. Times for separate parts are medians, not additive. Local verification uses the library's original full equation on every answer, **not an external openQCD check**. No openQCD time from another experiment was used as a control here.

- **16×8³, time 5.** At three inner steps, raising the cap from 12 to 16, 20 or 24 made 2.320 s become 2.505, 2.824 or 2.785 s. With 24, outer corrections fell from 61 to 43, but total sweeps rose from 696 to 886. Adding a fourth inner step at 12 also lost (2.451 s). Do not optimize the meeting count.
- **Remembering four corrections instead of two** at 12 × 3 took 2.177 s, 638 sweeps and 56 corrections. Median paired time fell 6.2%. This tests earlier corrections within one solve, not reusing old answers. It does not establish a cluster gain.
- **Same small field, separate map screen.** grid12 with four local sweeps took 1.640 s with four previous directions and 1.658 s with two. Eight probes cut map preparation from 0.245 to 0.127 s but raised total time to 1.916 s with four directions. The matched no-map control took 2.310 s. The ranking is reversed at full size on PLEIADES.
- **24×24×8×8, time 8.** Switching from 4⁴ to openQCD-sized 6×6×4×4 regions reduced the time without a map from 12.232 to 11.914 s. With grid12 it **increased** time from 9.563 to 11.153 s. The small solver itself fell from 0.440 to 0.214 s, but total outer corrections grew from 79 to 95. This is the clearest warning against making the map smaller at any price. Both map geometries used all 16 small steps on every call. Measure quality, not just cost.

All **60 scored trials** (1,920 repeated input checks) passed, worst 8.982e−11 rounded up, no backup solves. The last geometry round was interrupted by process termination after three of four methods. The evidence archive retains those partial records; the scores use the entire replacement round, never the best of two. Input hashes were checked before and after the replay. The driver needed one isolated dispatch change: the kit recognized grid6 but only enabled the map for the literal grid command. Positive coarse-step counts confirm both map variants ran. No production code was changed.

## Experiment order

1. **Separate the map from the memory window.** The original comparison changed the map, the maximum sweeps (12 vs 4) and the number of earlier corrections (2 vs 4). Run grid12-spread with two corrections as well as four. That isolates the cost of the larger window within grid12; do not assume the map alone doubled combining costs. Log checksums and test an identical input order.
2. **Cheap control on the current winner.** On one 64-core allocation rotate shared-spread, wide-spread (retain four instead of two), both grid12-spread windows and openQCD deflated for three rounds. Keep the same sources, first-touch initialization, compiler, grouping and placement. Switch off cross-tile history. Keep two if four fails to reduce total time or exceeds memory; two more pairs can cost 1,944 MiB per team. CPU259 wide without spread did not win. Do not spend a campaign retuning sweep counts.
3. **Primary mathematical change: make the small correction useful.** Test consulting the map once per restart instead of on every correction, retaining ordinary regional repairs on the other steps. Compare against identical window and sweep limits. Reject this if the extra repairs cost more than the saved map visits. Before changing the small solver, measure true small-system error at the cap in a separate diagnostic build. Compare current grid12 with a version that factors each 24×24 self-block once, uses those factors to eliminate alternate regions, then reconstructs them. Only use this when every connected edge joins opposite colors, factors are well conditioned and finite, and the basis has full rank. Otherwise keep the original small solve and log the reason. Validate against explicit tiny matrices, including odd wrap, open boundaries and dependent probes. Do not confuse a reduced residual with the final answer. Count setup. If the small equation is already solved adequately but large errors remain, prioritize one adaptive rebuilding pass using poorly corrected directions in place of random probes, rather than a tighter small solve. Keep the number of probes fixed. Change one thing at a time.
4. **Reduce repeated full-data passes on either path.** In shared/mod.rs, test applying incoming changes when the next region starts work, while its data is close to the worker. Use distinct read/write buffers or provably disjoint regions; finish pending updates before norm checks and exit. Keep the existing two-phase version for same-color wraps. Preserve update order, zero-source clearing and the final full check. [Heybrock et al.](https://arxiv.org/pdf/1412.2629#page=4) discuss local packing, but do not assume half-size messages halve our traffic: a periodic 4⁴ region exports 240 distinct full sites today, versus 512 directional half-sites (256 full equivalents). Measure bytes, barriers and elapsed time. If combining dominates instead, accumulate the final update norm while writing the updated error, in the same precision and order. [Long et al.](https://arxiv.org/pdf/2601.05816#page=8) show why batch width and memory behavior must be tested on the actual processor.
5. **Choose by workload.** The extra map starts 19.39 s away from the 32-input target. Do not advance it for short jobs unless total time beats the best shared path. For a long stream compare measured post-setup cost before committing to 800 unique inputs. Reuse setup only for an identical operator. No third level until a profile shows remaining small-system cost warrants it. End each hypothesis after two failed attempts. Budget roughly four parts reducing mathematical work to one part reducing data movement.

## What qualifies as winning

- Freeze settings on the calibration case; then use three unseen fields, at least two CPU nodes and five alternating pairs per field/node. Include actual spatial eigenvector sources as well as the generated controls. Recheck both plain SAP and deflated openQCD, including a fair settings search on calibration data. Freeze the fastest verified rival for each workload. Separate 32, 64 and 800 inputs. No field or node median loss; require median paired time ratio ≤0.90 per claimed case. Record variability and memory, show both setup-inclusive and steady-state results, and report process wall time separately. A wall-time loss rules out an end-to-end win.
- Recheck each saved answer on the original full equation in double precision with both implementations, relative error ≤1e−10, finite, no missing columns or silent backup solves. Keep failed attempts and timings. Report fallbacks, never credit them to the new method. Retest Em1-like and Charm separately, not as evidence from Light.
- Repeat on one clean candidate revision with full provenance. Retain the frozen checks, zero spills, formatting and separate +3% Complexity Tax requirement; no release based on these timings alone.
- **Audit boundary:** measure actual overlapping stage times and time-weighted identical demand before expanding the Manager. Use [the trace format](../../../BISMUTH_TECHNICAL.md) and [offline summary](../../workload.py); the latter counts repeats, not recoverable seconds. Include lookup, inspection and publication costs. Keep timing classes out of future result identity, budget concurrent reports explicitly, protect the whole versioned record and back off peer waits with a hard timeout. These are separate reliability items, not solver gains. A projected report cannot independently prove the full equation. No GPU ranking until a verified QUDA retry; no extrapolation to a 30-day production job.
