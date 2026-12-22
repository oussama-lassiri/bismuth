# Bismuth | Research and engineering brief for the next agent
Snapshot: 17 December 2026, through GPU270. It predates the final GPU and CPU races of 20 December; read [their results](final-20261220/results-final-20261220/RESULTS.md) before you rely on any standing against QUDA or openQCD below. This is a standalone prompt. Start here even if you have no repository access.

**Standing correction for all new runs:** follow [the comparison policy](../BASELINES.md).
Check current upstream sources, tune and retain the strongest validated rivals,
and verify the exact production workload separately. Em1 used QCDlib with
two-grid-improved openQCD deflated SAP GCR; the QUDA-LapH citation is for
X252 nucleons. Neither establishes the group's current build. Do not submit a
single-control screen as a production or best-rival comparison.

## 1. Your assignment

Act as a numerical linear algebra researcher, CUDA performance engineer and skeptical experimentalist. Design a substantially faster way to deliver **correct lattice-QCD answers**, not just a faster individual kernel. Challenge our approach. You are free to replace the algorithm, representation or execution order if you preserve the scientific question. Our best current idea is a baseline to attack, not a conclusion to defend.

First explain where you think we are wasting work and quantify it. Then propose competing designs, develop the strongest one down to equations, memory layout, executable pseudocode and a falsifiable experiment. Include an unconventional design of your own. Research prior art before claiming novelty. If you have the code and implementation authority, prototype and test the most promising idea in isolation. If you have only this prompt, still deliver the derivation, numerical model, prototype or precise implementation plan and tests. Do not invent benchmark results or say you read unavailable files.

**The practical goal:** beat the strongest matched QUDA GPU path on one NVIDIA A100, especially for fresh Light-quark solves and complete 800-source distillation. Preserve or improve Charm separately. Longer term: beat openQCD on identical CPU resources and reduce total campaign time and GPU-hours, including setup, delivery, recovery and real reuse.

**The ambitious goal:** find a credible path to twice the throughput on the complete fresh workload, or demonstrate quantitatively what prevents it and what would have to change. This is a design challenge, not a forecast or a replacement for the existing benchmark rules. A 2× speedup means half the time for the same answers on the same resources. Show milestones at parity, 10% less time, 25% less time and 50% less time. Do not count extra GPUs, duplicate requests or weaker accuracy as a faster solver.

Priority today: fresh GPU Light work, then full resident distillation and a distinct Charm path. Avoid another broad CPU parameter sweep or a new management layer without a measured reason. Do not wait for cluster access to design or falsify ideas locally.

## 2. What Bismuth is and what a researcher wants

Bismuth began as a Rust dense linear algebra library (real and complex BLAS/LAPACK, C and Fortran interfaces, AVX2/FMA kernels). It now has CPU and CUDA Wilson–clover operators, iterative solvers, distillation, some meson contractions, and an optional CPU-managed execution service. Dense benchmarks against OpenBLAS/oneMKL are separate from physics results. The research context is the type of distillation work done by the Knechtli/Korzec group at Wuppertal. We do not have their full production inputs or a breakdown of their reported long-running workload.

For one fixed background gauge field and mass, solve D X = B for many source columns. The same sparse complex matrix D acts on all columns. It combines local spin/color mixing (clover) with nearest-neighbor hops in four dimensions. A column is one right-hand side (RHS). Different columns can share operator reads without sharing their answers.

- Main grid: 48 × 24³ = 663,552 sites. Smoke grid: 16 × 8³. Four spin × three color = 12 complex numbers/site, 24 real doubles for a full-precision spinor. Time is the first dimension. Periodic gauge field, antiperiodic temporal fermion boundary, openQCD spin convention, clover coefficient 1.769. Other supported boundaries are not interchangeable.
- Test masses m0 = +0.15 (Charm) and −0.33 (Light). Light typically requires many more corrections. −0.35 was a stress test. These are numerical settings, not measured physical masses. “Em1” can mean the grid or a separate intermediate CPU test setting. Never identify a synthetic field as a real ensemble.
- The GPU solve screen uses generated fields (beta 5.8, 12 thermalization sweeps) and 16 normalized time-localized sources: four seeded spatial/color complex sign patterns, each placed in four spin components separately. It is not a distillation slice.
- The actual target is a compact table called a perambulator. For source time t0 and sink time t, with V(t) the spatial/color basis extended over spin, compute τ(t,t0) = V(t)ᴴ [D⁻¹]_(t,t0) V(t0). Form sources, solve on the full grid, project at every sink, deliver the table. Do not materialize D⁻¹. There are 200 basis vectors × 4 spins = 800 columns at one start, 50 batches of 16. All 48 starts would mean 38,400 solves per configuration and mass. Current GPU tests use random orthonormal vectors, not the group's measured Laplacian eigenvectors.
- Downstream examples gather selected sinks and contract forward and reverse propagators with two ordered banks of 21 operators, yielding 441 connected entries. This is not a full spectroscopy analysis, disconnected contributions, gauge generation or statistics. A historic large CPU table timing gap has unresolved original-input provenance. Do not use it as a reproduced win or regression.

### Memory and movement budget

One double-complex spinor: 127,401,984 bytes. A batch of 16: 2,038,431,744 bytes one way, 4,076,863,488 round trip. Keeping canonical and native input/output pairs takes 7.59375 GiB before solver workspace. The canonical host order is [RHS][parity][site within parity][24]; the native GPU order within each parity is [site][24][RHS]. The 200-vector complex FP64 basis occupies 48×200×3×24³×16 = 6,370,099,200 bytes. One output start is 48×800²×16 = 491,520,000 bytes, convention [sink time][source column][sink spin/vector][real,imag]. Sixteen projected columns occupy 9,830,400 bytes. Size the simultaneous peak, not just one array. Include operator copies, scratch, reduction buffers, coarse matrices, CUDA context, library workspaces and CPU pinned buffers.

## 3. What is measured, and what is not

The key distinction is **local RTX 5080 vs cluster A100**. No A100 timing for Pair12 is in this snapshot. No full-size matched 800-input A100 win is established. Earlier summary documents may predate the following results.

### GPU266: strongest completed matched A100 evidence

PLEIADES jobs 23657919, 23657920, 23657921, one A100-SXM4-40GB on gpu21005. Bismuth source a6025adcb013e7e336016ea53e12cea1e58495c5 with benchmark instrumentation. QUDA c1224c5881a3cd947952de7ebf817319b9a6af61. Two generated fields, three scored fresh batches per method per field, a distinct warmup per process. 84 ranked visits, 32 diagnostics plus four repeats. All 3,776 full-size CPU checks including warmups and repeats passed, maximum relative error 7.581e−11 rounded up. These are not 3,776 independent timing samples. The evidence archive had six omitted tuning files; recorded timing checks could be replayed, not the complete tuning state.

Warm medians in milliseconds per input (lower is better). “Call” starts with native buffers ready, not pure GPU arithmetic. “Delivery” includes required layout changes, copies, solver checks and synchronization from pinned standard input to pinned standard output. Setup, source generation, allocation and independent CPU verification are separate.

    Mass    Field       Bismuth Poly8 call   Bismuth delivery   Best QUDA delivery
    Charm   0x526601          34.559              60.003          42.570 BiCGStab/16
    Charm   0x526602          34.472              60.658          40.634 BiCGStab/16
    Light   0x526601         166.127             191.382         152.084 MG/16
    Light   0x526602         169.762             194.952         156.137 MG/16

The predeclared worst field/rival paired median Bismuth/QUDA was 1.49278 Charm delivery, 0.84835 Charm call; 1.27937 Light delivery, 1.11405 Light call. Ratios are computed per matched round, then summarized. Do not divide independent medians to reproduce them. QUDA already accepts the canonical host layout. The Bismuth call excluded its CPU transposes. **We lost both delivery races.** Bismuth did return the first batch sooner in all six comparisons per mass against those repeated-delivery rivals; tuning state was shared, not every process was cold.

QUDA used the clover Wilson operator, direct even-even preconditioned solve returning the full solution, no initial guess, FP64 outer, FP32 sloppy/refinement, FP16 preconditioner precision, full precise links and 12-real lower-precision reconstruction, true residual enabled, tolerance 1e−10, maximum 1,500 iterations. Tested two-level default-test multigrid (MG) with GCR, plus non-MG BiCGStab and GCR on Charm, all widths 1, 4, 16. GCR window parameter 8, reliable delta 0.1. Not an exhaustive QUDA tuning study. A serious new claim should also test competitive tuned configurations, charging tuner cost separately with equal tuning opportunity. Earlier job 23657072 compared only MG on one field and repeated the same batch. Its apparent Charm win and near Light tie are not the current delivery result.

### What the latency budget implies

In GPU266, pinned buffers cut median one-way upload/download for 16 from about 143/163 ms to 78/78 ms. But pinned parallel CPU layout conversion still cost about 26.70 ms/input Charm and 25.36 Light. In five of six Light rounds the Bismuth inner timer alone exceeded QUDA MG/16's entire delivery. Layout alone cannot fix Light. With an illustrative 2 ms/input layout cost, the old paired data require roughly 19.38 ms/input off the Light call to tie, 34.62 ms to lead by 10%. For Charm the corresponding 10% layout budget is about 2.10 ms if nothing else changes. These are conditional budgets, not new timings.

For scale, relative to 152.084 ms/input, 10%, 25% and 50% time cuts mean 136.88, 114.06 and 76.04 ms/input. These are example design budgets, not universal pass thresholds. A phase taking fraction f of current elapsed time, accelerated by s with everything else fixed, gives overall speedup 1/[(1−f)+f/s]. A new setup costing ΔS seconds and saving Δt seconds per fresh input breaks even after ΔS/Δt inputs only if Δt>0 and the same setup stays valid. At 76.04 ms, a nonoverlapped 9.75 ms transfer floor would leave about 66.29 ms for everything else. Derive a separate bound when data stays on device. Never multiply a local speedup into an A100 timing and call it measured.

## 4. How our GPU solver works and what we changed

Split sites by parity. Write D = [[Aee, Deo], [Doe, Aoo]]. Eliminate odd sites, left-scale the even equation, and define

    K = Aee⁻¹ Deo Aoo⁻¹ Doe
    b' = Aee⁻¹ (be − Deo Aoo⁻¹ bo)
    (I − K) xe = b'
    xo = Aoo⁻¹ (bo − Doe xe)

One K costs two nearest-neighbor passes and local inverses. CUDA packs 16 independent RHS lanes together, reconstructs SU(3) links from 12 reals, and uses scaled FP16 storage for hops and inverse clover, FP32 arithmetic/work vectors and high-precision checks. This is batched independent BiCGStab, not true block Krylov. Kernels combine hopping and clover application. Scratch is reused under a context mutex; device reductions, fused updates and persistent workspaces avoid repeated allocations. Some scalar decisions still involve the host. Do not assume the solver is one uninterrupted device kernel.

The outer correction loop recomputes FP64 errors, rescales and masks lanes, runs cheaper inner iterations, updates the FP64 solution and checks the original full equation after reconstruction. In the pinned polynomial path the inner tolerance includes a 5e−4 floor before residual normalization, not the returned tolerance. The solver can change precision on stagnation. Count such events; benchmark candidates with unexpected switches get no credit. mv counts polynomial applications, not BiCGStab iterations or individual hops. rst includes the last convergence check on successful ordinary exits.

### Attempts worth knowing before proposing another one

- Plain Poly4 → Poly8. For degree d the inner operation is I−K^d; the correction uses P=I+K+…+K^(d−1), so (I−K)P=I−K^d. Reuse odd reconstruction work, coalesce reductions, pack clover at half precision with a scale. Historical RTX work found a hybrid FP16→FP32 Poly4 and forcing a 40 MiB L2 persistence window slower. A degree sweep through 24 helped little: Poly20 saved only about 3% on that Light workload. A longer polynomial costs more per application.
- **Bismuth already implemented GPU multigrid** (D21, gpu/dirac_mg.cuh). Eight test vectors, chiral local orthonormalization, 2⁴ blocks, batched transfers and a low-precision coarse operator with restarted flexible GCR(2). A 4⁴ variant lost local coherence on our rough field. The smaller blocks reduced about 392 iterations to 52–55 but left 41,472 coarse sites. Historical RTX Light time about 230 ms per input including setup/800 versus about 140.5 for our Poly8 Schur clock. These historical clocks are not GPU266. Any new MG proposal must explain how it changes total work, not just iteration counts. A third level is a hypothesis, not a known cure.
- A100 job 23635894 kept the full basis on the GPU. Streaming requested 50×(1 source + 48 sinks)×132,710,400 bytes ≈325.14 GB per start versus 6.37 GB resident. Wall medians fell from 34.192 to 21.166 s Charm and 143.031 to 130.291 s Light for 800 inputs including projection. Light solve cost barely changed. Generated inputs, no matched QUDA slice and no independent table proof. This gain is already exploited.
- GPU269 moved both transposes to padded shared-memory tiles on the GPU using the solver pool only before and after the solve. FOLD8 combines layout work with magnitude and final equation checks. Local full-grid single observations in ms/input: Charm CPU transpose 49.65, device 38.16, folded 37.70; Light CPU transpose 161.88, device Poly8 151.12, Poly6 156.88, Poly12 142.91. These are exploratory. On one separate Light Poly8 profile, ms/input: inner polynomial 89.03, dots/norms 9.61, search updates 10.63, combined update/reduction 13.05, correction 7.84, both GPU layout kernels together ~0.62. Not independent additive wall clocks. Reprofile Pair12 before optimizing those shares.

### GPU270: our best tested local Light candidate, Pair12

We changed the error polynomial, not just the length. A 96-step twice-reorthogonalized real Arnoldi probe on the actual FP64 K of a separate small field 0x526600 estimated real parts −0.242…0.960 and |imaginary part| up to 0.448. This is one projected operator, not a certified large-grid spectrum. For Bc=(K−cI)/(1−c), we tested Q=(K Bc)^6. At c=0, 0.50, 0.56, 0.63 projected operator norms fell 0.678, 0.561, 0.536, 0.502, but maximum intermediate norms rose 0.970, 1.522, 1.865, 2.407. The starting-vector residual norm at 0.63 rose to 0.196 versus 0.036 at 0.50. We chose c=0.5 for cost and stability, not because it was proven optimal.

    B = 2K−I; Q = (K B)^6
    inner(x):
        z = x
        repeat 6 times: z = 2*K(z) − z; z = K(z)
        return x − z
    correction(x):
        y = x
        for k = 0..10 inclusive:
            z = x + K(y)
            y = 2*z − y if k is even else z
        return y

The correction is essential. For r=x−(I−K)y, shifted updates multiply r by B and plain updates by K. Starting with y=x consumes one plain factor; the eleven remaining factors commute in exact arithmetic. Hence (I−K)P=I−Q. Applying the old correction would solve a different problem. Near z=1−ε the new Q behaves like 1−18ε instead of 1−12ε. But at z=−0.6 the factor z(2z−1)=1.32 amplifies error. Non-normal matrices and rounding matter; no short fixed filter is uniformly safe.

Implementation: shift.py specializes two odd-to-even CUDA paths. At even k, each thread reads its own old even value before overwrite: scaled half for inner hops, FP32 for the correction. Neighbor reads come from a different odd buffer. Final plain subtraction unchanged. No extra full vector or kernel launch; extra read and register pressure remain. stream.py separately folds packing into two search updates and skips one correction copy only in the unshifted version. BOTH12 retains that copy. One exploratory result of 118.04 ms BOTH12 versus 119.54 Pair12 is insufficient to credit combining them.

**Measured locally on RTX 5080, not A100:** full 48×24³, two generated fields 0x526601 and 0x526602, fresh times 7/15/23, one warm and scored batch of 16 per visit, all six method orders once. Same pinned host layout and GPU conversion for all. Six scored observations per arm in matched order, ms/input:

    Block         601/t7    602/t7    601/t15   602/t15   601/t23   602/t23
    Poly8         157.021   162.904   157.139   157.339   154.256   160.200
    Poly12        155.085   155.320   155.362   151.464   151.438   155.399
    Pair12        127.270   127.138   123.386   127.425   127.428   127.710

Pooled medians 157.24 / 155.20 / 127.35 ms. Pair12 won all six, with median paired time savings of 19.65% vs Poly8 and 17.88% vs Poly12. Median mv: 84 / 60 / 44; for these successful runs rst=5, estimated K applications d×mv+(d−1)×(rst−1) = 700 / 764 / 572 excluding outer FP64 work. All 576 CPU checks passed, worst 1.987e−11 rounded up, no switches. Sources were fresh, but one field had been used for exploration.

Transfer check on a new field 0x526605, time 11, one batch per case. Poly8 → Pair12 in ms/input: Light 156.83 → 123.30; −0.35 stress case 207.98 → 160.82; Charm 38.24 → 42.13. On Charm the total K count rose from 85 to 105 despite lower mv. Same-batch probes Poly6 39.90, Pair6 40.56, Pair8 44.49. **Keep Charm separate.** Do not infer a production mass cutoff. A small 16×8³ 800-input rehearsal passed against QUDA MG/16, with two independent 800-source audits, maximum CPU error <7.56e−11 and maximum table-column difference <3.66e−10. QUDA tuning was disabled locally. No speed claim from that rehearsal.

## 5. CPU: what we learned from openQCD

The early ~7.5× loss was a one-run combined comparison, not today's gap. We parallelized preparation and checks, reduced copies, batched independent sources across AVX2 lanes, split the two sockets into teams and spread initial memory writes. The latter matters: in CPU259 shared went from 86.61 to 45.88 s in the placement experiment. Do not isolate a cause without controls. The later CPU261 head-to-head confirmed 45.10 vs 38.55 s for 32 Light inputs. CPU259 Charm and intermediate Em1 plain batches still took 14.13 vs 6.73 and 33.05 vs 17.88 s respectively; these are older comparisons.

openQCD 2.4.3 uses alternating local subdomain repairs (SAP) inside GCR. Its deflated path builds approximate difficult directions via inverse iteration and smoothing, restricts them locally, and solves a smaller system. It pays preparation to accelerate repeated solves. Our CPU experimental path uses eight-source tiles, alternating regions, a short direction history, and optionally a reduced map from probes already smoothed with 18 sweeps. Reusing earlier work in CPU256 was inconsistent; the Light three-run median for learn4 was 76.49 s versus 75.74 plain and 38.94 deflated openQCD.

CPU264, 64 PLEIADES cores, generated Light field, 32 inputs, three rounds:
- Control job 23657209: folding neighbor updates into local work cut shared 45.4068 → 42.3674 s. Wider history alone 44.2483. Deflated openQCD 38.5226. Fused took 9.98% more including setup, **48.14% more after setup** (1.30507 vs 0.88099 s/input). The wider process clock favored us by 8.6% paired, including I/O but excluding external checks. Not a long-stream victory.
- Math job 23657210 on another node: grid12 54.6796, elimination on the reduced map (schur) 49.5474, shorter history (schur2) 46.3784, map at restarts only 67.7325, wide 43.7990, openQCD 38.4705 seconds. Schur2 after setup 1.31356 vs 0.88208 s/input. Do not rank variants across different nodes as matched.
- Diagnostic 23657211: elimination removed 16-step cap hits (98/102 → 0/102), yet 446/812 active columns still missed a 2% intermediate target versus 749 before. Final answers passed. Neither map size nor step count is proven the sole cause.
- CPU265 was local, 16×8³. Named timers exposed full-error work with at most eight parallel sources in that stage. More repairs per map visit reduced visits but increased time. One inverse-like improvement of the smoothed probes followed by rebuilding the same-rank map saved ~5–8% after setup, lost overall at 32 and helped on one 800-input small-grid trial. Do not project this onto PLEIADES.

Do not suggest “just add batching,” “pin threads,” “try MG,” “reuse previous answers” or “increase degree” without explaining the missing mechanism and the control that isolates it. A faster stencil or fewer iterations can still mean slower delivery.

## 6. The management vision: useful, but a separate experiment

Think of GPU workers doing regular arithmetic and CPU supervisors preparing jobs, inspecting results and detecting overlap. A manager can regroup teams, change inspection capacity, choose among available devices and share exactly identical work. Slurm grants resources. Our service cannot create hardware or observe arbitrary programs. CPU/GPU cooperation should reduce work or hide a real wait, not add a synchronization point to every kernel.

What exists in the experimental tree:
- A Rust supervisor and manager with a dependency graph, readiness and capacity control, separate device workers and inspection. Observe/Advise record opportunities without sharing. Auto can join proven duplicates and normally compares at least three verified samples per route with a switching margin. Active can try unmeasured devices. Teams with identical remaining work can share a lead; backlog can activate spare inspectors. This is not a GPU thread scheduler.
- A Campaign API breaks requests for a full slice, a sink, or a connected table into common projected strips, gathers and CPU contractions. Connected requests need both directions. A single-sink request currently projects other sinks as well. A session can retain the basis, test full vs half strip execution and stream inspected reports. Keep route, algorithm, width and adaptive behavior fixed in solver comparisons.
- Mathematical identity binds operator, input bytes, basis, geometry, boundaries, accuracy, applicable route/algorithm contract and ordered dependencies, not human team names or timing labels. Include any extra reproducibility semantics in Job.id. Never merge approximately equal inputs or reassociate sums based on algebra alone. 1 GiB default unverified output budget holds two full starts, not eight; stream strips. Scratch, live parents and retained results are separate.
- Campaign268 adds restartable projected strips in a trusted private store. Rank-first ownership, stealing missed work, leases, bounded jittered backoff and checked publication. SHA-256 covers tolerance and encoded table including the older CRC. Timeout is not permission to steal from a live peer. A producer exiting successfully is NOT a completion certificate; the final verifier must check the expected set. This distributes independent work, not one lattice across MPI nodes.
- A projected table cannot certify the original spinor residual. The worker must check the full solution before projection. A later inspector can verify metadata, finiteness, checksums and independent reference comparisons. Keep those guarantees distinct.

Campaign267 A100 job 23661275, generated 16×8³. Seven-vector case independent / hand-shared / managed = 133.019 / 82.502 / 84.680 ms. Twelve-vector case 144.687 / 91.732 / 105.996. Management avoided GPU calls (20→12 and 15→9) but lost to manual sharing. Earlier near-2× manager wins deliberately repeated half the work. Real duplication is unknown. Use capture_demand, write_demand and comparisons/workload.py on approved traces; collect stage times separately. Report zero-duplicate and hand-shared controls, cold and warm cache, and useful unique outputs per GPU-hour. No extrapolation to a 30-day production campaign.

## 7. The next experiment already designed: do not accidentally redefine it

GPU270 is a packaged experiment, not a released default. At this snapshot no cluster submission or result is confirmed. Check current evidence before resubmitting. Preserve its unmodified control and schedule if developing a successor.

- Stage 1 builds pinned sources, generates unseen full fields 0x526603 and 0x526604 and a tiny rehearsal field. Reserve the unseen fields for validation, not coefficient fitting. Use separate development seeds for new work.
- Stage 2 rehearses eight arms and a tiny 800-source slice, then runs 48 full-sized Light visits: GPU8, GPU12, **PAIR12 primary**, STREAM12, BOTH12, and QUDA MG at 1/4/16. Three rounds per field (times 8, 16, 24), rotating and reversing order. Each visit is a fresh process with a distinct warmup, then one scored delivery. All methods in a block use identical source fingerprints. The rank job runs in its own allocation with its own tuning directory. Same A100 within the ranking. QUDA tuning enabled at scale; reject new tune entries during scoring.
- Stage 3 on field 603, t0=24: Pair12 vs MG/16, one independent full-slice audit each, then three alternating matched pairs. Upload the common basis once per process before timing. Timed: generate sources on GPU, solve, project with the same FP64 complex cuBLAS VᴴX, return the whole table. Excluded and separately disclosed: setup, warmup, independent audit, file writes. Both solver paths operate on device inputs/outputs. Count all 50 tiles. An 800-column slice is one timed observation, not 800. The ranking and slice jobs may get different A100s.
- Rank statistic: divide candidate time by rival time in each matched round. Take median of three for each fixed field/rival pair. Report every ratio and the **largest** of these medians across the two fields and three MG widths. Below 1 leads, ≤0.90 meets the screen target. No choosing a different candidate per round. Slice statistic: median of three paired total-time ratios vs MG/16, reported separately. A win at one clock is not a win at another. Record first-use, setup, repeated delivery, resident throughput, complete process, memory and verification time separately.

### Scientific acceptance

Reject nonfinite inputs, outputs, norms, times and errors explicitly before comparisons. For every nonzero column require independent FP64 ||b−Dx||₂ / ||b||₂ ≤ 1e−10 on the **original unscaled full equation**; handle a zero source explicitly without dividing by zero. No average masking a bad column. Test extreme scales, zero lanes, tails, permutations, boundary signs, stale storage, cancellation and repeatability. Match operator conventions, source hashes and lane order. Record code and binary hashes, loaded libraries, hardware, precision, solver parameters, tuning, iterations, restarts, inactive lanes, switches and failures. Do not count fallback work as a candidate win. Preserve failed trials. A job exit code is not validation.

For every rank visit check both deliveries independently on CPU. For the resident slice, the separate audit copies all 800 answers per solver and checks the full equations plus CPU projection spot checks at 1e−10 normalized error. Scored calls retain solver checks and compare every table column against both audit tables, max relative 2-norm difference ≤1e−8. Do not call this independent full-spinor verification of every timed tile. Small residual, solution agreement and bitwise reproducibility are different claims. Require real approved gauge data and matching eigenvectors, operator definitions, multiple unseen configurations and independent references before production claims.

## 8. Where to look if you have the code

Paths below are relative to the Bismuth repository. Commit a6025ad was rewritten before publication; it is fc75843 in the public history, with the same src and gpu trees. The later experiments are in the commits above fc75843, so a clean checkout of that commit alone does NOT contain them. Different rows used different builds. Do not silently combine them into one system result.

- Physics reference: src/dirac/{mod,gauge,clover,op,solver,distill}.rs. CPU: mrhs.rs, mg.rs, shared/{block,krylov,history,vector}.rs and shared/coarse/schur.rs under src/dirac/. CPU clocks: comparisons/em1/light-20261217/{CPU261.csv,CPU264.md,CPU264-pleiades.csv,CPU265.md}.
- Core GPU: gpu/dirac_gpu.cu, especially solve_schur_dev_locked, solve_full_dev_locked, hop_fused_mrhs_fp16_k, apply_inner and post_poly; gpu/dirac_mg.cuh for existing MG; gpu/distill_series.cuh for series execution. gpu/meson_gpu.cu is a different stage. BENCHLOG.md rows 211–229 and APEX_VERDICT.md are historical, not the current QUDA ranking.
- Under comparisons/em1/: a100/ has GPU266 inputs, bridge.rs, quda-select.inc, rival.hpp and analyze.py. gpu269/ has device.cu, prepare.py, fold.py, gpu_engine.hpp, slice.cpp, projection.cu and validators. gpu270/ has RESEARCH.md, ritz.rs, fit.py, shift.py, stream.py, challenge.py, regression.py, local_report.py, assemble.py and package.sh. The last two build a temporary kit from a hash-checked GPU269 parent. Changes are generated against private CUDA includes, not installed into the production solver. Inspect the generated code, not just Python substitutions.
- Management: src/supervisor/manager/{plan,identity,roster,runtime,service,lease,demand}.rs and campaign/; campaign/README.md; comparisons/supervisor/{MANAGER.md,campaign.rs,resume.rs,recovery.py}. See comparisons/em1/buw5/SCIENCE.md for the physics scope.
- Local proof: GPU270-local-evidence.zip → gpu270-local/START-HERE.md and bash replay-local.sh. Standard Python 3.9+ for log replay. Optional NumPy only for the offline fit.py. Replay is not a solver rerun. Bismuth's numerical core uses Rust std/core, not a new third-party runtime.
- Cluster kit: pleiades-gpu270.tar.gz, SHA-256 92a989ce7b9f9bcebf8003f80086f0fb66bcb44d4918f278cf6401a5d94d80f7. Extract in a new private directory. Read gpu270/README.md. Reuses the existing GPU266 QUDA build, not included. Rust 1.88, GCC 14.3, CUDA 12.9.1, OpenMPI 5.0.8, sm_80. Scripts submit.sh, status.sh, collect.sh, replay.sh. Each GPU allocation requests one A100, 16 CPU cores, 96 GiB host RAM, one hour. No assumption of available cluster access. Original GPU266 evidence archive SHA-256 a09009eaa0b2a59fef59458e6e2150d9f1cf2b80dd56552691de9c5727848e36.
- If working in the repo, read AGENTS.md and SPEC.md first. Respect roles and frozen files, preserve unrelated work, isolate experiments, benchmark only through the programs AGENTS.md section 7 allows, never monopolize the live host. No added runtime dependencies. Explain unsafe invariants. Production tickets have gate and BENCHLOG requirements and a >50-net-code-line +3% measured GFLOP/s rule on the relevant suite. Two failed attempts end a hypothesis. A solver wall-time win alone does not waive release rules. This prompt does not authorize cluster spending, contacting anyone or merging.

## 9. How to attack the problem

Before optimizing our favorite idea, derive your own bottleneck model. Distinguish fewer operator applications, cheaper applications, less movement, fewer synchronization points and less work requested. Account for overlap with a critical path, not just sums of inclusive timers. Bound speedup if a stage became free. Charge setup once per actual operator lifetime and derive a break-even number of sources from measured setup and per-source costs. Test the model against a second workload. Never count the same saving twice.

Explore alternatives across these levels; the examples are challenges, not prescribed answers:

1. **Numerical algorithm.** Can a short real factored filter or stable conjugate-pair recurrence be designed against measured difficult directions and rounding, minimizing *time to a verified answer*, not maximum eigenvalue magnitude? Derive both inner and correction recurrences, cost extra reads, constrain prefix growth, and provide a counterexample. Can we infer a good policy from work already paid for without leaking validation data?
2. **Structural acceleration.** Can the 800 related sources fund a reusable low-mode representation, a recycled or block method, or a selective coarse correction only for stubborn directions? Distinguish exact duplicate outputs from shared subspaces for distinct inputs. Explain how you beat our previous coarse-grid cost, handle rank loss, memory growth, synchronization, inaccurate corrections and setup amortization. Include a no-reuse control.
3. **Hardware and dataflow.** Consider moving scalar decisions off the critical host path, reducing whole-vector passes, grouping by convergence, overlapping projection with later solves, or avoiding intermediate spinor traffic entirely. Show actual bytes, dependencies, register/scratch cost, timeline and numerical hazards. Compare with existing fusion, persistent buffers and GPU transpose. More streams do not guarantee overlap.
4. **Rethink what must be computed.** If the consumer only needs certain sinks, operators or contractions, can an exact reformulation avoid a whole stage? State precisely when the smaller output is acceptable. Keep a full-equivalent benchmark. Put stochastic, approximate or physics-changing alternatives in a separate research track with an error model and required scientific approval.
5. **Cooperative system.** If you use CPU supervisors, show what information they observe, how it changes decisions, what the GPU does concurrently, how stale advice fails safely and how to measure benefit against a fixed expert schedule. Include the case of zero duplicate demand. Do not turn per-iteration GPU work into a CPU round trip.

Research leads, not proof of our performance: Loe & Morgan on stable polynomial roots (arXiv:1911.07065); Witzel on non-Hermitian Wilson approximation (0809.1010); Clark et al. on mixed precision (0911.3191); Babich et al. on adaptive multigrid (1005.3043); Long et al. on multiple RHS layouts (2601.05816); Grebe on compute-bound multi-RHS multigrid (2610.35526). Verify primary sources, find contrary evidence and check current QUDA implementations. Distinguish an original combination from a new mathematical discovery.

## 10. Return this, in order

1. **Verdict:** the strongest idea and why. Name one assumption in this brief you would challenge and what would change your mind.
2. **Quantitative budget:** per stage and per 16/800/38,400 sources, setup and memory included. Label each number as measured, derived, modeled or unknown. Give a credible range, not a fake point estimate. Identify what must become faster for 2× and what cannot possibly get us there alone.
3. **Ranked alternatives:** at least three genuinely different mechanisms, including one high-risk idea and one cheap falsification. For each state prior art, what we already tried, the essential difference, correctness argument, expected effect on Charm vs Light, bottleneck it may create, failure condition and experiment cost. Compare against the strongest available rival, not just old Bismuth.
4. **Buildable design:** equations, pseudocode, buffer lifetimes and byte counts, kernel/CPU boundaries, exact files/functions, interface changes, numerical safeguards, tests, rollback and performance counters. Include a minimal implementation or patch if possible. Show how to separate the effects of individual changes.
5. **Decision experiment:** smallest local test that could disprove your idea, then a matched A100 plan with fixed scoring, unseen fields, controls, runtime estimate and explicit stop/go criteria. Say which outcome triggers a different approach. Leave clean evidence for another agent to reproduce.
6. **Plain-English summary for the owner:** what is real, what is still uncertain, and what one experiment is worth doing next. If a bold target is implausible, explain why and identify the best achievable alternative.

If the optional source appendix accompanies this prompt, use its exact code and data to test your reasoning. It is not required to start.

Do not return generic tuning advice, an unranked literature list, or a promise to investigate later. Give us a proposal that can be proven wrong and, if it survives, built.
