# GPU271 | Fewer lattice passes for fresh Light solves

17 December 2026 · isolated experiment · not an A100 result or a production change

## Verdict

Take **Crest12** to the A100; keep plain Poly8 on Charm. On an RTX 5080,
Crest12 cut the time to deliver a Light answer by a median **11.31%**
against a live Pair12 control across six matched batches. Savings ranged
from 3.60% to 13.13%. That is not a guaranteed 10% margin: the median on
one field was only 6.78%. This is neither a result against QUDA nor a
claim about a production ensemble.

I challenged an assumption from GPU270: a larger response to an average
test vector necessarily makes the filter worse. The more aggressive
filter leaves over four times as much of the small projected probe as
Pair12, yet reduces the worst projected norm and consistently needed
fewer applications on our full-size batches. Slow directions can matter
more than average attenuation. That explanation is a hypothesis; the
work counts and wall times are measurements. A divergent batch, accuracy
failure or loss on a held-out field would change the recommendation.

## What was measured

One RTX 5080 (16,303 MiB reported), CUDA 12.0, 16 logical CPUs allowed,
16 independent right-hand sides per batch, mass −0.33, cSW 1.769.
Generated periodic 48 × 24³ fields, seeds 0x526606 and 0x526607,
beta 5.8, 12 thermalization sweeps. Same inputs within each comparison;
distinct warmup and scored batches. Fresh process per method. Times 6, 14,
22; use each ordering once across the six blocks. The clock includes both
transfers, GPU layout conversion, solve, solver-side full equation check
and completion, not the independent CPU verification or setup.

| Local method | Field 606 | Field 607 | Pooled ms/input | Applications | Estimated K pairs |
|---|---:|---:|---:|---:|---:|
| Pair12 (shift) | 123.19 | 127.28 | 127.06 | 44 | 572 |
| Edge12 | 119.11 | 123.14 | 121.12 | 41 | 536 |
| Crest12 | 114.80 | 110.74 | 112.75 | 37 | 488 |

Each entry is a median; odd application medians average two even counts.
K pairs = 12 × applications + 11 × (outer checks − 1), excluding FP64
work. All scored batches took five outer checks. Maximum independent
relative residual across 18 × 2 × 16 = 576 solutions was 1.851e−11
(rounded up); no policy changes. Six paired observations, not 576 timing
trials. Validate every lane with ||b−Dx||₂/||b||₂ ≤ 1e−10 in FP64 on
the original equation. Warmups do not count as additional wins.

**Selection:** Edge12 was the initial local hypothesis (3.25% median
paired saving); Crest12 was the aggressive alternative. Both won all six
vs Pair12. Crest12 was chosen after seeing local results, not declared
the local primary retroactively. A separate confirmation uses a third
field. The packaged A100 comparison fixes Crest12 before cluster data.

## Budget and limits

Local medians in seconds. First column from 16-input trials. Others
are **arithmetic models of repeated host deliveries**, not timings of
resident projection, a workload forecast or a sum of independent medians.

| Stage | 16 | 800 (50 batches) | 38,400 (2,400 batches) |
|---|---:|---:|---:|
| Pair12 delivery | 2.033 | 101.65 | 4,879 |
| Crest12 delivery | 1.804 | 90.20 | 4,330 |
| Crest12 range scaling observed extrema | 1.771–1.900 | 88.53–95.01 | 4,249–4,560 |
| Within Crest12: inner solver event interval | 1.640 | 82.02 | 3,937 |
| Difference of medians, not pure transfer | 0.164 | 8.18 | 393 |
| Outside clock: source prep incl. hashes | 0.168 | 8.39 | 403 |
| Outside clock: independent CPU check | 0.567 | 28.35 | 1,361 |

Crest12 one-time median CPU setup 2.482 s, host allocation 0.803 s,
GPU setup 0.275 s. Median first answer batch 5.581 s including prep,
range 5.465–9.047 s. The first Crest12 GPU setup took **3.844 s** vs
0.276 s for Pair12 in that block. Different warm-cache history is possible;
the cause was not isolated. A 3.57 s incremental setup cost at a 14.32 ms
median-rate advantage takes about **250 inputs** to repay. In general
break-even is extra setup / positive per-input saving; pay setup again
when the operator or process changes. Do not ignore cold starts.

Eliminating *everything* outside the local solver interval saves only
about 9.1% of Crest12 delivery. A local fit from matched work differences
is ~2.08 ms per application per input (observed 2.03–2.22), leaving
~36 ms not explained by application count at fixed four corrections.
Even with that slope, halving Pair12 time requires roughly 13 applications,
not 37. This is a local linear approximation, not a law for another GPU.
A structural change is needed for 2×, not another small coefficient sweep.

Historical A100 GPU266 job 23657921: QUDA MG/16 host delivery medians
152.08 and 156.14 ms/input. Historical milestones in ms/input:

| Target | Field 601 | Field 602 |
|---|---:|---:|
| Tie | 152.08 | 156.14 |
| −10% time | 136.88 | 140.52 |
| −25% | 114.06 | 117.10 |
| −50% (2× throughput) | 76.04 | 78.07 |

Do not compare the RTX numbers to that table. GPU266 used a different
Bismuth path. GPU271 must beat its live rival. Historical A100 Bismuth
resident Light (23635894) took 130.291 s for 800 including projection;
projection and return alone took 1.367 s. Even deleting that stage cannot
halve latency. Actual new resident costs on A100 are unknown.

## Engineering choices and research

1. **Change the filter, not its length. Implemented.** [Loe and Morgan](https://arxiv.org/abs/1911.07065)
   use polynomial roots and stability controls for GMRES. [Witzel](https://arxiv.org/abs/0809.1010)
   treats non-Hermitian Wilson approximation in a different application.
   We did not import either algorithm or assume a real spectrum. Our test
   trades greater transient growth for faster removal of stubborn errors
   inside restarted mixed-precision BiCGStab. This is not a novelty claim.
2. **Reduce startup traffic or stop inner work earlier. Implemented, not
   selected.** [Clark et al.](https://arxiv.org/abs/0911.3191) discuss
   reliable updates. Our outer loop instead recomputes FP64 defects and
   restarts. On development field 601, batch J0, Pair12 took 127.25 ms/input.
   Directly initializing the first search vector p=r instead of zeroing p,v
   then updating p took 126.75. Edge12 took 114.88 and Edge plus direct
   initialization 114.08. One batch does not establish a saving for the
   extra code. Relaxing only correction two from 5e−4 to 0.002 took 127.42.
   A separate traced run relaxing every correction still took 44
   applications and increased checks from five to six. We retained the
   original stopping policy. These probes are not part of the score.
3. **If the filter stalls, reuse a small correction space, not answers.**
   [Adaptive multigrid](https://arxiv.org/abs/1005.3043) targets difficult
   modes; [Long et al.](https://arxiv.org/abs/2601.05816) study multiple
   right-hand sides. Earlier CPU coarse solves saved sweeps but paid more
   in setup and transfers. A higher-risk GPU alternative: extract directions
   only from the first two paid Light tiles, orthonormalize selected solution
   differences U against their images C=(I−K)U so C* C=I, drop rank-deficient
   columns, then try y=U(C* r) before the next tile's correction. Recompute
   the actual defect; discard a nonfinite or unhelpful guess. Never train
   on future sources. Eight FP32 even-site directions with their images
   cost 509,607,936 bytes. Test 0 vs 4 vs 8 on eight new tiles, charging
   training, reductions and transfers; stop if later savings cannot repay
   setup in 48 remaining tiles. Not implemented: independent random sources
   may share too little, and Charm has few iterations to save. No Manager
   or CPU changes. No duplicate-demand credit in these results.

## Exact implementation and counterexample

After eliminating odd sites and scaling by the inverse even block, write
K=Aee⁻¹ Deo Aoo⁻¹ Doe. Each K is two neighbor passes. Set B=aK−(a−1)I,
Q=(KB)⁶, and solve with I−Q. Recover the correction using P with
(I−K)P=I−Q. Pair12 uses a=2; Edge12 uses 19/8; Crest12 uses 21/8.
Near z=1−ε the first-order decrease in Q is 6(1+a)ε, respectively
18, 20.25 and 21.75 times ε. For z=−0.6 all three can amplify error;
at z=1 none works. The projected test does not guarantee convergence.

    Inner: z=x; apply B,K alternately six times; return x−z.
    Recover: y=x
             for k=0..10:
                 u=x+K*y
                 y=a*u−(a−1)*y if k even else u
             return y

The initial y leaves residual Kx. A shifted update maps the residual to
B times itself; a plain update maps it to K times itself. This proves
the recovery identity in exact arithmetic. Changing only the inner
filter would be incorrect. verify_model.py checks both and a deliberately
wrong recovery on the independent tiny-field Arnoldi projection from
GPU270 ritz.rs. At dimension 96:

| a | Spectral radius of Q | Probe norm | Operator norm | Peak prefix norm |
|---|---:|---:|---:|---:|
| 2 | .489 | .036 | .561 | 1.52 |
| 2.375 | .448 | .078 | .527 | 1.99 |
| 2.625 | .428 | .157 | .507 | 2.31 |
| 3 | .715 | .442 | .973 | 2.78 |

GPU270 shift.py specializes hop_fused_mrhs_fp16_k on the odd-to-even
pass. GPU271 accelerate.py changes that specialization for both the
scaled-half residual path and FP32 recovery path. The old even value
is read in place by its own thread; neighbors come from the separate
odd buffer. Same grid, stream, scratch and ABI; no new launches or CPU
decisions. Sixteen inputs remain adjacent in GPU memory. Old and new
binaries are separately hashed; choose the old library to roll back.

Full-size Bismuth memory model: 127,401,984 real entries per even field
at width 16. Six FP64 arrays, eight FP32 pool slots, two FP16 arrays
and scales plus small reductions require ~10.01 GiB. Operator storage
~1.60 GiB. The canonical host path pins 3.797 GiB for I/O and reuses
the idle device pool for transposes. For resident delivery, basis, report
and projection scratch add ~6.43 GiB on device, totaling **18.03 GiB**
before CUDA context and library workspaces. This exceeds the local 5080.
QUDA has separate storage costs. The 40 GiB A100 is the intended test.

## Confirmation, boundaries and next decision

After selecting Crest12 I generated field 0x52660a, fixed three fresh
pairs (times 9, 17, 25), and tested only Pair12 vs Crest12. Keep these
observations separate from the initial screen.

| Batch | Pair12 ms/input | Crest12 ms/input | Applications | Crest12 / Pair12 |
|---|---:|---:|---:|---:|
| Q0 | 127.525 | 114.781 | 44 → 38 | 0.900072 |
| Q1 | 127.354 | 114.892 | 44 → 38 | 0.902143 |
| Q2 | 127.290 | 106.664 | 44 → 34 | 0.837963 |

All three won. The paired median **0.900072 narrowly misses** a strict
0.90 cutoff: 9.993% less time. All 192 checks passed (worst <1.939e−11).
The 2.08 ms/application model predicted savings 12.48, 12.48, 20.80 ms;
observed 12.74, 12.46, 20.63. This does not isolate cost per kernel.
On a one-batch stress probe at −0.35, Pair12 took 160.44 ms, Crest12
152.41 (60 → 56 applications). On Charm +0.15, plain Poly8 took
38.20 ms, Edge12 42.03, Crest12 **54.56**. Crest12 took 12 applications
of degree 12 instead of eight of degree 8. The kit targets Light only.
These probes do not establish a continuous mass threshold.

## Reproduction and go/no-go

All eight small matched methods passed. On 16 × 8³ both 800-column
audits passed with worst independent CPU residuals below 1.838e−11
(Crest12) and 7.556e−11 (QUDA MG/16); maximum relative column
difference <3.582e−10. Subsequent tables were compared against both
audits, not independently re-solved. QUDA tuning was disabled locally;
these times are **not** evidence of performance against QUDA.

In the local evidence directory run bash replay.sh. For the optional
offline probe use OPENBLAS_NUM_THREADS=1 python3 verify_model.py with
NumPy. To rebuild the kit in the repo run bash package.sh /tmp/kit271
from comparisons/em1/gpu271. In the extracted kit see README.md for
build dependencies, timings, checks and replay. The packaged solve uses
the a6025ad source snapshot plus isolated device and polynomial overrides.
Local results use the same generated CUDA bodies; the 5080 tests use
GCC 12 and a local MPICH build rather than PLEIADES modules. The raw
logs omit field hashes; separate digests, the launcher and locked schedule
identify the fields. Replay validates log consistency, not all floating
point work or the GPU hardware.

Test on fresh fields 608/609, three rounds per field, including Pair12
and QUDA MG at 1/4/16. Worst per-field paired median must be <1 against
each and ≤0.90 against QUDA for the 10% goal. Independently test a resident
800-source slice on 608, comparing three alternating pairs after full
independent audits, threshold 1e−8 on every table column. Report both
outcomes. Budget 20 min CPU preparation and two 60 min A100 allocations:
48 ranked visits at the historical GPU266 average of ~22.5 s per visit
would take 18 min before rehearsal; 8 slice processes at 130 s would be
~17 min before extra audits, tuning and overhead. These are planning
scenarios, not deadlines or predictions. Incomplete runs do not count.
The 800-source basis is generated, not measured physics eigenvectors.
No cluster submission, production gate, promotion, or CPU/Manager change.
