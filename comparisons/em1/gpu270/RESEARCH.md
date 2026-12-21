# GPU270 · Reducing the work inside a Light solve
17 December 2026 · experimental branch of the benchmark, not a production change

**Result.** On the local RTX 5080, Pair12 took less time than both existing
methods in every one of six matched full-size Light batches. Compared with
the same-length Poly12 it saved 17.9% of delivery time (median of paired
reductions). The evidence points to fewer passes through the lattice, not a
faster transfer or more lenient accuracy test. This is a result against our
own baselines. We have **not** beaten QUDA on an A100 with this code.

## Research question and prior evidence

GPU266, PLEIADES job 23657921, was a fairer comparison than the preceding
one-field trial. The provided archive hashes to
a09009eaa0b2a59fef59458e6e2150d9f1cf2b80dd56552691de9c5727848e36.
Across two generated fields, the worst field/competitor median of paired
Bismuth/QUDA Light times was 1.27937 including host layout work and 1.11405
inside the call. The latter still includes copies. Even free layout conversion
would leave a gap. At unchanged rival time, cutting a 1.11405 ratio to 1
requires a 10.24% time reduction; reaching 0.90 requires 19.21%. These are
historical budgets, **not** an estimate of GPU270 on A100. Do not multiply
an RTX result into an A100 clock.

GPU269's local, separate P0l0 instrumented batch measured about 89 ms/input
in the inner polynomial and 7.8 ms in its correction versus about 0.62 ms
for both GPU layout conversions together. Only one profiling sample. The
older degree sweep (BENCHLOG.md, D25) also argues against treating degree
as the only variable. Thus target how many times the GPU reads the lattice,
while continuing to handle sixteen independent sources at once.

### Why this direction, rather than a larger software layer?

- [Loe and Morgan, polynomial preconditioning](https://arxiv.org/abs/1911.07065)
  make residual-polynomial root placement and stability explicit. We borrow
  that question, **not** a GMRES-derived polynomial. A fully fitted root
  sequence can require complex arithmetic and delicate ordering. Start with
  two real factors and no per-field setup cost.
- [Witzel, non-Hermitian Wilson approximation](https://arxiv.org/abs/0809.1010)
  motivates looking beyond a real eigenvalue interval. The application there
  is Monte Carlo, not this linear-solve comparison. We measured the actual
  complex spread, transient growth and one vector's response. A Chebyshev
  ellipse is another option if the spectral shape varies across fields.
- [Clark et al., GPU mixed precision](https://arxiv.org/abs/0911.3191)
  show the importance of high-precision error control amid cheaper arithmetic.
  We retain Bismuth's restarted corrections and full FP64 check; we did not
  import their reliable-update algorithm. A small projected-table difference
  is not proof of an accurate solve.
- [Long et al., multiple right-hand sides](https://arxiv.org/abs/2601.05816)
  study data reuse and layout tradeoffs. Keep the 16-source layout fixed
  and test packing work separately. Their CPU performance does not predict
  this GPU's speed. [Grebe, multi-source multigrid](https://arxiv.org/abs/2610.35526)
  also makes a strong case for benchmarking against batched, not single-input,
  multigrid. QUDA/MG at widths 1, 4 and 16 stays in the challenge.
- [Babich et al., adaptive Wilson multigrid](https://arxiv.org/abs/1005.3043)
  address an important limitation: a fixed short polynomial cannot uniformly
  eliminate near-null modes. A coarse space is a credible next architecture
  if this approach stalls especially close to criticality. It introduces
  setup, storage and transfer costs absent from the present experiment.

These are design precedents, not a novelty or priority claim. None of these
papers establishes the accuracy or speed of this particular implementation.

## Design, probe and falsification

After eliminating odd sites and scaling by the local even block, the reduced
operator is I−K with K = Aee⁻¹ Deo Aoo⁻¹ Doe. Each K is two neighbor passes.
The benchmark's plain degree d solves with I−Kᵈ and then maps the correction
back with I+K+…+Kᵈ⁻¹. A mode z near one survives as zᵈ. Pair12 uses

    B = 2K−I
    Q = (K B)^6
    (I−K) P = I−Q

Near z=1−ε the new Q behaves like 1−18ε to first order, versus 1−12ε.
This does not guarantee faster BiCGStab. For example z=−0.6 maps to
z(2z−1)=1.32: the new polynomial can amplify errors that plain powers damp.
For z=1 neither works. Mixed precision and non-normality are additional risks.

The offline probe (ritz.rs) applies the actual FP64 hopping and inverse
clover operators at mass −0.33, cSW 1.769, on a **different**, small 16 × 8³
generated field 0x526600. It uses one deterministic real starting vector, 96
Arnoldi steps and two orthogonalization passes. fit.py examines 48, 72 and 96
leading rows/columns. This is a projection, not the full spectrum, a rigorous
bound on large-field behavior, or a runtime auto-tuner. At 96 the real parts
span −0.242 to 0.960; maximum imaginary magnitude 0.448.

For B=(K−cI)/(1−c), d=12, the computed projected values are:

| c | max abs Q(z) | norm Q(H)e₁ | operator norm Q(H) | largest nonempty prefix norm |
|---:|---:|---:|---:|---:|
| 0 | 0.619 | 0.0316 | 0.678 | 0.970 |
| 0.50 | 0.489 | 0.0362 | 0.561 | 1.522 |
| 0.56 | 0.459 | 0.0597 | 0.536 | 1.865 |
| 0.63 | 0.422 | 0.1961 | 0.502 | 2.407 |

A more aggressive shift looks better by eigenvalues but amplifies intermediate
values and leaves much more of the probe direction. Even 0.50 slightly worsens
that one direction. We chose the simple binary weights 2 and −1 as a compromise,
not an optimum. The probe informed the design; 0x526601 was subsequently
used for preliminary exploration. The main six batches use fresh sources, not
six fresh fields. 0x526605 was generated only after that comparison.

### Implementation contract

The inherited benchmark generates a private translation unit from a pinned
solver. shift.py specializes only two odd-to-even paths for polynomial mode.
Inside the inner solve alternate B and K, ending on the existing plain
subtraction x−Kz. At shifted steps the same thread reads its old scaled
half-precision even-site output before overwriting it. Neighbor reads use
the separate odd buffer. No additional lattice-sized allocation or launch;
the extra read, arithmetic and register pressure are not free.

The correction must also change. Start y=x for one plain factor; repeat
eleven times, starting with the shifted update:

    shifted: y ← 2(x + K y) − y
    plain:   y ← x + K y

If r=x−(I−K)y, a shifted update maps r to Br, a plain one to Kr.
Since the factors commute in exact arithmetic this gives the required P.
The old y here is the FP32 correction, not the quantized hop input. The
implementation keeps the original addition before doubling. fit.py tests
the identity for degrees 6, 8, 12; for Pair12 on H96 its defect was 2.9e−15.
Deliberately using the old correction instead fails the identity test.
Real GPU acceptance is by independent equations, not this algebra alone.

stream.py separately fuses the scale-and-pack operation into two search updates
on the 16-lane polynomial path. The stream-only method also drops the initial
correction copy. BOTH12 retains that copy because the shifted update reads
the previous FP32 value. Therefore this is not an exact factorial test of one
memory optimization. The exploratory R0l0 timings (145.17 stream, 119.54
paired, 118.04 combined ms/input) do not establish an additive memory win.

## Local measurements

One RTX 5080, CUDA 12.0 toolchain, 16 logical CPUs allowed for verification,
fresh process per visit. All three methods use GPU269's device transpose,
pinned host inputs and outputs, width 16. Mass −0.33, cSW 1.769, 48 × 24³.
Two generated fields, three source times 7, 15, 23, distinct warmup at time
zero. Across six matched blocks all six method orders occurred once.
The experimental unit is a matched batch, not each lane or warmup.

| Method | Field 601 | Field 602 | Pooled median ms/input | Inner applications | Estimated K pairs |
|---|---:|---:|---:|---:|---:|
| Poly8 | 157.02 | 160.20 | 157.24 | 84 | 700 |
| Poly12 | 155.08 | 155.32 | 155.20 | 60 | 764 |
| Pair12 | 127.27 | 127.42 | 127.35 | 44 | 572 |

Times include both transfers, conversions, solve and completion. Setup and
independent CPU verification are separate. Count K as d×mv+(d−1)×(rst−1)
for these successful batches with five outer checks, four corrections and no
policy switch; this excludes FP64 outer work. mv counts polynomial applications,
not BiCGStab iterations. The longer plain method actually increases K work.
Pair12 saves both K traffic and search/reduction rounds. Direct memory counters
were not measured; a timing difference alone does not establish cache behavior.

Paired time savings versus Poly8: **19.65% median**, range 17.39–21.96%;
versus Poly12: **17.88%**, range 15.85–20.58%. These are medians of paired
fractions, not ratios of pooled medians. Maximum independent CPU relative
residual across 18 visits × 2 batches × 16 lanes: **1.987e−11 rounded up**.
No fallback. This does not imply 576 independent timings.

### Test where the idea stops working

One extra generated field 0x526605, time 11, one scored batch per case,
same 16 inputs within each comparison. Exploratory, not pooled above.

| Mass | Poly8 ms/input | Pair12 ms/input | Pair12 time change |
|---|---:|---:|---:|
| −0.33 | 156.83 | 123.30 | −21.4% |
| −0.35 stress case | 207.98 | 160.82 | −22.7% |
| +0.15 Charm | 38.24 | 42.13 | **+10.2%** |

All 192 independent checks for these six visits passed, worst below 2.97e−11.
On Charm, 8×8+3×7=85 K pairs became 6×12+3×11=105. Fewer inner
applications were not enough. Additional same-batch probes: plain 6 took
39.90, paired 6 took 40.56 and paired 8 took 44.49 ms/input. Keep the
existing Charm path. Do not infer a mass threshold from these three points.

### Integration, evidence and next decisions

Eight small matched visits passed, including QUDA MG at all three widths.
A separate small 16 × 8³ workload ran 50 groups of 16 for **each** engine,
with 200 generated orthonormal vectors. Both independent 800-source audits
passed: maximum CPU residuals 1.91e−11 (Pair12) and 7.56e−11 (MG),
rounded up. The largest relative table-column disagreement was below
3.66e−10. The extra measured calls were checked against both tables but
did not repeat the independent spinor check. Local QUDA tuning was disabled;
small-grid times are not performance evidence against QUDA.

The companion local zip contains the raw logs, probe, local.csv, checksums,
program hashes and replay scripts. Use README.md in the PLEIADES kit for
the fixed fresh-field challenge, including a separate resident 800-source
comparison. No new CPU tuning, management changes or formal release gate.
No study here measures the rate of repeated requests in production.

1. If PAIR12 beats both internal controls but not MG, inspect K counts and
   the cost per application on A100. A falling count with rising time per K
   suggests profiling the extra read before changing the mathematics again.
2. If accuracy fails, residuals stall or work rises on harder fields, retain
   Poly8 and investigate adaptive low-mode correction rather than increasing c.
3. If PAIR12 wins delivery but loses the resident slice, examine the actual
   projected sources and convergence tails. Never infer one clock from the other.
4. Only after a matched A100 win, test independent production fields and actual
   Laplacian eigenvectors. Revalidate under project release rules before promotion.
