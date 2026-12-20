# Duet2 engine (working notes, 19 December 2026)

Same iteration as the released Duet, rebuilt to cost less per step. It is a separate library; the released source is untouched.

| File | Role |
|---|---|
| `duet2.cuh` | half-precision hop kernels and slot tables |
| `solve2.cuh` | solver: corrections, FP64 defect, full-equation check |
| `device2.cu` | `../kit/device.cu` plus the dispatch to `solve2` (`device2.diff` is the change) |
| `build.sh` | `../kit/bin/duet2` (release) and `bin/pilot2` (knobs `DUET_A`, `DUET_CAP`, `DUET_RATE`, `DUET_MARGIN`) |
| `hopbench.cu`, `bench.sh` | old against new hop on a synthetic lattice of any size |
| `count.py`, `regs.sh` | instructions and registers per kernel for the A100 target |
| `arnoldi.cu`, `ritz.py`, `poly.py`, `cyc.py` | Krylov bound and polynomial tests |
| `scan.sh` | K count and residual per tile for chosen policies |

## What changed
1. **Nested sum.** Each Duet pair adds `(1+aK)z`, and that factor is common, so `S = b + K(aKS + (1-a)S)` repeated, then `x += (1+aK)S`.
   Same K count, no FP32 running sum: about 173 bytes per lane and half-step, against about 208 with it.
2. **Full links, folded factors.** 18-real half links with boundary sign folded in, `-1/2` folded into the clover block, half2 projection,
   16-byte loads: 1750-1834 instructions per half-step against 2479-2689.
3. **Processing order.** Sites are processed in blocks of z (`DUET_CHUNKS`, default 2). Storage is unchanged.
4. **Defect on the full equation.** The FP64 defect is `b_e - A x_e - D x_o` with the true `x_o`, so the last check needs one more hop, not four.
   FP64 hop: 1387 double instructions against 2028. Norms are summed per block, so they are deterministic.
5. Stop at 0.9 of the limit on the full equation. A correction that gains nothing falls back to the GPU266 Poly8 solver and counts as a switch.

## Frozen policies (pairs = min(cap, ceil(ln(rel/stop)/rate + margin)))
| Tag | Case | a | cap | rate | margin | tuned on |
|---|---|---:|---:|---:|---:|---|
| 10 | Em1 | 2.3 | 20 | .32 | 0 | em1-t30, t0=24, tiles 0 13 26 49 |
| 12 | Light | 2.625 | 40 | .14 | 2 | 0x526601, t0=24, tiles 0 13 26 49 |
| 6 | Charm | 1.9 | 6 | 1 | 0 | 0x526601, t0=24, tiles 0 26 |

## Results so far (RTX 5080, every column checked by the CPU operator)
- Em1: K = 142-144, 4 corrections, no switch, worst 7.1e-11. em1-t36 and em1-t38, t0 = 0 and 31, tiles 2 17 30 45.
  em1-t36 had been used for exploration before tuning, so only em1-t38 was untouched. All three come from one Markov chain.
- QUDA BiCGStab half needs 77 iterations = 154 K on the same inputs.
- Light (a = 2.625): 341-369 K with LapH vectors on the tuning field; 310-325 K with the kit's random vectors on 0x526601, 0x527631, 0x527632.
  Light has a cliff between a = 2.7 and 2.8. Charm: 40 K with random vectors on the same three fields. No switch anywhere.
- Packaged libraries with built-in policies, tile 7, 48x24^3 (new / old engine): Em1 142 / 148 K, Light 319 / 336, Charm 40 / 45.
  336 and 45 are also the counts measured on the A100 in GPU276.
- Hop at 48x24^3 (fits this card's cache): 2.63 ms per K old, 2.37 new. At 48x36^3 (does not fit): 13.0 old, 9.2 new with 4-6 blocks.
  The A100 has less cache, so the second case may be the better guide, but only the A100 can settle it.
- A100 estimate for Em1: 0.35 to 0.50 of QUDA BiCGStab. The low end assumes time follows the count of floating-point instructions
  (old 2.26 ms per K floor against 2.75 measured, new 1.59); the high end assumes only the 10% gain seen here. Neither is measured.

## Closed lines
- GMRES bound at Em1: 0.174 e-folds per K; Duet2 gets 0.155-0.160. Fitted polynomials gain at most 5% and are ill-conditioned as a nested
  monomial; alternating two or three weights gains nothing.
- Half precision limits one correction to 6.6 e-folds (first) or 7.4-7.6 (later), so corrections longer than about 20 pairs are wasted at Em1.
- Stall rule: the first version failed a correction that gained less than 2x, which a short last correction can do. Reproduced with
  `2.3 20 .6 0`; now only a correction without any gain falls back.
- Quartet (two general real quadratics per cycle), 8-bit inner vectors and Arnoldi auto-tuning: see `../verify/README.md`. Quartet is closed;
  8-bit storage converges (one more correction at Em1) and is worth building only if the A100 breakdown shows memory is the limit.
