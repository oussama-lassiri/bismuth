# Matched CPU Dirac replay · 14 December 2026

This replay targets the largest confirmed CPU application gap from the
14 December report. It uses the generated open-boundary `Em1Opn_n1` field
and the first four spin-zero basis columns at source time 16. These bytes are
reproducible controls. They are not a genuine Em1 ensemble.

## Revisions and controls

- Production baseline remains `main` at
  `ebfb9938b95e6f03e7b5f2b44a2fc8a52c86226e`.
- The measured Bismuth binary contains the combined numerical drafts #2
  `d95e006`, #3 `54fbd45` and #4 `8306d74`. Its SHA-256 is
  `f2736cc9425793a64b160228dd1995d5d3eaef9e156f6c137e0e0b66af478421`.
- The openQCD 2.4.3 adapter SHA-256 is
  `af990e018aca2e460ad8c188b519075aec6d9550eaea8106c99d2009747b0657`.
- The [deflation template](trials/openqcd-dfl-open.in) has `nsrc 16` and SHA-256
  `976baab006d14ee291407ee50083ad5ca88910e6baa7b348d5bedbb541e995a2`.
  The actual four-source `ms4.in` used for these archived outputs has SHA-256
  `0694aa65c354116010d509993a5256d317c45bbd38a30a929fbe8624f2f6d4ed`.
  On 15 December a full diff found only the local directory paths and
  `nsrc 4` changed. The run log also specifies four sources. Set the count
  explicitly when reproducing this cell. Different local paths change the hash.
- Field SHA-256 is
  `7711efebac1c035f0261c306aad4b69e225ff6e2c2693e54d37d0e5cbe9b9515`.
  Four-source SHA-256 is
  `f6431ffa6f4c6b8e7a8019cc47068af03ebaff0f7097652e89bba27f9f2aedd5`.
- Rust 1.100.1 `20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`,
  Xeon Platinum 8573C, CPUs 1–4, four Bismuth workers or four MPI ranks,
  open boundaries, charm mass 0.15, CSW 1.769 and tolerance `1e-10`.
- Every accepted solution was checked by a separate full Wilson–clover
  application. Temperatures and sustained clocks are unavailable on this VM.
  Load averages were not retained, so the two fresh process orders remain
  controls rather than a hardware-gate result.
- [Raw process captures](raw) and their [SHA-256 manifest](raw.sha256) retain
  every reported timing, residual and sampled memory value.
- The first deflation verification command was launched outside its data
  directory and stopped before reading `rhs.bin`. The recorded verification is
  the corrected rerun from the data directory; it checked all four exports.

## Accepted comparison

| Engine | Order 0 solve | Order 1 solve | Per source | Largest independent residual | Peak memory |
|---|---:|---:|---:|---:|---:|
| Bismuth combined drafts | 25.085 s | 24.551 s | 6.14–6.27 s | 1.734e-11 | 6003.6 MiB |
| openQCD SAP+GCR | 18.560 s | 19.600 s | 4.64–4.90 s | 6.218e-11 | aggregate rank peak not captured |

OpenQCD is 1.25–1.35× faster in the two interleaved orders. This replaces
the earlier provisional 11.5–13.5 seconds per source observation, which was
made while other work was active. It does not change the original i9 report.

## Deflation

The matched DFL_SAP_GCR run used 12 vectors and the same four source bytes.
Its solve timer was 4.23 seconds per source. All four independently checked
residuals were at most 3.729e-11. The fresh process lived for about 113
seconds, while openQCD reported 18.2 seconds for solves and exports. The
remaining roughly 94 seconds include deflation construction and process
overhead. The maximum sampled sum of rank-local `VmHWM` values was
6,365,608 KiB.

Compared with the two plain solve observations, the reusable subspace saves
about 0.41–0.67 seconds per source after construction. A same-operator reuse
of roughly 140–232 sources would amortize the observed setup range. This is
an estimate from one generated field. The full 16-source case, genuine
configurations, subspace updates and the intended Ns=28 setup remain open.

## Rejected experiments

### D01 · Sequential compact solves for partial W=8 tiles

- Evidence status — confirmed rejection.
- Evidence — [raw scores](dirac-replay-20261214.csv) and
  [patch](trials/compact-dispatch.patch).
- Impact — four sources fell from 6003.6 to 3207.2 MiB, while solve time
  increased from 28.95–31.09 to 55.68–57.91 seconds. Two sources fell from
  5150.4 to 2719.9 MiB and slowed from 20.71–21.99 to 25.85–26.38 seconds.
- Mechanism — W=8 still wins through shared gauge, clover and site traversal,
  even with unused lanes. Serial compact solves discard that reuse.
- Decision — reject the dispatch. Preserve the batch solver.
- Validation — both process orders and all full residual checks passed.

### D02 · Existing SAP-preconditioned FGMRES

- Evidence status — confirmed rejection.
- Evidence — one identical source and
  [harness patch](trials/sap-fgmres-harness.patch).
- Impact — 62.949 seconds, 21 applications and 4316.3 MiB.
- Mechanism — the current block smoother uses scalar site kernels and
  allocates full fields in each preconditioner application.
- Decision — do not route production solves through this path. Vectorize and
  reuse SAP storage before retesting the algorithm.
- Validation — independent residual 1.629e-11.

### D03 · Eager full-link reconstruction cache

- Evidence status — confirmed rejection.
- Evidence — [raw scores](dirac-replay-20261214.csv) and
  [patch](trials/link-cache.patch).
- Impact — one order changed 25.374 to 25.512 seconds and the other changed
  24.327 to 23.773 seconds. Peak memory increased by about 182 MiB.
- Mechanism — reconstructing the compressed SU(3) row is not a large enough
  fraction of the fused operator to pay for the larger working set.
- Decision — reject. It misses the 3% complexity threshold and reverses by
  order.
- Validation — eight focused Dirac checks and both full residual runs passed.

## Next implementation target

The shared cause is the hot f32 W=8 Schur operator. The next ticket should
measure cycles and bytes in dslash, clover and reductions separately, then
test a four-source packed layout that uses all vector lanes without expanding
gauge traffic. It must keep the same reduction order and full residual check.
Repeat the two- and four-source controls, the 8/16-source neighbors and the
original i9 gate. Keep openQCD SAP+GCR and DFL_SAP_GCR as separate cells.

Native Arm, Hopper, QUDA, distributed decomposition, thermal evidence, genuine
ensemble data, full operator coverage and all 16 source columns remain open.

