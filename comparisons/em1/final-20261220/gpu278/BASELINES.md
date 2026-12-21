# Which baseline counts?

For every new Bismuth comparison, identify the production system and the fastest
current compatible alternative **before** timing. They can differ. This rule
supersedes older experiment plans, not archived measurements. Existing regression
gates and historical replays are not evidence of present-day leadership.

## Evidence for Knechtli's workloads (checked 2026-12-17)

- **Em1 charmonium.** [The 2026 paper, §II](https://arxiv.org/pdf/2603.20178#page=2)
  reuses perambulators and elementals from [the original calculation, p.4](https://arxiv.org/pdf/2205.11564#page=4).
  That calculation used QCDlib (C/MPI) calling openQCD deflated SAP GCR with
  two-grid improvements. The [SuperMUC report, p.189](https://doku.lrz.de/files/10745976/10745977/11/1755197282147/2022_SuperMUC-Results-Reports.pdf#page=189)
  corroborates the solver family. This does not identify their precise source,
  private changes, input deck or current installation. Do not label stock
  openQCD, DDalphaAMG or direct QUDA a reproduction. Distinguish reanalysis of
  saved tables from the cost of generating them.
- **X252 nucleons.** [Knechtli et al., acknowledgements, p.8](https://arxiv.org/pdf/2609.37723#page=8)
  attribute nucleon perambulators on UBELIX to QUDA-LapH. Not evidence of its use
  for Em1 or the multi-meson study. For this application test QUDA-LapH itself;
  a custom QUDA + cuBLAS harness measures a different implementation.
  [Public QUDA-LapH source](https://github.com/cosmon-collaboration/quda_laph/blob/e74c74b776126237c37c7fe70879b0552ea61114/source/quda_info.cc#L37-L43)
  accepts single/double sloppy precision. The direct QUDA HALF control is a
  separate challenger, not evidence of the group's settings.
- **Other workloads, including our synthetic Light point:** unconfirmed unless
  a workload-specific source identifies them. Do not infer the team's BLAS,
  hardware or solver from authorship, library capabilities, or a nearby paper.

For a **group comparison**, obtain a matching production recipe or a redacted
reference run: exact application and solver versions/patches, effective parameters,
ensemble, input identifiers, boundary conditions, basis, accuracy and machine layout.
Record which details the group confirmed, when and how. If unavailable, mark
**production unverified**. Do not submit a proxy as that comparison.

## Before scheduling any rival benchmark

1. **Resolve current sources.** Record official release and supported development
   revisions, UTC lookup and selection rationale. Check again at submission. Use
   the latest compatible optimized implementation; include a newer supported
   development path and the previous winner if competitive. Preserve an older
   group build as a separate control. Document incompatibilities with logs.
   Do not quietly fall back, update mid-run, or assume newest means fastest.
2. **Freeze the roster and tuning plan per workload.** Include the strongest
   previously validated configuration, relevant upstream examples and tuned
   alternatives. Give both sides comparable tuning opportunities on separate
   inputs. Freeze finalists before testing unseen fields. A failed, missing,
   or untested credible challenger blocks a general win. Publish exclusions.
3. **Prove the build and match the job.** Archive source hashes, patches, build
   flags, device target, loaded libraries and hashes, effective solver dumps,
   caches, drivers, resource allocation, clocks and input hashes. Clean-build
   rivals for the actual hardware. Match equations, boundary signs, normalization,
   precision of delivered results, independent tolerances, volume, RHS, source
   times, starting and ending layouts, units of work and resources. A Git pin
   alone does not authenticate a binary. No comparisons between different clocks.
4. **Score all finalists.** Rotate order, use identical fresh inputs per pair,
   separate setup/cold, warm and end-to-end times, count conversions and retries,
   and validate every column. For Wilson–clover require finite independent FP64
   full-operator relative residuals ≤1e−10 and independently checked projected
   outputs. Keep all raw attempts. No scored tuning, hidden fallback or dropping
   outliers. Report paired medians for every field and rival and the **largest**
   Bismuth/rival median; a loss anywhere is not an overall win. A half-time
   claim requires ≤0.50 throughout, not a favorable mean. Report uncertainty.
5. **Name the result narrowly.** Single-control, generated-input and exploratory
   results are screens. State the exact tested set, not “best possible”. Only
   claim group relevance at the documented level. A production replication and
   a best-tested comparison each require their own evidence, even if they agree.

### Minimum choices to investigate, not assumed winners

- QUDA Charm: mixed-precision BiCGStab and GCR without MG, and MG; compare
  HALF/SINGLE sloppy and refinement, reconstruction and supported batch widths.
  Light: include tuned MG (compatible levels, block sizes, vectors, smoother,
  coarse tolerance, restart, precision, batching and supported MMA paths).
  Check effective flags, not just compiled capabilities. For example GPU275's
  local MG log had setup MMA on, Dslash and transfer MMA off. Measure, don't
  assume switching them on wins. Use the actual application for pipeline claims.
- CPU: compare tuned SAP and deflated SAP across block sizes, cycles, vectors,
  rank/thread layout and NUMA placement. Separate subspace construction and reuse.
- Dense libraries: current vendor/OpenBLAS builds, correct ABI, optimized ISA,
  matched thread limits and actual loaded symbols. Check proprietary packages
  against vendor release notes and installed build IDs; never infer from filenames.

### Reusable checks

On a connected staging host, run the relevant checks from repository root.
Keep stdout (JSON) and stderr (dated receipt); check exit status. For example:

```bash
set -eu
python3 comparisons/upstream.py quda --expect "$(cat comparisons/em1/gpu275/QUDA_REVISION)" --checkout target/rsi/pleiades/quda
python3 comparisons/upstream.py quda_laph
python3 comparisons/upstream.py openqcd --expect "$(sha256sum target/rsi/pleiades/openQCD-2.4.3.tar.gz | cut -d' ' -f1)"
python3 comparisons/upstream.py openblas
```

Without --expect/--checkout this is discovery, not validation. QUDA and
QUDA-LapH track develop; OpenBLAS tracks the highest numeric release tag;
openQCD uses the [official stable tarball](https://luscher.web.cern.ch/luscher/openQCD/).
Review tracks and support before each campaign. Lookup failures are not passes.
For other rivals use their official sources and record equivalent evidence.

Use paired.py's score(candidate, rivals, fields, rounds, samples) after the
workload verifier. Pass the frozen roster and (field, round, arm, elapsed) rows
for **one** mass, hardware and clock. It rejects incomplete or duplicated grids
and returns all paired ratios, limiting (field, rival), and worst median.
It cannot discover a rival omitted from the plan or prove production use.
