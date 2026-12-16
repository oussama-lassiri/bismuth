# BUW CPU table comparison, 15 December 2026

Private test kit. Use only in an authorized x86-64 Linux allocation with
AVX2 and FMA on every core. Keep scientific data and results on site.
No network call, system configuration change or submission occurs when
preparing this directory. Nothing here authorizes data sharing.

This adds #13 (related), #14 (stream) and a separate high-accuracy
compensated contraction to the CPU 3.1 pilot. The three historical builds,
instrumented baseline, independent extended-precision reference, strict
1e-12 relative check and both schedules for every installed LP64 vendor
are retained. The candidate label still means pilot 3.1. Use the draft
hashes in metadata.json to identify related and stream. The compensated
engine runs inside the stream executable and is never the production path.
Expect higher runtime. This measures the CPU table stage alone.

Follow PILOT_3_1.md for modules, vendor ABI, the on-site data layout and
how to review the output. Use a new directory per Slurm submission or
wait until the build in that directory has completed before submitting
another job. Do not mix compiler versions or hardware across repeats. The reviewer requires the exact recorded Rust 1.100.1 build identity, including commit and LLVM version.
Use the default build for native LP64 libraries. The staging option
--scipy-lp64 is only for a separately identified scipy_ symbol ABI.
No runtime is supplied. Inspect SHA256SUMS before use.

```sh
sha256sum -c SHA256SUMS
sbatch run.sbatch smoke --out smoke-one --quick
```

On an authorized site with the original inputs, repeat the full runs
independently, e.g. with new output paths and a second allocation.

```sh
sbatch run.sbatch single --data "$ROOT" --out single-one
sbatch run.sbatch batch6 --data "$ROOT" --out batch-one
sbatch run.sbatch control --out control-one
```

The smoke and control cases are generated. Supplied files always need a
separate provenance review. Check all seven original matrix blocks, the
operator banks and an independently supplied manifest. No originals are
bundled. File size or a locally generated checksum cannot establish origin.
A check of the paper's physics also needs the real ensemble, eigenvectors,
operators and measurement definitions.

Reject incomplete runs, CPU-budget mismatches, unexplained output changes
or thermal counter increases. Missing thermal counters leave stability
unknown. Keep every failure. Compare the fastest strictly passing engine
per case, charging full one-off and reused costs separately. The peak
includes inputs and runtime. Re-run the archived hardware gate separately.
This kit cannot satisfy that gate or answer the Dirac or GPU questions.

## Review after the job

Run `python3 review.py single-one/return single-two/return` for two
independent allocations using matching hardware, CPU IDs, input hashes,
builds and library versions. Review each case separately. This checks the
per-entry error summaries, orders, thermal records, output stability and
the #13 versus #14 bitwise requirement. It hashes every retained raw output
capture in the parent job directory and requires it to match the recorded
result digest. The runner also retains a deterministic 36-digit
`reference.csv` beside the captures, records its digest in metadata and the
reviewer recomputes every absolute and relative error from that
extended-precision reference. A copied return directory without its captures
and reference is deliberately unresolved; the reviewer never treats
self-reported digests or error CSVs as raw-output proof.
A quick check, a shared timing window, unknown throttling, missing local
evidence or different leaders leaves the comparison open. A nonzero exit
means at least one result failed or evidence was incomplete.
Every staged library also embeds the SHA-256 identity of the exact source
tree that produced it. Before compilation, `build.sh` verifies
`BUILD_SOURCES.sha256` over all 117 staged Rust sources after identity
injection; the reviewer pins that manifest's digest. Each timed `RESULT` line
reports the identity read from the linked library, and `metadata.json` pins
the five expected source trees. The reviewer rejects changed staged sources,
a renamed or copied executable, or an embedded identity that does not match
its engine. Older returns without both attestations remain reviewable for
diagnostics but are deliberately unresolved.

The pilot always records observations before the numerical verdict.
Never send raw matrices. Review local site and data permissions before
sharing even the return directory. The supplied case label records only
that inputs were provided. It never authenticates the original report.

On hosts without physical sibling information, only the quick smoke
can use the already pinned logical CPUs for a multi-worker test. Its
metadata marks topology as unverified. Full runs still require physical
placement information when using multiple CPUs.
