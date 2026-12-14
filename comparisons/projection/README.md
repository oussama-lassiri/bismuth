# What the charmonium workload needs · 14 December 2026

The [group's computing report](https://www.gauss-centre.eu/results/elementaryparticlephysics/matter-anti-matter-annihilation-in-charmonium)
identifies Dirac solves as the largest cost. Their [2022 paper, p. 4](https://arxiv.org/pdf/2205.11564#page=4)
describes QCDlib in C with MPI and openQCD deflated SAP GCR with two-grid improvements. A plain SAP GCR
comparison does not establish parity with that solver. The exact current deployment is unverified.
The [2026 paper](https://arxiv.org/pdf/2603.20178#page=2) reused saved propagation and operator data from
4,080 configurations. The connected table alone does not test the paper's operator basis, glueball mixing,
matrix pruning, extracted energies or uncertainties. See also the
[distillation implementation, sections 3.4.1–3.4.4](https://elekpub.bib.uni-wuppertal.de/ubwhs/content/titleinfo/7244501/full.pdf#page=44)
and the [allocation for SuperMUC-NG and JUPITER](https://www.gauss-centre.eu/results/large-scale-projects/gcs-large-scale-projects-call-35-2026-1).

## Projection experiment

For one sink time, compute V†X in complex f64. The 200 basis columns have 3 × 24³ = 41,472 entries.
Each solved source supplies four spin columns. Compare one solution and 16 solutions grouped into a
single product. These are synthetic Fourier columns with randomized row phases, and random vectors.
They represent algebraic dimensions only. No gauge field, solver, MPI reduction, disk traffic or GPU transfer
is timed. In particular this is a full spatial slice, not the smaller local piece per MPI process.

[Results](scores.csv) and [raw trials](raw.csv). Across two seeds and one and four CPU threads, Bismuth lost
all eight median comparisons to at least one external build. At four threads with 64 columns, OpenBLAS
won every paired pass, 46.36 vs 58.17 ms and 45.60 vs 57.04 ms by seed. At four columns the fastest
competitor changed from oneMKL to OpenBLAS, 8.04 vs 37.18 ms and 9.07 vs 38.34 ms. Grouping 16 solves
amortizes basis reads but requires more live solution memory. No conclusion about the time to solve them.
Every result passed 1e-12 relative error against a full complex extended-precision NumPy einsum, with
worst error 2.28e-13. All three Bismuth revisions matched bitwise.

AMD EPYC 9V74, CPUs 1–4 or CPU 1. Four fresh processes per build and input, reversing order in pairs.
Median of three warm calls per process, then median across processes. Iteration zero includes first-call
initialization. Inputs and output allocated before timing. Peak process KiB includes the inputs. Shared
VM timings varied. Repeat on native target hardware. [Executable hashes](binaries.sha256).
Tags, Rust 1.100.1, NumPy 2.3.5, LP64 oneMKL 2026.2.2 GNU and OpenBLAS pthread 0.3.29 match the
[table builds](../meson/README.md#reproduction). Use the same library snapshots. With their rlibs in
$out, run from the root with a permitted CPU mask.

```bash
m=comparisons/projection
bash "$m/build.sh" "$out/projection"
for seed in 624179 913057; do
    taskset -c 1-4 python3 "$m/run.py" "$out/projection" "$seed"
done
python3 "$m/scores.py" "$out"/projection/*/raw.csv
python3 "$m/scores.py" "$m/raw.csv" | diff -u "$m/scores.csv" -
```

Next compare the cost of scanning for extreme values, converting complex numbers into three real arrays,
and the actual multiplication. Test direct conjugated dot products for few columns with the same range
and accuracy guards. Compare prepacked basis reuse separately, charging preparation, memory and repacking.
